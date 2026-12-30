"""Google Drive drop-box for unattended Colab runs.

Copies checkpoints and final artifacts into a mounted Drive folder, then lets the VM unassign
itself when no client is awake to stop it. Standard library only. Drive problems are reported as
warnings and never fail the GPU job, and the VM is never released unless its results are on Drive.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import secrets
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Mapping, Sequence

from .events import utc_now_iso

COPY_CHUNK_BYTES = 1024 * 1024
PROC_MOUNTS = Path("/proc/mounts")
# `google.colab.drive` recognises its own mount by this filesystem type too.
DRIVE_FS_TYPE_PREFIX = "fuse.drive"
HANDOFF_CLAIM_NAME = "HANDOFF_CLAIM"
CLIENT_CLAIM_NAME = "CLIENT_CLAIM"
LEGACY_CLIENT_ACK_NAME = "CLIENT_ACK"
DRIVE_DONE_NAME = "DRIVE_DONE"
MANIFEST_NAME = "manifest.json"
FAILURE_NAME = "failure.json"
CHECKPOINT_PLY_NAME = "checkpoint_latest.ply"
CHECKPOINT_JSON_NAME = "checkpoint_latest.json"
DRIVE_FLUSH_TIMEOUT_MS = 60 * 60 * 1000

EmitFn = Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class DriveDropbox:
    """Validated `driveDropbox` settings."""

    directory: Path
    checkpoint_interval_steps: int = 0
    self_unassign_grace_seconds: int = 0
    scene_name: str | None = None
    attempt_id: str | None = None


def validate_dropbox_directory(raw: Any) -> Path:
    """Accept only a normalized absolute path with no `.` or `..` segments."""
    if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
        raise ValueError("driveDropbox.directory must be a non-empty path")
    path = raw.removesuffix("/")
    if not path.startswith("/") or path.startswith("//") or os.path.normpath(path) != path:
        raise ValueError("driveDropbox.directory must be a normalized absolute path without '..'")
    return Path(path)


def _non_negative_int(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"driveDropbox.{key} must be an integer >= 0")
    return value


def _optional_string(raw: Mapping[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"driveDropbox.{key} must be a string")
    return value


def parse_dropbox(raw: Any) -> DriveDropbox | None:
    """Parse a `driveDropbox` object. Returns None when absent; raises ValueError when invalid.

    Accepts exactly what `DriveDropbox` in `contract/protocol.schema.json` accepts.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("driveDropbox must be an object")
    allowed = {
        "directory",
        "checkpointIntervalSteps",
        "selfUnassignGraceSeconds",
        "sceneName",
        "attemptID",
    }
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValueError(f"driveDropbox has unknown fields: {', '.join(unknown)}")
    return DriveDropbox(
        directory=validate_dropbox_directory(raw.get("directory")),
        checkpoint_interval_steps=_non_negative_int(raw, "checkpointIntervalSteps"),
        self_unassign_grace_seconds=_non_negative_int(raw, "selfUnassignGraceSeconds"),
        scene_name=_optional_string(raw, "sceneName"),
        attempt_id=_optional_string(raw, "attemptID"),
    )


def is_on_google_drive(path: Path) -> bool:
    """True when `path` resolves into a live Google Drive mount listed in `/proc/mounts`."""
    try:
        lines = PROC_MOUNTS.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        return False
    real = Path(os.path.realpath(path))
    best_depth, best_type = -1, ""
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        # The kernel writes spaces and similar characters in mount points as octal escapes.
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[1]))
        # `>=`: a later mount on the same point hides the earlier one.
        if mount in (real, *real.parents) and len(mount.parts) >= best_depth:
            best_depth, best_type = len(mount.parts), fields[2]
    return best_type.startswith(DRIVE_FS_TYPE_PREFIX)


def _check_directory(directory: Path) -> None:
    if os.path.realpath(directory) != str(directory):
        raise OSError(errno.ELOOP, "The drop-box path goes through a symbolic link", str(directory))
    if not is_on_google_drive(directory):
        raise OSError(errno.ENODEV, "Google Drive is not mounted there", str(directory))


def _prepare_directory(directory: Path) -> None:
    # Check first, or mkdir would quietly create a look-alike folder on the VM's own disk.
    _check_directory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _check_directory(directory)


def _fsync(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        # Some FUSE mounts do not implement fsync. Real I/O errors still propagate.
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
            raise


def _open_exclusive(path: Path) -> int:
    """Create `path` for writing; fail if anything, including a symlink, is already there."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o644)


def open_regular_file(path: Path) -> BinaryIO:
    """Open for reading; fail on a symlink or anything else that is not a regular file."""
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, name, 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "Not a regular file", str(path))
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _write_atomic(destination: Path, fill: Callable[[BinaryIO], None]) -> None:
    tmp = destination.with_name(f".tmp-{secrets.token_hex(8)}-{destination.name}")
    fd = _open_exclusive(tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            fill(handle)
            handle.flush()
            _fsync(handle.fileno())
        os.replace(tmp, destination)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        parent_fd = os.open(destination.parent, os.O_RDONLY)
    except OSError:
        return  # Not every filesystem lets a directory be opened for fsync.
    try:
        _fsync(parent_fd)
    finally:
        os.close(parent_fd)


def atomic_copy(source: Path, destination: Path) -> tuple[str, int]:
    """Copy through a temp file and return the copied bytes' `(sha256, byte_count)`."""
    digest = hashlib.sha256()
    byte_count = 0

    def _fill(handle: BinaryIO) -> None:
        nonlocal byte_count
        with open_regular_file(source) as reader:
            while chunk := reader.read(COPY_CHUNK_BYTES):
                handle.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)

    _write_atomic(destination, _fill)
    return digest.hexdigest(), byte_count


def _json_safe(value: Any) -> Any:
    """Drop non-finite floats, which are not valid JSON, and stringify paths."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def atomic_write_json(destination: Path, payload: Mapping[str, Any]) -> None:
    """Write `payload` as JSON through a temp file."""
    data = json.dumps(_json_safe(payload), indent=2, allow_nan=False).encode("utf-8") + b"\n"

    def _fill(handle: BinaryIO) -> None:
        handle.write(data)

    _write_atomic(destination, _fill)


def emit_dropbox_warning(emit_fn: EmitFn, detail: str, *, phase: str) -> None:
    emit_fn({"kind": "warning", "phase": phase, "subphase": "drive_dropbox", "detail": detail})


class CheckpointSync:
    """Keeps `checkpoint_latest.*` on Drive current for one run."""

    def __init__(self, dropbox: DriveDropbox, emit_fn: EmitFn) -> None:
        self.dropbox = dropbox
        self.saved: dict[str, Any] | None = None
        self._emit_fn = emit_fn
        self._pending: tuple[Path, int, Mapping[str, Any]] | None = None

    @property
    def has_unsaved(self) -> bool:
        """True while the newest checkpoint exists only on the VM."""
        return self._pending is not None

    def save(self, checkpoint_ply: Path, step: int, metrics: Mapping[str, Any]) -> None:
        """Copy a checkpoint to Drive and delete it locally. Never raises.

        After a Drive error the local file is kept until a newer checkpoint replaces it, so at most
        one is ever waiting.
        """
        previous, self._pending = self._pending, (checkpoint_ply, step, metrics)
        if previous is not None and previous[0] != checkpoint_ply:
            _unlink_quietly(previous[0])
        self.retry_unsaved()

    def retry_unsaved(self) -> None:
        """Try again to deliver a checkpoint that Drive refused earlier. Never raises."""
        if self._pending is None:
            return
        checkpoint_ply, step, metrics = self._pending
        directory = self.dropbox.directory
        try:
            _prepare_directory(directory)
            sha256, byte_count = atomic_copy(checkpoint_ply, directory / CHECKPOINT_PLY_NAME)
            info = {
                "step": step,
                "totalSteps": metrics.get("totalSteps"),
                "splatCount": metrics.get("splatCount"),
                "sha256": sha256,
                "byteCount": byte_count,
                "psnr": metrics.get("psnr"),
                "evalPsnr": metrics.get("evalPsnr"),
                "updatedAt": utc_now_iso(),
            }
            atomic_write_json(directory / CHECKPOINT_JSON_NAME, info)
        except Exception as exc:
            detail = f"Could not save the step {step} checkpoint to Google Drive: {exc}"
            emit_dropbox_warning(self._emit_fn, detail, phase="training")
            return
        self.saved, self._pending = info, None
        _unlink_quietly(checkpoint_ply)
        _emit_log(self._emit_fn, f"Saved the step {step} checkpoint to Google Drive", "training")


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _emit_log(emit_fn: EmitFn, detail: str, phase: str, **fields: Any) -> None:
    emit_fn(
        {"kind": "log", "phase": phase, "subphase": "drive_dropbox", "detail": detail, **fields}
    )


def _copy_artifacts(directory: Path, artifacts: Sequence[tuple[str, Path]]) -> list[dict[str, Any]]:
    entries = []
    for kind, path in artifacts:
        sha256, byte_count = atomic_copy(path, directory / path.name)
        entries.append(
            {"kind": kind, "filename": path.name, "byteCount": byte_count, "sha256": sha256}
        )
    return entries


def _begin_delivery(directory: Path) -> None:
    """Drop an earlier attempt's markers so its outcome cannot pass for this one."""
    _prepare_directory(directory)
    (directory / DRIVE_DONE_NAME).unlink(missing_ok=True)
    (directory / FAILURE_NAME).unlink(missing_ok=True)


def sync_final_artifacts(
    dropbox: DriveDropbox,
    artifacts: Sequence[tuple[str, Path]],
    *,
    job_id: str,
    stage: str,
    metrics: Mapping[str, Any],
    emit_fn: EmitFn,
) -> bool:
    """Copy `(kind, path)` artifacts, then `manifest.json`, then `DRIVE_DONE`. Never raises."""
    directory = dropbox.directory
    try:
        if not artifacts:
            raise ValueError("the job produced no final artifacts")
        _emit_log(emit_fn, "Saving the results to Google Drive", "exporting")
        _begin_delivery(directory)
        entries = _copy_artifacts(directory, artifacts)
        completed_at = utc_now_iso()
        atomic_write_json(
            directory / MANIFEST_NAME,
            {
                "schemaVersion": 1,
                "jobId": job_id,
                "stage": stage,
                "outcome": "succeeded",
                "sceneName": dropbox.scene_name,
                "attemptID": dropbox.attempt_id,
                "completedAt": completed_at,
                "metrics": metrics,
                "artifacts": entries,
            },
        )
        if hasattr(os, "sync"):
            os.sync()
        atomic_write_json(
            directory / DRIVE_DONE_NAME, {"completedAt": completed_at, "manifest": MANIFEST_NAME}
        )
    except Exception as exc:
        emit_dropbox_warning(
            emit_fn, f"Could not save the results to Google Drive: {exc}", phase="exporting"
        )
        return False
    noun = "artifact" if len(entries) == 1 else "artifacts"
    _emit_log(
        emit_fn,
        f"Google Drive drop-box synced {len(entries)} {noun}",
        "exporting",
        driveDropboxSynced=True,
        driveDropboxPath=str(directory),
    )
    return True


def sync_failure_report(
    dropbox: DriveDropbox,
    artifacts: Sequence[tuple[str, Path]],
    *,
    job_id: str,
    stage: str,
    error: str,
    traceback_text: str,
    checkpoint: Mapping[str, Any] | None,
    emit_fn: EmitFn,
) -> bool:
    """Copy whatever a failed job left, then `failure.json`. Never raises."""
    directory = dropbox.directory
    try:
        _begin_delivery(directory)
        entries = _copy_artifacts(directory, artifacts)
        if hasattr(os, "sync"):
            os.sync()
        atomic_write_json(
            directory / FAILURE_NAME,
            {
                "schemaVersion": 1,
                "jobId": job_id,
                "stage": stage,
                "outcome": "failed",
                "sceneName": dropbox.scene_name,
                "attemptID": dropbox.attempt_id,
                "failedAt": utc_now_iso(),
                "error": error,
                "traceback": traceback_text,
                "checkpoint": checkpoint,
                "artifacts": entries,
            },
        )
    except Exception as exc:
        emit_dropbox_warning(
            emit_fn, f"Could not save the failure report to Google Drive: {exc}", phase="exporting"
        )
        return False
    _emit_log(emit_fn, "Saved the failure report to Google Drive", "exporting")
    return True


def _colab_flush() -> None:
    from google.colab import drive  # type: ignore[import-not-found]

    drive.flush_and_unmount(timeout_ms=DRIVE_FLUSH_TIMEOUT_MS)


def _colab_unassign() -> None:
    from google.colab import runtime  # type: ignore[import-not-found]

    runtime.unassign()


class UnassignOnce:
    """Unassigns the VM at most once, whichever thread asks. Later calls repeat the first outcome."""

    def __init__(self, unassign_fn: Callable[[], None] = _colab_unassign) -> None:
        self._unassign_fn = unassign_fn
        self._lock = threading.Lock()
        self._called = False
        self._error: Exception | None = None

    def __call__(self) -> None:
        with self._lock:
            if not self._called:
                self._called = True
                try:
                    self._unassign_fn()
                except Exception as exc:
                    self._error = exc
        if self._error is not None:
            raise self._error


def flush_drive(
    directory: Path,
    marker_name: str,
    *,
    emit_fn: EmitFn,
    flush_fn: Callable[[], None] = _colab_flush,
) -> bool:
    """Push pending Drive uploads and unmount. Returns False, never raises, if Drive is not safe.

    Drive uploads in the background, and Colab's own flush silently succeeds when Drive is not
    mounted, so the mount and this run's marker file are checked immediately before it.
    """
    try:
        _check_directory(directory)
        if not (directory / marker_name).is_file():
            raise FileNotFoundError(errno.ENOENT, "Missing from Google Drive", marker_name)
        flush_fn()
        if hasattr(os, "sync"):
            os.sync()
    except Exception as exc:
        detail = f"Google Drive did not finish uploading, so the VM was left running: {exc}"
        emit_dropbox_warning(emit_fn, detail, phase="completed")
        return False
    return True


def _create_claim(path: Path, owner: bytes) -> None:
    fd = _open_exclusive(path)
    try:
        os.write(fd, owner)
    finally:
        os.close(fd)


def _replace_claim(path: Path, owner: bytes) -> None:
    def _fill(handle: BinaryIO) -> None:
        handle.write(owner)

    _write_atomic(path, _fill)


def _leave_vm_to_client(claim: Path, emit_fn: EmitFn) -> None:
    """The VM stays up with the results, so tell a waiting client that it may download them."""
    try:
        _replace_claim(claim, b"client")
    except OSError as exc:
        _unlink_quietly(claim)  # An older client can still create it.
        emit_dropbox_warning(emit_fn, f"Could not hand the VM to the client: {exc}", phase="completed")


def release_vm_at_wall_limit(
    dropbox: DriveDropbox | None,
    output_dir: Path,
    *,
    emit_fn: EmitFn,
    flush_fn: Callable[[], None] = _colab_flush,
    unassign_fn: Callable[[], None] = _colab_unassign,
) -> str:
    """Release the VM whatever it still holds and whoever claimed it, so it cannot run on unattended.

    Returns `self_unassigned` or `unassign_failed`.
    """
    steps = [("mark the VM as released", lambda: _replace_claim(output_dir / HANDOFF_CLAIM_NAME, b"worker"))]
    if dropbox is not None:
        steps.append(("finish the Google Drive upload", flush_fn))
    steps.append(("release the VM", unassign_fn))
    result, problems = "self_unassigned", []
    for what, step in steps:
        try:
            step()
        except Exception as exc:
            problems.append(f"Could not {what} at the time limit: {exc}")
            if step is unassign_fn:
                result = "unassign_failed"
    # Reported last: on a full disk even a warning can fail, and that must not stop the release.
    for detail in problems:
        emit_dropbox_warning(emit_fn, detail, phase="completed")
    return result


def wait_for_client_claim_or_unassign(
    dropbox: DriveDropbox,
    output_dir: Path,
    *,
    marker_name: str,
    emit_fn: EmitFn,
    poll_seconds: float = 2.0,
    flush_fn: Callable[[], None] = _colab_flush,
    unassign_fn: Callable[[], None] = _colab_unassign,
) -> str:
    """Give an awake client time to claim the VM, then claim it for the worker and release it.

    Whoever creates `<output_dir>/HANDOFF_CLAIM` exclusively owns the VM's fate. A client that can
    only upload, which overwrites, asks with `CLIENT_CLAIM` and this creates `HANDOFF_CLAIM` for it.
    Call only after `DONE` and the Drive marker (`DRIVE_DONE` or `failure.json`) exist. Returns
    `disabled`, `client_claimed`, `self_unassigned`, or `unassign_failed`.
    """
    grace = dropbox.self_unassign_grace_seconds
    if grace <= 0:
        return "disabled"
    claim = output_dir / HANDOFF_CLAIM_NAME
    client_claim = output_dir / CLIENT_CLAIM_NAME
    legacy_ack = output_dir / LEGACY_CLIENT_ACK_NAME
    deadline = time.monotonic() + grace
    while True:
        if os.path.lexists(claim) or legacy_ack.exists():
            return "client_claimed"
        client_asked = client_claim.is_file() and not client_claim.is_symlink()
        remaining = deadline - time.monotonic()
        if client_asked or remaining <= 0:
            break
        time.sleep(min(poll_seconds, remaining))

    try:
        _create_claim(claim, b"client" if client_asked else b"worker")
    except FileExistsError:
        return "client_claimed"
    except OSError as exc:
        detail = f"Could not claim the VM, so it was left running: {exc}"
        emit_dropbox_warning(emit_fn, detail, phase="completed")
        _leave_vm_to_client(claim, emit_fn)
        return "unassign_failed"
    if client_asked:
        return "client_claimed"

    if legacy_ack.exists():
        _unlink_quietly(claim)
        return "client_claimed"
    if not flush_drive(dropbox.directory, marker_name, emit_fn=emit_fn, flush_fn=flush_fn):
        _leave_vm_to_client(claim, emit_fn)
        return "unassign_failed"
    try:
        unassign_fn()
    except Exception as exc:
        # Keep the claim: the request may have gone through, and Drive has everything.
        detail = f"The VM may still be running; unassign reported: {exc}"
        emit_dropbox_warning(emit_fn, detail, phase="completed")
        return "unassign_failed"
    return "self_unassigned"
