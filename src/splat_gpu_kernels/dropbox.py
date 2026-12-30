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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Mapping, Sequence

from .events import utc_now_iso

COPY_CHUNK_BYTES = 1024 * 1024
COLAB_DRIVE_ROOT = Path("/content/drive")
CLIENT_ACK_NAME = "CLIENT_ACK"
DRIVE_DONE_NAME = "DRIVE_DONE"
MANIFEST_NAME = "manifest.json"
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
    path = raw.rstrip("/")
    if not path.startswith("/") or path.startswith("//") or os.path.normpath(path) != path:
        raise ValueError("driveDropbox.directory must be a normalized absolute path without '..'")
    return Path(path)


def _non_negative_int(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"driveDropbox.{key} must be an integer >= 0")
    return value


def parse_dropbox(raw: Any) -> DriveDropbox | None:
    """Parse a `driveDropbox` object. Returns None when absent; raises ValueError when invalid."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("driveDropbox must be an object")
    return DriveDropbox(
        directory=validate_dropbox_directory(raw.get("directory")),
        checkpoint_interval_steps=_non_negative_int(raw, "checkpointIntervalSteps"),
        self_unassign_grace_seconds=_non_negative_int(raw, "selfUnassignGraceSeconds"),
        scene_name=raw.get("sceneName"),
        attempt_id=raw.get("attemptID"),
    )


def is_on_mounted_volume(path: Path) -> bool:
    """True when `path` is on a mount other than `/`, so it outlives this VM's own disk."""
    for candidate in (path, *path.parents):
        if candidate != Path(candidate.anchor) and os.path.ismount(candidate):
            return True
    return False


def _prepare_directory(directory: Path) -> None:
    # Without this check mkdir would quietly create a look-alike folder on the VM's own disk.
    if COLAB_DRIVE_ROOT in (directory, *directory.parents) and not is_on_mounted_volume(directory):
        raise OSError(errno.ENODEV, "Google Drive is not mounted", str(COLAB_DRIVE_ROOT))
    directory.mkdir(parents=True, exist_ok=True)


def _fsync(handle: BinaryIO) -> None:
    handle.flush()
    try:
        os.fsync(handle.fileno())
    except OSError as exc:
        # Some FUSE mounts do not implement fsync. Real I/O errors still propagate.
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
            raise


def _write_atomic(destination: Path, fill: Callable[[BinaryIO], None]) -> None:
    tmp = destination.with_name(f".tmp-{os.getpid()}-{destination.name}")
    try:
        with tmp.open("wb") as handle:
            fill(handle)
            _fsync(handle)
        os.replace(tmp, destination)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_copy(source: Path, destination: Path) -> tuple[str, int]:
    """Copy through a temp file and return the copied bytes' `(sha256, byte_count)`."""
    digest = hashlib.sha256()
    byte_count = 0

    def _fill(handle: BinaryIO) -> None:
        nonlocal byte_count
        with source.open("rb") as reader:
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


def sync_checkpoint(
    dropbox: DriveDropbox,
    checkpoint_ply: Path,
    step: int,
    metrics: Mapping[str, Any],
    *,
    emit_fn: EmitFn,
) -> bool:
    """Replace `checkpoint_latest.*` on Drive, then delete the local copy. Never raises."""
    try:
        _prepare_directory(dropbox.directory)
        sha256, byte_count = atomic_copy(checkpoint_ply, dropbox.directory / CHECKPOINT_PLY_NAME)
        atomic_write_json(
            dropbox.directory / CHECKPOINT_JSON_NAME,
            {
                "step": step,
                "totalSteps": metrics.get("totalSteps"),
                "splatCount": metrics.get("splatCount"),
                "sha256": sha256,
                "byteCount": byte_count,
                "psnr": metrics.get("psnr"),
                "evalPsnr": metrics.get("evalPsnr"),
                "updatedAt": utc_now_iso(),
            },
        )
    except Exception as exc:
        emit_dropbox_warning(
            emit_fn, f"Could not save the step {step} checkpoint to Google Drive: {exc}", phase="training"
        )
        return False
    finally:
        try:
            checkpoint_ply.unlink(missing_ok=True)
        except OSError:
            pass
    emit_fn(
        {
            "kind": "log",
            "phase": "training",
            "subphase": "drive_dropbox",
            "detail": f"Saved the step {step} checkpoint to Google Drive",
        }
    )
    return True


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
        _prepare_directory(directory)
        # A retry into the same folder must not look finished while its files are being replaced.
        (directory / DRIVE_DONE_NAME).unlink(missing_ok=True)
        entries = []
        for kind, path in artifacts:
            sha256, byte_count = atomic_copy(path, directory / path.name)
            entries.append(
                {"kind": kind, "filename": path.name, "byteCount": byte_count, "sha256": sha256}
            )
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
            emit_fn, f"Could not save the results to Google Drive: {exc}", phase="completed"
        )
        return False
    noun = "artifact" if len(entries) == 1 else "artifacts"
    emit_fn(
        {
            "kind": "log",
            "phase": "completed",
            "subphase": "drive_dropbox",
            "detail": f"Google Drive drop-box synced {len(entries)} {noun}",
            "driveDropboxSynced": True,
            "driveDropboxPath": str(directory),
        }
    )
    return True


def _colab_flush() -> None:
    from google.colab import drive  # type: ignore[import-not-found]

    drive.flush_and_unmount(timeout_ms=DRIVE_FLUSH_TIMEOUT_MS)


def _colab_unassign() -> None:
    from google.colab import runtime  # type: ignore[import-not-found]

    runtime.unassign()


def flush_drive_and_unassign(
    *,
    emit_fn: EmitFn,
    flush_fn: Callable[[], None] = _colab_flush,
    unassign_fn: Callable[[], None] = _colab_unassign,
    is_claimed: Callable[[], bool] = lambda: False,
) -> bool:
    """Push pending Drive uploads, then release this Colab VM. Never raises.

    Drive uploads in the background, so if the flush fails the VM may hold the only copy and is
    kept running. The flush can take minutes, so `is_claimed` is checked again after it.
    """
    try:
        flush_fn()
        if hasattr(os, "sync"):
            os.sync()
    except Exception as exc:
        emit_dropbox_warning(
            emit_fn,
            f"Google Drive did not finish uploading, so the VM was left running: {exc}",
            phase="completed",
        )
        return False
    if is_claimed():
        return False
    try:
        unassign_fn()
    except Exception as exc:
        emit_dropbox_warning(
            emit_fn, f"The VM may still be running; unassign reported: {exc}", phase="completed"
        )
        return False
    return True


def wait_for_client_ack_or_unassign(
    dropbox: DriveDropbox,
    output_dir: Path,
    *,
    emit_fn: EmitFn,
    poll_seconds: float = 2.0,
    unassign: Callable[[], bool] | None = None,
) -> str:
    """Wait for `<output_dir>/CLIENT_ACK`; release the VM if nobody claims the results in time.

    Call only after both `DONE` and `DRIVE_DONE` exist. Returns `disabled`, `client_acked`,
    `self_unassigned`, or `unassign_failed`.
    """
    grace = dropbox.self_unassign_grace_seconds
    if grace <= 0:
        return "disabled"
    if not is_on_mounted_volume(dropbox.directory):
        emit_dropbox_warning(
            emit_fn,
            "The drop-box folder is on the VM's own disk, so the VM was left running",
            phase="completed",
        )
        return "unassign_failed"
    ack = output_dir / CLIENT_ACK_NAME
    release = unassign or (
        lambda: flush_drive_and_unassign(emit_fn=emit_fn, is_claimed=ack.exists)
    )
    deadline = time.monotonic() + grace
    while not ack.exists():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if release():
                return "self_unassigned"
            return "client_acked" if ack.exists() else "unassign_failed"
        time.sleep(min(poll_seconds, remaining))
    return "client_acked"
