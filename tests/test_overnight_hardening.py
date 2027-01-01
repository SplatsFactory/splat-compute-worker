"""Unattended-run tests: loss/OOM recovery, held-out PSNR, preview pruning, and the Drive drop-box."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from splat_gpu_kernels import cli as kernels_cli
from splat_gpu_kernels import colab_bootstrap
from splat_gpu_kernels import dropbox as dbx
from splat_gpu_kernels.train import gsplat_trainer
from test_contract_conformance import SCHEMA_PATH, _load_json, _validate_def
from test_gpu_kernels_modular import _install_mcmc_training_mocks


class _Harness:
    """Runs the real training loop against numeric mocks, with failures injected per raster call."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: int = 8):
        self.names = [f"view_{i:02d}.jpg" for i in range(frames)]
        self.capture = tmp_path / "capture"
        self.sparse = tmp_path / "sparse"
        self.out = tmp_path / "out"
        for folder in (self.capture, self.sparse):
            folder.mkdir()
        (self.sparse / "cameras.bin").write_bytes(b"cam")
        for name in self.names:
            (self.capture / name).write_bytes(b"img")
        monkeypatch.setitem(sys.modules, "scipy", None)
        monkeypatch.setitem(sys.modules, "scipy.spatial", None)
        self.trace = _install_mcmc_training_mocks(monkeypatch, frame_names=self.names)
        self.torch = sys.modules["torch"]
        self.gsplat = sys.modules["gsplat"]
        self.warnings: list[str] = []
        self.progress: list[dict[str, Any]] = []
        self.strategies: list[Any] = []

        base_strategy = self.gsplat.MCMCStrategy
        strategies = self.strategies

        class _Recorded(base_strategy):
            def __init__(self, **kwargs: Any):
                super().__init__(**kwargs)
                self.refine_stop_iter = kwargs["refine_stop_iter"]
                strategies.append(self)

        self.gsplat.MCMCStrategy = _Recorded

        def _fake_preview(path: Path, **kwargs: Any) -> int:
            path.write_bytes(b"preview")
            return 1

        monkeypatch.setattr(gsplat_trainer, "export_compact_gsplat_preview_ply", _fake_preview)

    def oom(self) -> Exception:
        return self.torch.cuda.OutOfMemoryError("CUDA out of memory")

    def fail_raster_on(self, calls: set[int]) -> None:
        original = self.gsplat.rasterization
        count = iter(range(1, 1_000_000))

        def _raster(**kwargs: Any) -> Any:
            if next(count) in calls:
                raise self.oom()
            return original(**kwargs)

        self.gsplat.rasterization = _raster

    def bad_loss_on(self, calls: set[int], value: float) -> None:
        functional = sys.modules["torch.nn.functional"]
        original = functional.l1_loss
        count = iter(range(1, 1_000_000))

        def _l1(a: Any, b: Any) -> Any:
            loss = original(a, b)
            if next(count) in calls:
                loss.val = value
            return loss

        functional.l1_loss = _l1

    def run(self, iterations: int = 10, **overrides: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "sparse_dir": self.sparse,
            "images_dir": self.capture,
            "undistort_dir": self.out / "undist",
            "output_dir": self.out,
            "final_ply_name": "final.ply",
            "iterations": iterations,
            "max_splats": 5000,
            "preview_interval": 1000,
            "preview_max_splats": 100,
            "render_interval": 1000,
            "device": "cpu",
            "on_warning": self.warnings.append,
            "on_progress": self.progress.append,
        }
        return gsplat_trainer.run_gsplat_training(**{**kwargs, **overrides})


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Harness:
    return _Harness(tmp_path, monkeypatch)


# --- Training loop ---------------------------------------------------------------------------


def test_uncoloured_points_start_grey_because_black_ones_never_train():
    assert gsplat_trainer.initial_colors([(0, 0, 0), (255, 0, 51)]) == [[0.5, 0.5, 0.5], [1.0, 0.0, 0.2]]


def test_a_collapsed_run_stops_but_one_with_uneven_photos_goes_on():
    uneven = [15.0, 25.0] * 30
    gsplat_trainer.stop_if_collapsed(uneven + [15.0] * 6, 16251, 30000)
    with pytest.raises(RuntimeError, match="step 17751 of 30000.*from 20.0 to 14.0 dB"):
        gsplat_trainer.stop_if_collapsed(uneven + [14.0] * 12, 17751, 30000)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_loss_skips_the_step_and_training_finishes(harness: _Harness, bad: float):
    harness.bad_loss_on({3, 4}, bad)
    outcome = harness.run(10)
    assert outcome["finalPly"].is_file()
    # No backward pass, optimizer step or strategy step ran for the two bad steps.
    assert len(harness.trace["losses"]) == 8
    assert len(harness.trace["post_backward_lrs"]) == 8
    assert harness.trace["step_order"].count("opt") == 8 * 6
    assert [w for w in harness.warnings if "NaN or infinite" in w] == harness.warnings
    assert len(harness.warnings) == 2


def test_non_finite_loss_aborts_only_after_more_than_twenty_in_a_row(harness: _Harness):
    harness.bad_loss_on(set(range(1, 21)) | set(range(22, 42)), math.nan)
    assert harness.run(45)["cancelled"] is False

    harness.bad_loss_on(set(range(1, 22)), math.nan)
    with pytest.raises(RuntimeError, match="diverged.*21 consecutive"):
        harness.run(45)


def test_oom_stops_densification_warns_and_continues(harness: _Harness):
    cleared: list[int] = []
    harness.torch.cuda.empty_cache = lambda: cleared.append(1)
    harness.fail_raster_on({4})
    outcome = harness.run(10)
    assert outcome["finalPly"].is_file()
    assert harness.strategies[-1].refine_stop_iter == 3
    assert len(harness.trace["losses"]) == 9
    assert len(harness.warnings) == 1 and "out of memory at step 4" in harness.warnings[0]
    assert cleared


def test_oom_stops_and_saves_only_after_more_than_five_in_a_row(harness: _Harness):
    harness.fail_raster_on(set(range(1, 6)) | set(range(7, 12)))
    assert harness.run(20)["cancelled"] is False

    harness.fail_raster_on(set(range(1, 7)))
    with pytest.raises(RuntimeError, match="before the first step finished"):
        harness.run(20)

    # A paid run once lost everything here. Now it keeps what it had.
    harness.fail_raster_on(set(range(4, 10)))
    outcome = harness.run(20)
    assert outcome["iterations"] == 3 and outcome["finalPly"].is_file()
    assert "saved as it was" in harness.warnings[-1]


def test_oom_during_densification_stops_only_if_splat_tensors_were_left_mismatched(
    harness: _Harness, monkeypatch
):
    strategy_cls = harness.gsplat.MCMCStrategy
    original = strategy_cls.step_post_backward

    def _post(self: Any, *args: Any, **kwargs: Any) -> None:
        if args[3] == 2:
            raise harness.oom()
        original(self, *args, **kwargs)

    monkeypatch.setattr(strategy_cls, "step_post_backward", _post)
    monkeypatch.setattr(gsplat_trainer, "_splat_tensors_are_consistent", lambda p, o: True)
    assert harness.run(6)["cancelled"] is False
    monkeypatch.setattr(gsplat_trainer, "_splat_tensors_are_consistent", lambda p, o: False)
    assert harness.run(6)["iterations"] == 2


class _Param:
    def __init__(self, *shape: int):
        self.shape = shape


def _optimizer(param: _Param, state: dict[str, Any]) -> Any:
    return types.SimpleNamespace(param_groups=[{"params": [param]}], state={param: state})


def _adam_state(*shape: int, **overrides: Any) -> dict[str, Any]:
    return {"step": 1, "exp_avg": _Param(*shape), "exp_avg_sq": _Param(*shape), **overrides}


def test_splat_tensor_consistency_check():
    def _check(param: _Param, state: dict[str, Any]) -> bool:
        means = _Param(5, 3)
        params = {"means": means, "shN": param}
        optimizers = {"means": _optimizer(means, _adam_state(5, 3)), "shN": _optimizer(param, state)}
        return gsplat_trainer._splat_tensors_are_consistent(params, optimizers)

    assert _check(_Param(5, 15, 3), _adam_state(5, 15, 3))
    assert not _check(_Param(4, 15, 3), _adam_state(4, 15, 3))
    assert not _check(_Param(5, 15, 3), _adam_state(4, 15, 3))
    # Same row count, wrong trailing shape.
    assert not _check(_Param(5, 15, 3), _adam_state(5, 15, 3, exp_avg_sq=_Param(5, 3)))
    # Adam creates `step`, `exp_avg` and `exp_avg_sq` in turn, so an OOM can leave any prefix.
    assert not _check(_Param(5, 15, 3), {})
    assert not _check(_Param(5, 15, 3), {"step": 1})
    assert not _check(_Param(5, 15, 3), {"step": 1, "exp_avg": _Param(5, 15, 3)})

    means = _Param(5, 3)
    stale = {"means": _optimizer(_Param(5, 3), _adam_state(5, 3))}
    assert not gsplat_trainer._splat_tensors_are_consistent({"means": means}, stale)


@pytest.mark.parametrize("failing_call", [1, 3, 6, 6 * 4 + 2])
def test_oom_inside_optimizer_updates_ends_the_run_cleanly(
    harness: _Harness, monkeypatch, failing_call: int
):
    """Covers Adam's first allocation, between optimizers, the last optimizer, and a later step."""
    adam = harness.torch.optim.Adam
    original = adam.step
    calls = iter(range(1, 1_000_000))

    def _step(self: Any) -> None:
        if next(calls) == failing_call:
            raise harness.oom()
        original(self)

    monkeypatch.setattr(adam, "step", _step)
    monkeypatch.setattr(gsplat_trainer, "_splat_tensors_are_consistent", lambda p, o: False)
    completed_steps = (failing_call - 1) // 6
    if completed_steps == 0:
        with pytest.raises(RuntimeError, match="before the first step finished"):
            harness.run(10)
    else:
        assert harness.run(10)["iterations"] == completed_steps
    # The learning rate and strategy only move for steps where all six optimizers finished.
    assert harness.trace["step_order"].count("sched") == completed_steps
    assert len(harness.trace["post_backward_lrs"]) == completed_steps
    assert (harness.out / "final.ply").exists() == (completed_steps > 0)


def test_final_export_retries_from_host_memory_after_oom(harness: _Harness):
    original = harness.gsplat.export_splats
    attempts: list[str] = []

    def _export(*args: Any, save_to: str, **kwargs: Any) -> None:
        attempts.append(save_to)
        if len(attempts) == 1:
            raise harness.oom()
        original(*args, save_to=save_to, **kwargs)

    harness.gsplat.export_splats = _export
    assert harness.run(3)["finalPly"].read_bytes() == b"ply"
    assert len(attempts) == 2


def test_interrupted_final_export_leaves_no_partial_file(harness: _Harness):
    def _export(*args: Any, save_to: str, **kwargs: Any) -> None:
        Path(save_to).write_bytes(b"half")
        raise OSError("No space left on device")

    harness.gsplat.export_splats = _export
    with pytest.raises(OSError, match="No space"):
        harness.run(3)
    assert not (harness.out / "final.ply").exists()


def test_failed_or_non_finite_evaluation_clears_the_old_score(harness: _Harness, monkeypatch):
    scores = iter([20.0, math.nan, harness.oom(), math.inf])

    def _score(*args: Any, **kwargs: Any) -> float:
        score = next(scores)
        if isinstance(score, Exception):
            raise score
        return score

    monkeypatch.setattr(gsplat_trainer, "_mean_holdout_psnr", _score)
    outcome = harness.run(8, eval_split_every=4, eval_interval=2)
    assert {p["currentStep"]: p.get("evalPsnr") for p in harness.progress} == {
        1: None, 2: 20.0, 4: None, 6: None, 8: None
    }
    assert outcome["evalPsnr"] is None
    assert len(harness.warnings) == 3


def test_eval_split_holds_frames_out_and_reports_psnr(harness: _Harness):
    outcome = harness.run(16, eval_split_every=4, eval_interval=5)
    held_out = {"view_00.jpg", "view_04.jpg"}
    # 16 training decodes plus 2 held-out decodes at steps 5, 10, 15 and 16.
    decoded = harness.trace["frame_sequence"]
    assert len(decoded) == 16 + 4 * 2
    assert sum(name in held_out for name in decoded) == 4 * 2
    assert outcome["evalFrameCount"] == 2
    assert outcome["frameCount"] == 8
    assert isinstance(outcome["evalPsnr"], float)
    assert "evalPsnr" not in harness.progress[0]
    assert [p["currentStep"] for p in harness.progress if "evalPsnr" in p] == [5, 10, 15, 16]


def test_eval_split_still_reports_a_final_score_when_the_last_step_is_skipped(harness: _Harness):
    harness.bad_loss_on({10}, math.nan)
    assert harness.run(10, eval_split_every=4)["evalPsnr"] is not None


@pytest.mark.parametrize(("every", "warned"), [(0, False), (1, True), (2, False), (100, True)])
def test_eval_split_edge_cases(harness: _Harness, every: int, warned: bool):
    outcome = harness.run(4, eval_split_every=every)
    assert (outcome["evalPsnr"] is None) == (every != 2)
    assert bool(harness.warnings) == warned


def test_eval_split_needs_four_training_frames():
    frames = [{"name": str(i)} for i in range(6)]
    train, held_out = gsplat_trainer.split_train_eval_frames(frames, 3)
    assert [f["name"] for f in held_out] == ["0", "3"]
    assert len(train) == 4
    assert gsplat_trainer.split_train_eval_frames(frames, 2) == (frames, [])
    assert gsplat_trainer.split_train_eval_frames(frames[:5], 3) == (frames[:5], [])


def test_only_the_two_newest_previews_stay_on_disk(harness: _Harness):
    present_at_emit: list[list[str]] = []

    def _on_preview(path: Path, step: int) -> None:
        present_at_emit.append(sorted(p.name for p in harness.out.glob("preview_step_*.ply")))

    harness.run(10, preview_interval=2, on_preview_splat=_on_preview)
    left = sorted(p.name for p in harness.out.glob("preview_step_*.ply"))
    assert left == ["preview_step_000006.ply", "preview_step_000008.ply"]
    # The previous preview is still there while a new one is announced.
    assert "preview_step_000006.ply" in present_at_emit[-1]


def test_preview_pruning_goes_by_write_time_not_step(tmp_path: Path):
    for index, step in enumerate((9000, 1000, 2000)):
        path = tmp_path / f"preview_step_{step:06d}.ply"
        path.write_bytes(b"x")
        os.utime(path, (index, index))
    gsplat_trainer.prune_preview_plys(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "preview_step_001000.ply",
        "preview_step_002000.ply",
    ]


def test_preview_pruning_survives_concurrent_removal_and_odd_files(tmp_path: Path, monkeypatch):
    for index in range(4):
        path = tmp_path / f"preview_step_{index:06d}.ply"
        path.write_bytes(b"x")
        os.utime(path, (index, index))
    (tmp_path / "preview_step_link.ply").symlink_to(tmp_path / "elsewhere")
    (tmp_path / "preview_step_dir.ply").mkdir()
    original = Path.lstat

    def _vanishes(self: Path) -> os.stat_result:
        if self.name == "preview_step_000003.ply":
            self.unlink(missing_ok=True)
        return original(self)

    monkeypatch.setattr(Path, "lstat", _vanishes)
    gsplat_trainer.prune_preview_plys(tmp_path)
    monkeypatch.undo()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "preview_step_000001.ply",
        "preview_step_000002.ply",
        "preview_step_dir.ply",
        "preview_step_link.ply",
    ]


def test_preview_pruning_errors_only_warn(harness: _Harness, monkeypatch):
    def _fail(output_dir: Path) -> None:
        raise PermissionError("read-only file system")

    monkeypatch.setattr(gsplat_trainer, "prune_preview_plys", _fail)
    outcome = harness.run(5, preview_interval=2, on_preview_splat=lambda path, step: None)
    assert outcome["finalPly"].is_file()
    assert len(harness.warnings) == 2 and "read-only" in harness.warnings[0]


def test_checkpoint_hook_runs_on_interval_but_not_on_the_last_step(harness: _Harness):
    seen: list[tuple[int, bool, dict[str, Any]]] = []
    harness.run(
        9,
        checkpoint_interval=3,
        on_checkpoint=lambda path, step, metrics: seen.append((step, path.is_file(), metrics)),
    )
    assert [(step, exists) for step, exists, _ in seen] == [(3, True), (6, True)]
    assert seen[0][2]["totalSteps"] == 9
    assert {"splatCount", "psnr", "evalPsnr"} <= seen[0][2].keys()


def test_failing_checkpoint_hook_does_not_stop_training(harness: _Harness):
    def _fail(path: Path, step: int, metrics: dict[str, Any]) -> None:
        raise OSError("disk full")

    assert harness.run(6, checkpoint_interval=3, on_checkpoint=_fail)["finalPly"].is_file()
    assert "disk full" in harness.warnings[0]
    assert not list(harness.out.glob("checkpoint_step_*"))


# --- Drop-box --------------------------------------------------------------------------------


def _mounts(path: Path, *entries: tuple[str, Path, str]) -> None:
    lines = [
        f"{device} {str(mount).replace(' ', chr(92) + '040')} {fs_type} rw 0 0"
        for device, mount, fs_type in entries
    ]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def drive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder that `/proc/mounts` lists as a live Google Drive mount."""
    root = tmp_path / "content drive"
    root.mkdir()
    table = tmp_path / "mounts"
    _mounts(table, ("overlay", Path("/"), "overlay"), ("drive", root, "fuse.drive"))
    monkeypatch.setattr(dbx, "PROC_MOUNTS", table)
    return root


def _unmount(tmp_path: Path) -> None:
    _mounts(tmp_path / "mounts", ("overlay", Path("/"), "overlay"))


INVALID_DIRECTORIES = [
    None, "", "  ", 7, "relative/dir", "/", "/a/../b", "/a/..", "/a/./b", "/a//b", "/a//", "//a", "/a\0b",
]


@pytest.mark.parametrize("bad", INVALID_DIRECTORIES)
def test_dropbox_directory_rejects_unsafe_paths(bad: Any):
    with pytest.raises(ValueError):
        dbx.validate_dropbox_directory(bad)


@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        ({"directory": "/content/drive/MyDrive/Splats Factory/Jobs/j1/"}, True),
        ({"directory": "/a", "sceneName": None, "attemptID": None}, True),
        ({"directory": "/a", "checkpointIntervalSteps": 0, "selfUnassignGraceSeconds": 9}, True),
        *(({"directory": bad}, False) for bad in INVALID_DIRECTORIES),
        ([], False),
        ({}, False),
        ({"directory": "/a", "surprise": 1}, False),
        ({"directory": "/a", "checkpointIntervalSteps": -1}, False),
        ({"directory": "/a", "checkpointIntervalSteps": None}, False),
        ({"directory": "/a", "selfUnassignGraceSeconds": True}, False),
        ({"directory": "/a", "sceneName": 5}, False),
        ({"directory": "/a", "attemptID": ["x"]}, False),
    ],
)
def test_parse_dropbox_agrees_with_the_contract_schema(raw: Any, valid: bool):
    assert (_validate_def(_load_json(SCHEMA_PATH), "DriveDropbox", raw) == []) == valid
    if valid:
        assert dbx.parse_dropbox(raw).directory == Path(raw["directory"])
    else:
        with pytest.raises(ValueError):
            dbx.parse_dropbox(raw)


def test_only_a_live_google_drive_mount_counts(tmp_path: Path, drive: Path):
    table, root = tmp_path / "mounts", ("overlay", Path("/"), "overlay")
    assert dbx.is_on_google_drive(drive / "MyDrive" / "new folder")
    assert not dbx.is_on_google_drive(tmp_path)
    assert not dbx.is_on_google_drive(tmp_path / "content drive2")
    for fs_type in ("tmpfs", "fuse.sshfs", "ext4"):
        _mounts(table, root, ("other", drive, fs_type))
        assert not dbx.is_on_google_drive(drive / "job")
    # Something mounted over Drive, at the same point or deeper, hides it.
    _mounts(table, root, ("drive", drive, "fuse.drive"), ("tmpfs", drive, "tmpfs"))
    assert not dbx.is_on_google_drive(drive / "job")
    _mounts(table, root, ("drive", drive, "fuse.drive"), ("tmpfs", drive / "job", "tmpfs"))
    assert not dbx.is_on_google_drive(drive / "job")
    table.unlink()
    assert not dbx.is_on_google_drive(drive / "job")


def test_symlinked_destination_folder_is_refused(tmp_path: Path, drive: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (drive / "real").mkdir()
    (drive / "escape").symlink_to(outside)
    (drive / "inside").symlink_to(drive / "real")
    final = tmp_path / "final.ply"
    final.write_bytes(b"x")
    for name in ("escape", "inside"):
        events: list[dict[str, Any]] = []
        assert not _sync_final(dbx.DriveDropbox(drive / name / "job"), final, events)
        assert "symbolic link" in events[-1]["detail"]
    assert not list(outside.iterdir()) and not list((drive / "real").iterdir())


def _sync_final(box: dbx.DriveDropbox, final: Path, events: list[dict[str, Any]]) -> bool:
    return dbx.sync_final_artifacts(
        box, [("splat-ply", final)], job_id="j", stage="train", metrics={}, emit_fn=events.append
    )


@pytest.mark.parametrize("source", ["symlink", "folder", "fifo"])
def test_drive_delivery_refuses_a_source_that_is_not_a_regular_file(tmp_path: Path, drive: Path, source: str):
    final = tmp_path / "final.ply"
    if source == "symlink":
        (tmp_path / "secret").write_bytes(b"secret")
        final.symlink_to(tmp_path / "secret")
    elif source == "folder":
        final.mkdir()
    else:
        os.mkfifo(final)
    events: list[dict[str, Any]] = []
    assert not _sync_final(dbx.DriveDropbox(drive / "job"), final, events)
    assert events[-1]["kind"] == "warning" and "final.ply" in events[-1]["detail"]
    assert not list((drive / "job").iterdir())


def test_atomic_copy_never_leaves_a_partial_file(tmp_path: Path, monkeypatch):
    source, target = tmp_path / "a.ply", tmp_path / "out" / "a.ply"
    target.parent.mkdir()
    target.write_bytes(b"old")
    payload = os.urandom(dbx.COPY_CHUNK_BYTES * 2 + 17)
    source.write_bytes(payload)

    def _broken_fsync(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(dbx.os, "fsync", _broken_fsync)
        with pytest.raises(OSError):
            dbx.atomic_copy(source, target)
    assert target.read_bytes() == b"old"
    assert [p.name for p in target.parent.iterdir()] == ["a.ply"]

    def _unsupported_fsync(fd: int) -> None:
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(dbx.os, "fsync", _unsupported_fsync)
    assert dbx.atomic_copy(source, target) == (hashlib.sha256(payload).hexdigest(), len(payload))
    assert target.read_bytes() == payload


def test_atomic_write_never_follows_a_planted_temp_symlink(tmp_path: Path, monkeypatch):
    victim = tmp_path / "victim"
    victim.write_text("keep")
    source = tmp_path / "source"
    source.write_text("new")
    monkeypatch.setattr(dbx.secrets, "token_hex", lambda n: "guessed")
    planted = tmp_path / ".tmp-guessed-target"
    planted.symlink_to(victim)
    with pytest.raises(FileExistsError):
        dbx.atomic_copy(source, tmp_path / "target")
    assert victim.read_text() == "keep"
    assert planted.is_symlink()
    assert not (tmp_path / "target").exists()

    # A symlink at the destination itself is replaced, not written through.
    monkeypatch.undo()
    (tmp_path / "target").symlink_to(victim)
    dbx.atomic_copy(source, tmp_path / "target")
    assert victim.read_text() == "keep" and not (tmp_path / "target").is_symlink()


def test_checkpoints_replace_the_latest_and_remove_the_local_copy(tmp_path: Path, drive: Path):
    box = dbx.DriveDropbox(drive / "job")
    checkpoints = dbx.CheckpointSync(box, lambda event: None)
    for step, body in ((100, b"first"), (200, b"second")):
        local = tmp_path / f"checkpoint_step_{step}.ply"
        local.write_bytes(body)
        metrics = {"totalSteps": 1000, "splatCount": 42, "psnr": 25.0, "evalPsnr": None}
        checkpoints.save(local, step, metrics)
        assert not local.exists() and not checkpoints.has_unsaved
    assert sorted(p.name for p in box.directory.iterdir()) == [
        "checkpoint_latest.json",
        "checkpoint_latest.ply",
    ]
    assert (box.directory / "checkpoint_latest.ply").read_bytes() == b"second"
    info = json.loads((box.directory / "checkpoint_latest.json").read_text())
    assert info == checkpoints.saved
    assert info.pop("updatedAt").endswith("Z")
    assert info == {
        "step": 200,
        "totalSteps": 1000,
        "splatCount": 42,
        "sha256": hashlib.sha256(b"second").hexdigest(),
        "byteCount": 6,
        "psnr": 25.0,
        "evalPsnr": None,
    }


def test_checkpoint_waits_on_the_vm_while_drive_is_away(tmp_path: Path, drive: Path):
    events: list[dict[str, Any]] = []
    box = dbx.DriveDropbox(drive / "job")
    checkpoints = dbx.CheckpointSync(box, events.append)
    _unmount(tmp_path)
    first, second = tmp_path / "checkpoint_1.ply", tmp_path / "checkpoint_2.ply"
    first.write_bytes(b"1")
    checkpoints.save(first, 1, {})
    assert first.exists() and checkpoints.has_unsaved
    second.write_bytes(b"2")
    checkpoints.save(second, 2, {})
    # Only the newest one is kept, so a long Drive outage cannot fill the disk.
    assert not first.exists() and second.exists()
    assert [e["kind"] for e in events] == ["warning", "warning"]
    assert "not mounted" in events[0]["detail"] and not box.directory.exists()

    _mounts(tmp_path / "mounts", ("drive", drive, "fuse.drive"))
    checkpoints.retry_unsaved()
    assert not checkpoints.has_unsaved and not second.exists()
    assert (box.directory / "checkpoint_latest.ply").read_bytes() == b"2"


def test_success_and_failure_markers_never_coexist(tmp_path: Path, drive: Path):
    box = dbx.DriveDropbox(drive / "job")
    final = tmp_path / "final.ply"
    final.write_bytes(b"x")

    def _markers() -> set[str]:
        return {p.name for p in box.directory.iterdir()} & {"DRIVE_DONE", "failure.json"}

    def _fail() -> bool:
        return dbx.sync_failure_report(
            box, [], job_id="j", stage="train", error="e", traceback_text="t", checkpoint=None,
            emit_fn=lambda e: None,
        )

    assert _sync_final(box, final, []) and _markers() == {"DRIVE_DONE"}
    assert _fail() and _markers() == {"failure.json"}
    assert _sync_final(box, final, []) and _markers() == {"DRIVE_DONE"}
    # An interrupted retry must not still look finished.
    assert not _sync_final(box, tmp_path / "gone.ply", []) and _markers() == set()


# --- VM handoff ------------------------------------------------------------------------------


class _Handoff:
    def __init__(self, tmp_path: Path, drive: Path, grace: int = 1):
        self.out = tmp_path / "job_out"
        self.out.mkdir()
        self.claim = self.out / "HANDOFF_CLAIM"
        self.box = dbx.DriveDropbox(drive / "job", self_unassign_grace_seconds=grace)
        self.box.directory.mkdir()
        (self.box.directory / "DRIVE_DONE").write_text("{}")
        self.calls: list[str] = []
        self.events: list[dict[str, Any]] = []

    def run(self, **hooks: Any) -> str:
        defaults = {
            "flush_fn": lambda: self.calls.append("flush"),
            "unassign_fn": lambda: self.calls.append("unassign"),
            "poll_seconds": 0.02,
        }
        return dbx.wait_for_client_claim_or_unassign(
            self.box,
            self.out,
            marker_name="DRIVE_DONE",
            emit_fn=self.events.append,
            **{**defaults, **hooks},
        )


@pytest.fixture
def handoff(tmp_path: Path, drive: Path, monkeypatch: pytest.MonkeyPatch) -> _Handoff:
    """A finished job whose grace period passes instantly, one fake second per poll."""
    clock = [0.0]
    monkeypatch.setattr(dbx.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(dbx.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + 1))
    return _Handoff(tmp_path, drive)


def _raise(exc: Exception) -> Any:
    raise exc


@pytest.mark.parametrize("name", ["HANDOFF_CLAIM", "CLIENT_ACK"])
def test_client_claim_during_the_grace_period_keeps_the_vm(handoff: _Handoff, name: str):
    (handoff.out / name).write_text("client")
    assert handoff.run() == "client_claimed"
    assert handoff.calls == []
    assert (handoff.out / name).read_text() == "client"


def test_client_wins_a_claim_made_at_the_last_moment(handoff: _Handoff, monkeypatch):
    """The client's file appears after the final poll and before the worker's own create."""
    original = dbx._open_exclusive

    def _client_first(path: Path) -> int:
        path.write_text("client")
        return original(path)

    monkeypatch.setattr(dbx, "_open_exclusive", _client_first)
    assert handoff.run() == "client_claimed"
    assert handoff.calls == []
    assert handoff.claim.read_text() == "client"


def test_worker_wins_then_flushes_and_unassigns(handoff: _Handoff):
    def _flush() -> None:
        handoff.calls.append("flush")
        # A client arriving now cannot take the claim.
        with pytest.raises(FileExistsError):
            os.open(handoff.claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)

    assert handoff.run(flush_fn=_flush) == "self_unassigned"
    assert handoff.calls == ["flush", "unassign"]
    assert handoff.claim.read_text() == "worker"


@pytest.mark.parametrize("polls_before_upload", [0, 1, 2])
def test_uploaded_client_claim_is_confirmed_and_keeps_the_vm(
    handoff: _Handoff, monkeypatch, polls_before_upload: int
):
    """The last case uploads during the final wait, after which the grace period is over."""
    handoff.box = dbx.DriveDropbox(handoff.box.directory, self_unassign_grace_seconds=2)
    advance, polls = dbx.time.sleep, []

    def _upload() -> None:
        if len(polls) == polls_before_upload:
            (handoff.out / "CLIENT_CLAIM").write_text("client")

    def _sleep(seconds: float) -> None:
        advance(seconds)
        polls.append(seconds)
        _upload()

    monkeypatch.setattr(dbx.time, "sleep", _sleep)
    _upload()
    assert handoff.run() == "client_claimed"
    assert len(polls) == polls_before_upload
    assert handoff.calls == []
    assert handoff.claim.read_text() == "client"


def test_a_symlink_is_not_a_client_claim(handoff: _Handoff):
    (handoff.out / "CLIENT_CLAIM").symlink_to(handoff.box.directory / "DRIVE_DONE")
    assert handoff.run() == "self_unassigned"


def test_a_claim_that_cannot_be_written_leaves_the_vm_to_the_client(handoff: _Handoff, monkeypatch):
    monkeypatch.setattr(dbx.os, "write", lambda *a: _raise(OSError(errno.ENOSPC, "Disk full")))
    assert handoff.run() == "unassign_failed"
    assert handoff.calls == []
    assert handoff.claim.read_text() == "client"
    assert "Disk full" in handoff.events[-1]["detail"]


def test_time_limit_releases_the_vm_even_on_a_full_disk(handoff: _Handoff, monkeypatch):
    monkeypatch.setattr(dbx, "_write_atomic", lambda *a: _raise(OSError(errno.ENOSPC, "Disk full")))

    def _no_events(event: dict[str, Any]) -> None:
        assert handoff.calls == ["unassign"]
        raise OSError(errno.ENOSPC, "Disk full")

    with pytest.raises(OSError):
        dbx.release_vm_at_wall_limit(
            handoff.box,
            handoff.out,
            emit_fn=_no_events,
            flush_fn=lambda: _raise(ValueError("flush failed")),
            unassign_fn=lambda: handoff.calls.append("unassign"),
        )
    assert handoff.calls == ["unassign"]


def test_failed_flush_keeps_the_vm_and_gives_it_to_the_client(handoff: _Handoff):
    assert handoff.run(flush_fn=lambda: _raise(ValueError("flush failed"))) == "unassign_failed"
    assert handoff.calls == []
    assert handoff.claim.read_text() == "client"
    assert "left running" in handoff.events[-1]["detail"]


def test_failed_unassign_keeps_the_claim_because_drive_is_complete(handoff: _Handoff):
    assert handoff.run(unassign_fn=lambda: _raise(RuntimeError("no kernel"))) == "unassign_failed"
    assert handoff.claim.read_text() == "worker"


@pytest.mark.parametrize("problem", ["unmounted", "tmpfs", "marker"])
def test_drive_lost_between_sync_and_unassign_keeps_the_vm(
    handoff: _Handoff, tmp_path: Path, drive: Path, problem: str
):
    if problem == "unmounted":
        _unmount(tmp_path)
    elif problem == "tmpfs":
        _mounts(tmp_path / "mounts", ("tmpfs", drive, "tmpfs"))
    else:
        (handoff.box.directory / "DRIVE_DONE").unlink()
    assert handoff.run() == "unassign_failed"
    assert handoff.calls == []
    assert handoff.claim.read_text() == "client"


def test_zero_grace_disables_unassign(handoff: _Handoff):
    handoff.box = dbx.DriveDropbox(handoff.box.directory)
    assert handoff.run() == "disabled"
    assert handoff.calls == [] and not handoff.claim.exists()


@pytest.fixture
def colab_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(flush_and_unmount=lambda timeout_ms: calls.append("flush"))
    colab.runtime = types.SimpleNamespace(unassign=lambda: calls.append("unassign"))
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    return calls


def test_default_hooks_call_the_colab_api(handoff: _Handoff, colab_calls: list[str]):
    result = dbx.wait_for_client_claim_or_unassign(
        handoff.box, handoff.out, marker_name="DRIVE_DONE", emit_fn=handoff.events.append
    )
    assert (result, colab_calls) == ("self_unassigned", ["flush", "unassign"])


# --- run_job_dir wiring ----------------------------------------------------------------------


def _read_events(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _run_cli(tmp_path: Path, submission: dict[str, Any]) -> tuple[int, list[dict[str, Any]], Path]:
    job_dir, out_dir = tmp_path / "job_inputs", tmp_path / "job_out"
    job_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    (job_dir / "submission.json").write_text(json.dumps(submission))
    code = kernels_cli.run_job_dir(
        job_dir=job_dir, output_dir=out_dir, done_file=out_dir / "DONE"
    )
    events = _read_events(out_dir)
    schema = _load_json(SCHEMA_PATH)
    for event in events:
        assert not _validate_def(schema, "KernelNDJSONEvent", event), event
    return code, events, out_dir


@pytest.fixture
def waited(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Markers the CLI offered to release the VM for; DONE and the marker must already exist."""
    markers: list[str] = []

    def _wait(box: dbx.DriveDropbox, output_dir: Path, *, marker_name: str, emit_fn: Any, unassign_fn: Any) -> str:
        assert (output_dir / "DONE").is_file()
        assert not (output_dir / "EXIT_STATUS").exists()  # It promises that the handoff is over.
        assert (box.directory / marker_name).is_file()
        assert _read_events(output_dir)[-1]["kind"] in {"finished", "failed"}
        assert not (output_dir / "HANDOFF_CLAIM").exists()
        assert not (output_dir / "CLIENT_ACK").exists()
        markers.append(marker_name)
        return "client_claimed"

    monkeypatch.setattr(kernels_cli, "wait_for_client_claim_or_unassign", _wait)
    return markers


def _fake_stage(final: str, kind: str = "splat-ply", error: str | None = None) -> Any:
    def _stage(sub: dict[str, Any], *, output_dir: Path, emit_fn: Any, **kwargs: Any) -> dict[str, Any]:
        for phase, name, artifact_kind in (
            ("training", "preview_step_000100.ply", "preview-splat"),
            ("exporting", final, kind),
        ):
            if error is not None and phase == "exporting":
                raise RuntimeError(error)
            (output_dir / name).write_bytes(name.encode())
            report = {"kind": artifact_kind, "label": name, "remotePath": str(output_dir / name)}
            emit_fn({"kind": "artifact", "phase": phase, "remoteArtifact": report})
        emit_fn({"kind": "finished", "phase": "completed", "detail": "done"})
        return {"splatCount": 7, "psnr": 28.5, "cancelled": False, "finalPly": output_dir / final}

    return _stage


@pytest.mark.parametrize(
    ("stage", "kind", "filename"),
    [
        ("reconstruct", "reconstruction-bundle", "reconstruction-bundle.tar"),
        ("train", "splat-ply", "final.ply"),
        ("refine", "splat-ply", "refined.ply"),
    ],
)
def test_every_stage_delivers_to_drive_then_finishes_then_waits(
    tmp_path: Path, drive: Path, monkeypatch, waited: list[str], stage: str, kind: str, filename: str
):
    folder = drive / "job-1"
    monkeypatch.setattr(kernels_cli, f"run_{stage}_job", _fake_stage(filename, kind))
    original = kernels_cli.sync_final_artifacts

    def _sync(*args: Any, **kwargs: Any) -> bool:
        # A client polling during the copy must see no sign that the job is over.
        assert "finished" not in {e["kind"] for e in _read_events(tmp_path / "job_out")}
        assert not (tmp_path / "job_out" / "DONE").exists()
        return original(*args, **kwargs)

    monkeypatch.setattr(kernels_cli, "sync_final_artifacts", _sync)
    (tmp_path / "job_out").mkdir()
    for stale in ("HANDOFF_CLAIM", "CLIENT_CLAIM", "CLIENT_ACK", "CANCEL", "EXIT_STATUS"):
        (tmp_path / "job_out" / stale).write_text("left by an earlier job")
    for stale in ("CLIENT_CLAIM", "CANCEL"):
        (tmp_path / "job_out" / stale).unlink()
    (tmp_path / "job_out" / "CLIENT_CLAIM").symlink_to(tmp_path)
    (tmp_path / "job_out" / "CANCEL" / "folder").mkdir(parents=True)
    code, events, _ = _run_cli(
        tmp_path,
        {
            "stage": stage,
            "jobId": "job-1",
            "attemptId": "a1",
            "driveDropbox": {
                "directory": str(folder),
                "selfUnassignGraceSeconds": 5,
                "sceneName": "Courtyard",
            },
        },
    )
    assert code == 0
    assert waited == ["DRIVE_DONE"]
    assert not {"CLIENT_CLAIM", "CANCEL"} & {p.name for p in (tmp_path / "job_out").iterdir()}
    exit_status = json.loads((tmp_path / "job_out" / "EXIT_STATUS").read_text())
    assert (exit_status["outcome"], exit_status["handoff"]) == ("succeeded", "client_claimed")
    assert sorted(p.name for p in folder.iterdir()) == sorted(["DRIVE_DONE", filename, "manifest.json"])
    manifest = json.loads((folder / "manifest.json").read_text())
    done = json.loads((folder / "DRIVE_DONE").read_text())
    assert done == {"completedAt": manifest.pop("completedAt"), "manifest": "manifest.json"}
    assert manifest == {
        "schemaVersion": 1,
        "jobId": "job-1",
        "stage": stage,
        "outcome": "succeeded",
        "sceneName": "Courtyard",
        "attemptID": "a1",
        "metrics": {"splatCount": 7, "psnr": 28.5},
        "artifacts": [
            {
                "kind": kind,
                "filename": filename,
                "byteCount": len(filename),
                "sha256": hashlib.sha256(filename.encode()).hexdigest(),
            }
        ],
    }
    assert events[-2]["driveDropboxSynced"] is True
    assert events[-2]["driveDropboxPath"] == str(folder)
    assert events[-1]["kind"] == "finished"


@pytest.mark.parametrize("failure", ["drive", "config"])
def test_drive_problems_never_fail_the_job_or_release_the_vm(
    tmp_path: Path, drive: Path, monkeypatch, waited: list[str], failure: str
):
    monkeypatch.setattr(kernels_cli, "run_train_job", _fake_stage("final.ply"))
    _unmount(tmp_path)
    directory = str(drive / "job") if failure == "drive" else "../escape"
    code, events, out_dir = _run_cli(
        tmp_path,
        {"stage": "train", "driveDropbox": {"directory": directory, "selfUnassignGraceSeconds": 5}},
    )
    assert code == 0 and waited == []
    assert (out_dir / "DONE").is_file()
    assert "warning" in {e["kind"] for e in events}
    assert events[-1]["kind"] == "finished"
    assert not list(drive.iterdir())


def _failed_job(tmp_path: Path, drive: Path, stage: str = "train") -> tuple[int, list[dict[str, Any]], Path]:
    return _run_cli(
        tmp_path,
        {
            "stage": stage,
            "jobId": "job-f",
            "attemptId": "a1",
            "driveDropbox": {"directory": str(drive / "job"), "selfUnassignGraceSeconds": 5},
        },
    )


def test_failed_training_reports_to_drive_then_releases_the_vm(
    tmp_path: Path, drive: Path, monkeypatch, waited: list[str]
):
    failing = _fake_stage("final.ply", error="diverged password=hunter2")

    def _train(sub: dict[str, Any], *, output_dir: Path, checkpoints: Any, **kwargs: Any) -> Any:
        local = output_dir / "checkpoint_step_000050.ply"
        local.write_bytes(b"ckpt")
        checkpoints.save(local, 50, {"totalSteps": 100})
        return failing(sub, output_dir=output_dir, **kwargs)

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    code, events, _ = _failed_job(tmp_path, drive)
    assert code == 1 and waited == ["failure.json"]
    assert events[-1]["kind"] == "failed"
    assert sorted(p.name for p in (drive / "job").iterdir()) == [
        "checkpoint_latest.json",
        "checkpoint_latest.ply",
        "failure.json",
        "preview_step_000100.ply",
    ]
    raw = (drive / "job" / "failure.json").read_text()
    report = json.loads(raw)
    assert "hunter2" not in raw
    assert report["outcome"] == "failed" and report["error"].startswith("diverged")
    assert "RuntimeError" in report["traceback"]
    assert report["checkpoint"]["step"] == 50
    assert [a["filename"] for a in report["artifacts"]] == ["preview_step_000100.ply"]


@pytest.mark.parametrize("reason", ["drive gone", "unsaved checkpoint", "stray result", "other stage"])
def test_failed_job_keeps_the_vm_when_it_may_hold_the_only_copy(
    tmp_path: Path, drive: Path, monkeypatch, waited: list[str], reason: str
):
    stage = "reconstruct" if reason == "other stage" else "train"

    def _stage(sub: dict[str, Any], *, output_dir: Path, **kwargs: Any) -> Any:
        if reason == "drive gone":
            _unmount(tmp_path)
        elif reason == "unsaved checkpoint":
            local = output_dir / "checkpoint_step_000050.ply"
            local.write_bytes(b"ckpt")
            monkeypatch.setattr(
                dbx, "atomic_copy", lambda *a: _raise(OSError(errno.EDQUOT, "Drive is full"))
            )
            kwargs["checkpoints"].save(local, 50, {})
        elif reason == "stray result":
            (output_dir / "gsplat_100.ply").write_bytes(b"never announced")
        raise RuntimeError("boom")

    monkeypatch.setattr(kernels_cli, f"run_{stage}_job", _stage)
    code, events, out_dir = _failed_job(tmp_path, drive, stage)
    assert code == 1 and waited == []
    assert events[-1]["kind"] == "failed" and (out_dir / "DONE").is_file()
    if reason == "unsaved checkpoint":
        assert (out_dir / "checkpoint_step_000050.ply").exists()


def test_dropbox_can_come_from_the_kernel_job_input(tmp_path: Path, monkeypatch):
    seen: list[Any] = []

    def _train(sub: dict[str, Any], *, checkpoints: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(checkpoints.dropbox)
        return {}

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    (tmp_path / "job_inputs").mkdir()
    (tmp_path / "job_inputs" / "kernel-job-input.json").write_text(
        json.dumps({"driveDropbox": {"directory": str(tmp_path / "d"), "checkpointIntervalSteps": 9}})
    )
    _run_cli(tmp_path, {"stage": "train", "attemptId": "a2"})
    assert seen == [dbx.DriveDropbox(tmp_path / "d", checkpoint_interval_steps=9, attempt_id="a2")]


def test_train_job_end_to_end_with_holdout_and_checkpoints(
    harness: _Harness, tmp_path: Path, drive: Path, monkeypatch
):
    inputs = tmp_path / "job_inputs"
    model = inputs / "reconstruction" / "sparse" / "0"
    model.mkdir(parents=True)
    (model / "cameras.bin").write_bytes(b"cam")
    harness.capture.rename(inputs / "capture")
    monkeypatch.setattr(kernels_cli, "ensure_cuda_arch_env", lambda: None)
    monkeypatch.setitem(kernels_cli.run_train_job.__kwdefaults__, "ensure_cuda_arch_fn", lambda: None)
    code, events, out_dir = _run_cli(
        tmp_path,
        {
            "stage": "train",
            "jobId": "job-e2e",
            "trainingConfig": {"iterations": 10, "evalSplitEvery": 4},
            "driveDropbox": {"directory": str(drive), "checkpointIntervalSteps": 4},
        },
    )
    assert code == 0, events
    assert sorted(p.name for p in drive.iterdir()) == [
        "DRIVE_DONE",
        "checkpoint_latest.json",
        "checkpoint_latest.ply",
        "gsplat_10.ply",
        "manifest.json",
    ]
    assert json.loads((drive / "checkpoint_latest.json").read_text())["step"] == 8
    assert not list(out_dir.glob("checkpoint_step_*"))
    assert json.loads((drive / "manifest.json").read_text())["metrics"]["evalPsnr"] is not None
    last_progress = [e for e in events if e["kind"] == "progress"][-1]
    assert "evalPsnr" in last_progress["training"]
    assert "held-out" in last_progress["detail"]


# --- Foreground-kernel runs, where a client can only upload and download files ----------------


def _run_bootstrap(tmp_path: Path, submission: dict[str, Any], *args: str) -> tuple[int, dict[str, Any]]:
    """Run the Colab entry point. Returns its exit code and what it left in `EXIT_STATUS`."""
    job_dir, out_dir = tmp_path / "job_inputs", tmp_path / "job_out"
    job_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    (job_dir / "submission.json").write_text(json.dumps(submission))
    code = 0
    try:
        colab_bootstrap.main(
            ["--job-dir", str(job_dir), "--output-dir", str(out_dir), "--no-install", *args]
        )
    except SystemExit as exc:
        code = exc.code
    assert (out_dir / "DONE").is_file()
    schema = _load_json(SCHEMA_PATH)
    for event in _read_events(out_dir):
        assert not _validate_def(schema, "KernelNDJSONEvent", event), event
    status = json.loads((out_dir / "EXIT_STATUS").read_text())
    assert status.pop("endedAt").endswith("Z")
    assert status["exitCode"] == code
    return code, status


def test_artifact_events_carry_a_checksum_and_never_leave_the_output_folder(
    tmp_path: Path, drive: Path, monkeypatch
):
    body = os.urandom(dbx.COPY_CHUNK_BYTES + 5)
    secret = tmp_path / "secret.ply"
    secret.write_bytes(b"secret")

    def _train(sub: dict[str, Any], *, output_dir: Path, emit_fn: Any, **kwargs: Any) -> dict[str, Any]:
        (output_dir / "final.ply").write_bytes(body)
        (output_dir / "link.ply").symlink_to(secret)
        (output_dir / "folder.ply").mkdir()
        for name in ("final.ply", "link.ply", "folder.ply", "missing.ply", "../secret.ply"):
            report = {"kind": "splat-ply", "label": name, "remotePath": f"{output_dir}/{name}"}
            emit_fn({"kind": "artifact", "phase": "exporting", "remoteArtifact": report})
        for malformed in (None, 7, b"final.ply", "final\0.ply"):
            report = {"kind": "splat-ply", "label": "malformed", "remotePath": malformed}
            emit_fn({"kind": "artifact", "phase": "exporting", "remoteArtifact": report})
        return {}

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    code, events, _ = _run_cli(tmp_path, {"stage": "train", "driveDropbox": {"directory": str(drive / "j")}})
    assert code == 0
    [artifact] = [e["remoteArtifact"] for e in events if e["kind"] == "artifact"]
    assert artifact["label"] == "final.ply"
    assert artifact["sha256"] == hashlib.sha256(body).hexdigest()
    assert artifact["byteCount"] == len(body)
    assert len([e for e in events if e["kind"] == "warning" and "Skipped" in e["detail"]]) == 8
    assert sorted(p.name for p in (drive / "j").iterdir()) == ["DRIVE_DONE", "final.ply", "manifest.json"]


def test_an_artifact_swapped_for_a_symlink_after_the_check_is_not_read(tmp_path: Path):
    (tmp_path / "secret").write_bytes(b"secret")
    (tmp_path / "final.ply").symlink_to(tmp_path / "secret")
    with pytest.raises(OSError):
        kernels_cli._with_checksum({}, tmp_path / "final.ply")


@pytest.mark.parametrize("swapped", ["the file", "a link to it"])
def test_a_symlink_swapped_in_after_the_event_cannot_redirect_drive(
    tmp_path: Path, drive: Path, monkeypatch, colab_calls: list[str], swapped: str
):
    secret = tmp_path / "secret"
    secret.write_bytes(b"secret")

    def _train(sub: dict[str, Any], *, output_dir: Path, emit_fn: Any, **kwargs: Any) -> dict[str, Any]:
        final, link = output_dir / "final.ply", output_dir / "latest.ply"
        final.write_bytes(b"splat")
        link.symlink_to(final)
        reported = final if swapped == "the file" else link
        report = {"kind": "splat-ply", "label": "final", "remotePath": str(reported)}
        emit_fn({"kind": "artifact", "phase": "exporting", "remoteArtifact": report})
        reported.unlink()
        reported.symlink_to(secret)
        return {}

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    box = {"directory": str(drive / "job"), "selfUnassignGraceSeconds": 1}
    if swapped == "the file":
        _run_bootstrap(tmp_path, {"stage": "train", "driveDropbox": box})
        assert not list((drive / "job").iterdir())
        assert colab_calls == []  # Nothing was saved, so the VM stays up.
    else:
        _run_bootstrap(tmp_path, {"stage": "train", "driveDropbox": {**box, "selfUnassignGraceSeconds": 0}})
        assert (drive / "job" / "final.ply").read_bytes() == b"splat"
        assert (drive / "job" / "DRIVE_DONE").is_file()


@pytest.mark.parametrize("reason", ["cancel", "wall limit"])
def test_stopped_training_saves_its_checkpoint_and_reports_why(
    harness: _Harness, tmp_path: Path, drive: Path, monkeypatch, colab_calls: list[str], reason: str
):
    model = tmp_path / "job_inputs" / "reconstruction" / "sparse" / "0"
    model.mkdir(parents=True)
    (model / "cameras.bin").write_bytes(b"cam")
    harness.capture.rename(tmp_path / "job_inputs" / "capture")
    monkeypatch.setitem(kernels_cli.run_train_job.__kwdefaults__, "ensure_cuda_arch_fn", lambda: None)
    out_dir = tmp_path / "job_out"
    original = dbx.CheckpointSync.save

    def _save(self: Any, *args: Any) -> None:
        original(self, *args)
        if reason == "cancel":
            (out_dir / "CANCEL").touch()

    monkeypatch.setattr(dbx.CheckpointSync, "save", _save)
    # An hour of grace would hang the wall-limit case if it were not skipped.
    grace = 0 if reason == "cancel" else 3600
    code, status = _run_bootstrap(
        tmp_path,
        {
            "stage": "train",
            "trainingConfig": {"iterations": 10_000_000},
            "driveDropbox": {
                "directory": str(drive / "job"),
                "checkpointIntervalSteps": 4,
                "selfUnassignGraceSeconds": grace,
            },
        },
        *(() if reason == "cancel" else ("--max-wall-seconds", "0.2")),
    )
    last = _read_events(out_dir)[-1]
    report = json.loads((drive / "job" / "failure.json").read_text())
    assert report["checkpoint"]["step"] >= 4
    assert (drive / "job" / "checkpoint_latest.ply").is_file()
    assert report["error"] == last["detail"]
    if reason == "cancel":
        assert (code, status["outcome"], last["kind"]) == (130, "cancelled", "cancelled")
        assert colab_calls == []
    else:
        assert (code, status["outcome"], last["kind"]) == (1, "failed", "failed")
        assert last["detail"] == "Stopped at the 12-hour Google Colab safety limit."
        assert colab_calls == ["flush", "unassign"]
        assert (out_dir / "HANDOFF_CLAIM").read_text() == "worker"
        assert status["handoff"] == "self_unassigned"


@pytest.mark.parametrize("stage", ["reconstruct", "train", "refine"])
@pytest.mark.parametrize("drive_state", ["none", "ok", "gone"])
def test_time_limit_always_releases_the_vm(
    tmp_path: Path, drive: Path, monkeypatch, colab_calls: list[str], stage: str, drive_state: str
):
    def _stage(sub: dict[str, Any], *, output_dir: Path, cancel_ev: Any, **kwargs: Any) -> None:
        (output_dir / "unsaved.ply").write_bytes(b"only copy")
        (output_dir / "CLIENT_CLAIM").write_text("client")
        assert cancel_ev.wait(10)
        raise kernels_cli.JobStopped

    monkeypatch.setattr(kernels_cli, f"run_{stage}_job", _stage)
    if drive_state == "gone":
        _unmount(tmp_path)
    dropbox = {"directory": str(drive / "job"), "selfUnassignGraceSeconds": 3600}
    submission = {"stage": stage, **({} if drive_state == "none" else {"driveDropbox": dropbox})}
    code, status = _run_bootstrap(tmp_path, submission, "--max-wall-seconds", "0.1")
    assert colab_calls == (["unassign"] if drive_state == "none" else ["flush", "unassign"])
    assert (code, status["outcome"], status["handoff"]) == (1, "failed", "self_unassigned")
    assert (tmp_path / "job_out" / "HANDOFF_CLAIM").read_text() == "worker"
    assert (drive / "job" / "failure.json").exists() == (drive_state == "ok")


def test_time_limit_releases_the_vm_when_the_stage_hangs(tmp_path: Path, monkeypatch, colab_calls: list[str]):
    monkeypatch.setattr(kernels_cli, "WALL_LIMIT_BACKSTOP_SECONDS", 0.05)

    def _hung(*args: Any, **kwargs: Any) -> None:
        deadline = time.monotonic() + 10
        while not colab_calls:
            assert time.monotonic() < deadline
            time.sleep(0.01)

    monkeypatch.setattr(kernels_cli, "run_train_job", _hung)
    _, status = _run_bootstrap(tmp_path, {"stage": "train"}, "--max-wall-seconds", "0.1")
    assert colab_calls == ["unassign"]  # Not again once the stage came back.
    assert status["handoff"] == "self_unassigned"


@pytest.mark.parametrize("unassign_fails", [False, True])
def test_the_backstop_never_fires_after_the_job(
    tmp_path: Path, monkeypatch, colab_calls: list[str], unassign_fails: bool
):
    monkeypatch.setattr(kernels_cli, "WALL_LIMIT_BACKSTOP_SECONDS", 0.5)
    if unassign_fails:

        def _refused() -> None:
            colab_calls.append("unassign")
            raise RuntimeError("Colab refused")

        monkeypatch.setattr(sys.modules["google.colab"].runtime, "unassign", _refused)

    def _train(*args: Any, cancel_ev: Any, **kwargs: Any) -> None:
        assert cancel_ev.wait(10)

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    _, status = _run_bootstrap(tmp_path, {"stage": "train"}, "--max-wall-seconds", "0.1")
    assert status["handoff"] == ("unassign_failed" if unassign_fails else "self_unassigned")
    (tmp_path / "job_out" / "HANDOFF_CLAIM").unlink()
    time.sleep(0.6)
    assert colab_calls == ["unassign"]
    assert not (tmp_path / "job_out" / "HANDOFF_CLAIM").exists()  # The timer writes this first.


def test_racing_releases_unassign_once():
    calls: list[str] = []

    def _slow() -> None:
        calls.append("unassign")
        time.sleep(0.05)

    unassign = dbx.UnassignOnce(_slow)
    threads = [threading.Thread(target=unassign) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == ["unassign"]


@pytest.mark.parametrize("reason", ["cancel", "wall limit"])
@pytest.mark.parametrize("during", ["export", "drive sync"])
def test_a_late_stop_is_never_reported_as_success(
    tmp_path: Path, drive: Path, monkeypatch, colab_calls: list[str], reason: str, during: str
):
    def _then_stop(original: Any) -> Any:
        def _run(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            # Too late for the watcher's next poll, so only the last check can see it.
            if reason == "cancel":
                (tmp_path / "job_out" / "CANCEL").touch()
            else:
                time.sleep(0.15)
            return result

        return _run

    stage = _fake_stage("final.ply")
    monkeypatch.setattr(kernels_cli, "run_train_job", _then_stop(stage) if during == "export" else stage)
    if during == "drive sync":
        monkeypatch.setattr(
            kernels_cli, "sync_final_artifacts", _then_stop(kernels_cli.sync_final_artifacts)
        )
    code, status = _run_bootstrap(
        tmp_path,
        {"stage": "train", "driveDropbox": {"directory": str(drive / "job")}},
        *(() if reason == "cancel" else ("--max-wall-seconds", "0.1")),
    )
    last = _read_events(tmp_path / "job_out")[-1]["kind"]
    expected = (130, "cancelled") if reason == "cancel" else (1, "failed")
    assert (code, status["outcome"], last) == (*expected, expected[1])
    # The finished result is still saved, but not as a success.
    names = {p.name for p in (drive / "job").iterdir()}
    assert {"final.ply", "failure.json"} <= names and "DRIVE_DONE" not in names
    assert colab_calls == ([] if reason == "cancel" else ["flush", "unassign"])


FAKE_PYCOLMAP = """
import enum, os, pathlib, signal, time
class CameraMode(enum.Enum):
    AUTO = SINGLE = PER_FOLDER = 1
class Device(enum.Enum):
    auto = cuda = 1
class ImageReaderOptions:
    def __init__(self, **kwargs): pass
class Model:
    points3D = images = cameras = {}
    def num_reg_images(self): return 12
    def num_points3D(self): return 0
    def compute_mean_reprojection_error(self): return 0.5
    def write_binary(self, folder): pathlib.Path(folder, "images.bin").write_text("12")
    def write_text(self, folder): pass
def extract_features(database_path, *args, **kwargs):
    mode = os.environ["FAKE_COLMAP"]
    out = pathlib.Path(database_path).parent
    if mode in ("cancel", "wait", "crash"):
        # A helper that keeps stdout and the event pipe open and ignores a polite stop.
        helper = os.fork()
        if helper == 0:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(600)
        (out / "pids.tmp").write_text(f"{os.getpid()} {helper}")
        (out / "pids.tmp").rename(out / "pids")
    if mode == "crash":
        os._exit(3)
    if mode == "cancel":
        (out / "CANCEL").touch()
    if mode in ("cancel", "wait"):
        time.sleep(600)
    if mode == "error":
        raise RuntimeError("no features password=hunter2")
def match_sequential(*args, **kwargs): pass
def incremental_mapping(*args, **kwargs): return {0: Model()}
"""


RECONSTRUCT = {
    "stage": "reconstruct",
    "reconstructionConfig": {"solver": "colmap", "matcher": "sequential"},
}


@pytest.fixture
def fake_colmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "pycolmap.py").write_text(FAKE_PYCOLMAP)
    (modules / "numpy.py").write_text("")
    monkeypatch.syspath_prepend(str(modules))
    (tmp_path / "job_inputs" / "capture").mkdir(parents=True)
    (tmp_path / "job_inputs" / "capture" / "a.jpg").write_bytes(b"img")
    return modules


def _assert_gone(pids_file: Path) -> None:
    deadline = time.monotonic() + 5
    for pid in map(int, pids_file.read_text().split()):
        with pytest.raises(ProcessLookupError):
            while time.monotonic() < deadline:
                os.kill(pid, 0)
                time.sleep(0.02)


@pytest.mark.parametrize("mode", ["ok", "cancel", "crash", "error"])
def test_reconstruct_runs_in_a_process_that_can_be_stopped(
    tmp_path: Path, monkeypatch, capsys, fake_colmap: Path, mode: str
):
    monkeypatch.setenv("FAKE_COLMAP", mode)
    code, status = _run_bootstrap(tmp_path, RECONSTRUCT)
    out_dir = tmp_path / "job_out"
    events = _read_events(out_dir)
    if mode == "ok":
        assert (code, status["outcome"], events[-1]["kind"]) == (0, "succeeded", "finished")
        [bundle] = [e["remoteArtifact"] for e in events if e["kind"] == "artifact"]
        data = (out_dir / "reconstruction-bundle.tar").read_bytes()
        assert bundle["sha256"] == hashlib.sha256(data).hexdigest()
    elif mode == "cancel":
        assert (code, status["outcome"], events[-1]["kind"]) == (130, "cancelled", "cancelled")
        took = (out_dir / "EXIT_STATUS").stat().st_mtime - (out_dir / "CANCEL").stat().st_mtime
        assert took < 3
        _assert_gone(out_dir / "pids")
    else:
        assert (code, status["outcome"], events[-1]["kind"]) == (1, "failed", "failed")
        expected = "exit code 3" if mode == "crash" else "no features password=[REDACTED]"
        assert expected in events[-1]["detail"]
        stderr = capsys.readouterr().err
        assert "hunter2" not in stderr
        assert mode == "crash" or "in extract_features" in stderr
        if mode == "crash":
            _assert_gone(out_dir / "pids")


def test_colmap_ends_when_the_worker_is_killed(tmp_path: Path, fake_colmap: Path):
    """`splat-worker` kills the worker's process group, which COLMAP is no longer part of."""
    (tmp_path / "job_inputs" / "submission.json").write_text(json.dumps(RECONSTRUCT))
    pids = tmp_path / "job_out" / "pids"
    source = str(Path(kernels_cli.__file__).parents[1])
    worker = subprocess.Popen(
        [sys.executable, "-m", "splat_gpu_kernels.cli", "run"]
        + ["--job-dir", str(tmp_path / "job_inputs"), "--output-dir", str(tmp_path / "job_out")],
        env={**os.environ, "FAKE_COLMAP": "wait", "PYTHONPATH": f"{fake_colmap}{os.pathsep}{source}"},
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 20
        while not pids.exists():
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
    finally:
        os.killpg(worker.pid, signal.SIGKILL)
    worker.communicate(timeout=5)  # Returns only once nothing holds stdout open.
    _assert_gone(pids)


@pytest.mark.parametrize("stopped_in", ["render", "enhance", "distill"])
def test_cancel_reaches_every_refine_phase(tmp_path: Path, monkeypatch, stopped_in: str):
    phases: list[str] = []

    def _phase(name: str, result: Any) -> Any:
        def _run(*args: Any, **kwargs: Any) -> Any:
            phases.append(name)
            if name == stopped_in:
                (tmp_path / "job_out" / "CANCEL").touch()
                cancel_ev = kwargs.get("cancel_ev") or args[5]
                assert cancel_ev.wait(10)
            return result

        return _run

    class _Photo:
        size = (8, 8)
        __enter__ = lambda self: self
        __exit__ = lambda self, *exc: None

    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(open=lambda path: _Photo())
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "pycolmap", types.ModuleType("pycolmap"))
    row = types.SimpleNamespace
    pose = row(
        rotation=row(matrix=lambda: {(r, c): float(r == c) for r in range(3) for c in range(3)}),
        translation=(0.0, 0.0, 0.0),
    )
    images = {i: row(name=f"{i}.jpg", camera_id=1, cam_from_world=pose) for i in range(9)}
    params = {"means": types.SimpleNamespace(shape=(5, 3))}
    for name, fake in {
        "load_ply_to_gsplat_params": lambda *a, **kw: (params, 0),
        "locate_sparse_model": lambda path: path,
        "undistort_colmap_to_pinhole": lambda *a, **kw: (row(images=images, cameras={1: None}), tmp_path),
        "safe_image_path": lambda folder, name: folder / name,
        "camera_intrinsics": lambda *a, **kw: (8.0, 8.0, 4.0, 4.0),
        "clear_cuda_cache": lambda: None,
        "reset_cuda_peak_memory_stats": lambda: None,
        "get_cuda_vram_stats": lambda: {"peakAllocatedBytes": 0, "allocatedBytes": 0},
        "cuda_eval_holdout": lambda *a, **kw: 20.0,
        "cuda_phase_a_render": _phase("render", ([], [])),
        "cuda_phase_b_enhance": _phase("enhance", []),
        "cuda_train_repair_layer": _phase("distill", ({}, None, {"steps": 1})),
        "merge_layer": lambda base, layer, visibility: base,
        "save_gsplat_params_to_ply": lambda *a: pytest.fail("kept going"),
    }.items():
        monkeypatch.setattr(kernels_cli, name, fake)
    monkeypatch.setitem(kernels_cli.run_refine_job.__kwdefaults__, "ensure_cuda_arch_fn", lambda: None)
    (tmp_path / "job_inputs" / "splat").mkdir(parents=True)
    (tmp_path / "job_inputs" / "splat" / "in.ply").write_bytes(b"ply")
    code, status = _run_bootstrap(
        tmp_path,
        {
            "stage": "refine",
            "refineConfig": {"mode": "repair_artifacts", "model": "difix_ref"},
            "files": [{"role": "splat", "relativePath": "in.ply"}],
        },
    )
    assert (code, status["outcome"]) == (130, "cancelled"), _read_events(tmp_path / "job_out")[-1]
    assert phases == ["render", "enhance", "distill"][: len(phases)] and phases[-1] == stopped_in


@pytest.mark.parametrize("where", ["stage", "worker"])
def test_an_interrupted_worker_still_leaves_an_exit_status(tmp_path: Path, monkeypatch, where: str):
    target = (kernels_cli, "run_train_job") if where == "stage" else (colab_bootstrap, "run_job_dir")
    monkeypatch.setattr(*target, lambda *a, **kw: _raise(KeyboardInterrupt()))
    out_dir = tmp_path / "job_out"
    (tmp_path / "submission.json").write_text('{"stage": "train"}')
    with pytest.raises(KeyboardInterrupt):
        colab_bootstrap.main(["--job-dir", str(tmp_path), "--output-dir", str(out_dir), "--no-install"])
    status = json.loads((out_dir / "EXIT_STATUS").read_text())
    assert (status["exitCode"], status["outcome"], status["handoff"]) == (1, "crashed", "disabled")
    assert (out_dir / "DONE").exists() == (where == "stage")
