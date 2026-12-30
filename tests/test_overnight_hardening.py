"""Unattended-run tests: loss/OOM recovery, held-out PSNR, preview pruning, and the Drive drop-box."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from splat_gpu_kernels import cli as kernels_cli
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


def test_oom_aborts_only_after_more_than_five_in_a_row(harness: _Harness):
    harness.fail_raster_on(set(range(1, 6)) | set(range(7, 12)))
    assert harness.run(20)["cancelled"] is False

    harness.fail_raster_on(set(range(1, 7)))
    with pytest.raises(RuntimeError, match="6 consecutive steps"):
        harness.run(20)


def test_oom_during_densification_aborts_only_if_splat_tensors_were_left_mismatched(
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
    with pytest.raises(RuntimeError, match="while adding splats at step 3"):
        harness.run(6)


def test_splat_tensor_consistency_check():
    def _tensor(rows: int) -> Any:
        return types.SimpleNamespace(shape=(rows, 3))

    class _Param:
        def __init__(self, rows: int):
            self.shape = (rows, 3)

    def _setup(rows: int, state_rows: int) -> tuple[dict[str, Any], dict[str, Any]]:
        params = {"means": _Param(5), "scales": _Param(rows)}
        optimizers = {
            name: types.SimpleNamespace(
                param_groups=[{"params": [param]}],
                state={param: {"step": 1, "exp_avg": _tensor(state_rows)}},
            )
            for name, param in params.items()
        }
        return params, optimizers

    assert gsplat_trainer._splat_tensors_are_consistent(*_setup(5, 5))
    assert not gsplat_trainer._splat_tensors_are_consistent(*_setup(4, 5))
    assert not gsplat_trainer._splat_tensors_are_consistent(*_setup(5, 4))
    params, optimizers = _setup(5, 5)
    optimizers["scales"].param_groups[0]["params"] = [_Param(5)]
    assert not gsplat_trainer._splat_tensors_are_consistent(params, optimizers)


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


@pytest.mark.parametrize(
    "bad",
    [None, "", "  ", 7, "relative/dir", "/", "/a/../b", "/a/..", "/a/./b", "/a//b", "//a", "/a\0b"],
)
def test_dropbox_directory_rejects_unsafe_paths(bad: Any):
    with pytest.raises(ValueError):
        dbx.validate_dropbox_directory(bad)


def test_parse_dropbox_defaults_and_validation():
    assert dbx.parse_dropbox(None) is None
    parsed = dbx.parse_dropbox({"directory": "/content/drive/MyDrive/Splats Factory/Jobs/j1/"})
    assert parsed == dbx.DriveDropbox(Path("/content/drive/MyDrive/Splats Factory/Jobs/j1"))
    for bad in ([], {"directory": "/a", "checkpointIntervalSteps": -1}, {"directory": "/a", "selfUnassignGraceSeconds": True}):
        with pytest.raises(ValueError):
            dbx.parse_dropbox(bad)


def test_atomic_copy_never_leaves_a_partial_file(tmp_path: Path, monkeypatch):
    source, target = tmp_path / "a.ply", tmp_path / "out" / "a.ply"
    target.parent.mkdir()
    target.write_bytes(b"old")
    payload = os.urandom(dbx.COPY_CHUNK_BYTES * 2 + 17)
    source.write_bytes(payload)

    def _broken_fsync(fd: int) -> None:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(dbx.os, "fsync", _broken_fsync)
        with pytest.raises(OSError):
            dbx.atomic_copy(source, target)
    assert target.read_bytes() == b"old"
    assert [p.name for p in target.parent.iterdir()] == ["a.ply"]

    assert dbx.atomic_copy(source, target) == (hashlib.sha256(payload).hexdigest(), len(payload))
    assert target.read_bytes() == payload


def test_sync_checkpoint_replaces_latest_and_removes_local_copy(tmp_path: Path):
    box = dbx.DriveDropbox(tmp_path / "drive" / "job")
    events: list[dict[str, Any]] = []
    for step, body in ((100, b"first"), (200, b"second")):
        local = tmp_path / f"checkpoint_step_{step}.ply"
        local.write_bytes(body)
        metrics = {"totalSteps": 1000, "splatCount": 42, "psnr": 25.0, "evalPsnr": math.nan}
        assert dbx.sync_checkpoint(box, local, step, metrics, emit_fn=events.append)
        assert not local.exists()
    assert sorted(p.name for p in box.directory.iterdir()) == [
        "checkpoint_latest.json",
        "checkpoint_latest.ply",
    ]
    assert (box.directory / "checkpoint_latest.ply").read_bytes() == b"second"
    info = json.loads((box.directory / "checkpoint_latest.json").read_text())
    updated_at = info.pop("updatedAt")
    assert updated_at.endswith("Z")
    assert info == {
        "step": 200,
        "totalSteps": 1000,
        "splatCount": 42,
        "sha256": hashlib.sha256(b"second").hexdigest(),
        "byteCount": 6,
        "psnr": 25.0,
        "evalPsnr": None,
    }


def test_unmounted_drive_warns_instead_of_writing_to_the_vm_disk(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(dbx, "COLAB_DRIVE_ROOT", tmp_path / "drive")
    box = dbx.DriveDropbox(tmp_path / "drive" / "MyDrive" / "job")
    local = tmp_path / "checkpoint.ply"
    local.write_bytes(b"x")
    events: list[dict[str, Any]] = []
    assert not dbx.sync_checkpoint(box, local, 5, {}, emit_fn=events.append)
    assert not local.exists()
    final = tmp_path / "final.ply"
    final.write_bytes(b"x")
    assert not dbx.sync_final_artifacts(
        box, [("splat-ply", final)], job_id="j", stage="train", metrics={}, emit_fn=events.append
    )
    assert final.exists()
    assert not (tmp_path / "drive").exists()
    assert [e["kind"] for e in events] == ["warning", "warning"]
    assert all("not mounted" in e["detail"] for e in events)


def test_failed_final_sync_clears_an_old_drive_done(tmp_path: Path):
    box = dbx.DriveDropbox(tmp_path / "job")
    box.directory.mkdir()
    (box.directory / "DRIVE_DONE").write_text("old")
    missing = [("splat-ply", tmp_path / "gone.ply")]
    assert not dbx.sync_final_artifacts(
        box, missing, job_id="j", stage="train", metrics={}, emit_fn=lambda e: None
    )
    assert not (box.directory / "DRIVE_DONE").exists()


@pytest.fixture
def mounted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dbx, "is_on_mounted_volume", lambda path: True)


def test_client_ack_keeps_the_vm(tmp_path: Path, mounted):
    (tmp_path / "CLIENT_ACK").write_text("1")
    box = dbx.DriveDropbox(tmp_path / "job", self_unassign_grace_seconds=60)
    result = dbx.wait_for_client_ack_or_unassign(
        box, tmp_path, emit_fn=lambda e: None, unassign=lambda: pytest.fail("must not unassign")
    )
    assert result == "client_acked"


def test_client_ack_during_the_grace_window(tmp_path: Path, monkeypatch, mounted):
    box = dbx.DriveDropbox(tmp_path / "job", self_unassign_grace_seconds=60)
    polls: list[float] = []

    def _sleep(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) == 3:
            (tmp_path / "CLIENT_ACK").write_text("1")

    monkeypatch.setattr(dbx.time, "sleep", _sleep)
    result = dbx.wait_for_client_ack_or_unassign(
        box, tmp_path, emit_fn=lambda e: None, unassign=lambda: pytest.fail("must not unassign")
    )
    assert result == "client_acked"
    assert polls == [2.0, 2.0, 2.0]


def test_grace_expiry_unassigns_once(tmp_path: Path, mounted):
    calls: list[int] = []
    box = dbx.DriveDropbox(tmp_path / "job", self_unassign_grace_seconds=1)
    result = dbx.wait_for_client_ack_or_unassign(
        box,
        tmp_path,
        emit_fn=lambda e: None,
        poll_seconds=0.05,
        unassign=lambda: bool(calls.append(1)) or True,
    )
    assert (result, calls) == ("self_unassigned", [1])


def test_zero_grace_or_vm_local_folder_never_unassigns(tmp_path: Path, monkeypatch):
    def _never() -> bool:
        pytest.fail("must not unassign")

    events: list[dict[str, Any]] = []
    off = dbx.DriveDropbox(tmp_path / "job")
    assert dbx.wait_for_client_ack_or_unassign(off, tmp_path, emit_fn=events.append, unassign=_never) == "disabled"
    assert events == []
    monkeypatch.setattr(dbx, "is_on_mounted_volume", lambda path: False)
    on = dbx.DriveDropbox(tmp_path / "job", self_unassign_grace_seconds=1)
    assert dbx.wait_for_client_ack_or_unassign(on, tmp_path, emit_fn=events.append, unassign=_never) == "unassign_failed"
    assert "own disk" in events[0]["detail"]


def test_flush_then_unassign_order_and_guards():
    calls: list[str] = []
    events: list[dict[str, Any]] = []

    def _raise() -> None:
        raise RuntimeError("boom")

    def _run(**hooks: Any) -> bool:
        calls.clear()
        defaults = {
            "flush_fn": lambda: calls.append("flush"),
            "unassign_fn": lambda: calls.append("unassign"),
        }
        return dbx.flush_drive_and_unassign(emit_fn=events.append, **{**defaults, **hooks})

    assert _run() and calls == ["flush", "unassign"]
    # Uploads that never finished mean the VM may hold the only copy, so it stays up.
    assert not _run(flush_fn=_raise) and calls == []
    assert not _run(unassign_fn=_raise) and calls == ["flush"]
    # A client that turns up during a long flush keeps the VM.
    assert not _run(is_claimed=lambda: True) and calls == ["flush"]
    assert [e["kind"] for e in events] == ["warning", "warning"]


def test_default_hooks_call_the_colab_api(monkeypatch):
    calls: list[str] = []
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(flush_and_unmount=lambda timeout_ms: calls.append("flush"))
    colab.runtime = types.SimpleNamespace(unassign=lambda: calls.append("unassign"))
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    assert dbx.flush_drive_and_unassign(emit_fn=lambda e: None)
    assert calls == ["flush", "unassign"]


# --- run_job_dir wiring ----------------------------------------------------------------------


def _run_cli(tmp_path: Path, submission: dict[str, Any]) -> tuple[int, list[dict[str, Any]], Path]:
    job_dir, out_dir = tmp_path / "job_inputs", tmp_path / "job_out"
    job_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    (job_dir / "submission.json").write_text(json.dumps(submission))
    code = kernels_cli.run_job_dir(
        job_dir=job_dir, output_dir=out_dir, done_file=out_dir / "DONE"
    )
    events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text().splitlines()]
    schema = _load_json(SCHEMA_PATH)
    for event in events:
        assert not _validate_def(schema, "KernelNDJSONEvent", event), event
    return code, events, out_dir


@pytest.mark.parametrize(
    ("stage", "kind", "filename"),
    [
        ("reconstruct", "reconstruction-bundle", "reconstruction-bundle.tar"),
        ("train", "splat-ply", "final.ply"),
        ("refine", "splat-ply", "refined.ply"),
    ],
)
def test_every_stage_delivers_to_drive_then_waits(
    tmp_path: Path, monkeypatch, stage: str, kind: str, filename: str
):
    drive = tmp_path / "drive" / "job-1"

    def _stage(sub: dict[str, Any], *, output_dir: Path, emit_fn: Any, **kwargs: Any) -> dict[str, Any]:
        for phase, name, artifact_kind in (
            ("training", "preview_step_000100.ply", "preview-splat"),
            ("exporting", filename, kind),
        ):
            (output_dir / name).write_bytes(name.encode())
            report = {"kind": artifact_kind, "label": name, "remotePath": str(output_dir / name)}
            emit_fn({"kind": "artifact", "phase": phase, "remoteArtifact": report})
        return {"splatCount": 7, "psnr": 28.5, "cancelled": False, "finalPly": output_dir / filename}

    waited: list[bool] = []

    def _wait(box: dbx.DriveDropbox, output_dir: Path, *, emit_fn: Any) -> str:
        waited.append((output_dir / "DONE").is_file() and (drive / "DRIVE_DONE").is_file())
        assert not (output_dir / "CLIENT_ACK").exists()
        return "client_acked"

    monkeypatch.setattr(kernels_cli, f"run_{stage}_job", _stage)
    monkeypatch.setattr(kernels_cli, "wait_for_client_ack_or_unassign", _wait)
    (tmp_path / "job_out").mkdir()
    (tmp_path / "job_out" / "CLIENT_ACK").write_text("left by an earlier job")
    code, events, _ = _run_cli(
        tmp_path,
        {
            "stage": stage,
            "jobId": "job-1",
            "attemptId": "a1",
            "driveDropbox": {
                "directory": str(drive),
                "selfUnassignGraceSeconds": 5,
                "sceneName": "Courtyard",
            },
        },
    )
    assert code == 0
    assert waited == [True]
    assert sorted(p.name for p in drive.iterdir()) == sorted(["DRIVE_DONE", filename, "manifest.json"])
    manifest = json.loads((drive / "manifest.json").read_text())
    done = json.loads((drive / "DRIVE_DONE").read_text())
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
    assert events[-1]["driveDropboxSynced"] is True
    assert events[-1]["driveDropboxPath"] == str(drive)


@pytest.mark.parametrize("failure", ["job", "drive", "config"])
def test_vm_is_kept_when_results_are_not_on_drive(tmp_path: Path, monkeypatch, failure: str):
    def _train(sub: dict[str, Any], *, output_dir: Path, emit_fn: Any, **kwargs: Any) -> dict[str, Any]:
        if failure == "job":
            raise RuntimeError("diverged")
        final = output_dir / "final.ply"
        final.write_bytes(b"ply")
        report = {"kind": "splat-ply", "label": final.name, "remotePath": str(final)}
        emit_fn({"kind": "artifact", "phase": "exporting", "remoteArtifact": report})
        return {}

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    monkeypatch.setattr(
        kernels_cli, "wait_for_client_ack_or_unassign", lambda *a, **k: pytest.fail("must not wait")
    )
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, so nothing can be created under it")
    directory = {"job": tmp_path / "ok", "drive": blocker / "job", "config": "../escape"}[failure]
    code, events, out_dir = _run_cli(
        tmp_path,
        {"stage": "train", "driveDropbox": {"directory": str(directory), "selfUnassignGraceSeconds": 5}},
    )
    assert code == (1 if failure == "job" else 0)
    assert (out_dir / "DONE").is_file()
    assert ("warning" in {e["kind"] for e in events}) == (failure != "job")


def test_dropbox_can_come_from_the_kernel_job_input(tmp_path: Path, monkeypatch):
    seen: list[Any] = []

    def _train(sub: dict[str, Any], *, dropbox: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(dropbox)
        return {}

    monkeypatch.setattr(kernels_cli, "run_train_job", _train)
    (tmp_path / "job_inputs").mkdir()
    (tmp_path / "job_inputs" / "kernel-job-input.json").write_text(
        json.dumps({"driveDropbox": {"directory": str(tmp_path / "d"), "checkpointIntervalSteps": 9}})
    )
    _run_cli(tmp_path, {"stage": "train", "attemptId": "a2"})
    assert seen == [dbx.DriveDropbox(tmp_path / "d", checkpoint_interval_steps=9, attempt_id="a2")]


def test_train_job_end_to_end_with_holdout_and_checkpoints(harness: _Harness, tmp_path: Path, monkeypatch):
    drive = tmp_path / "drive"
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
