"""Unit tests for the modular stateless `splat_gpu_kernels` package and compatibility shims."""

from __future__ import annotations

import ast
import io
import json
import struct
import threading
from pathlib import Path
from typing import Any

import pytest

from splat_gpu_kernels import cli as kernels_cli
from splat_gpu_kernels import colab_bootstrap, events, wheels
from splat_gpu_kernels.reconstruct import camera_groups, matching, undistort
from splat_gpu_kernels.refine import (
    distill,
    geometry,
    pipeline,
    ply_io,
    registry,
)
from splat_gpu_kernels.refine.enhancers import (
    DifixRefEnhancer,
    GenFusionEnhancer,
    RefineEnhancer,
    create_enhancer,
)
from splat_gpu_kernels.train import gsplat_trainer, preview_ply

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_ROOT = REPO_ROOT / "src" / "splat_gpu_kernels"


def test_splat_gpu_kernels_has_zero_worker_or_http_dependencies():
    """Every module in `splat_gpu_kernels` must be stateless with zero HTTP/auth/job-store imports."""
    forbidden_roots = {
        "splat_compute_worker",
        "http",
        "socketserver",
    }
    forbidden_names = {
        "colab_bridge",
        "server",
        "store",
        "runners",
        "protocol",
    }
    py_files = sorted(KERNELS_ROOT.rglob("*.py"))
    assert len(py_files) >= 15

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in forbidden_roots, f"{py_file} imports forbidden {alias.name}"
                    assert top not in forbidden_names, f"{py_file} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.level == 0:
                    top = node.module.split(".", 1)[0]
                    assert top not in forbidden_roots, f"{py_file} imports from forbidden {node.module}"
                    assert top not in forbidden_names, f"{py_file} imports from forbidden {node.module}"


def test_event_writer_is_thread_safe_and_redacts_secrets(tmp_path: Path):
    events_path = tmp_path / "out" / "events.jsonl"
    writer = events.EventWriter(events_path=events_path)

    def _worker(idx: int) -> None:
        for j in range(10):
            writer.emit(
                {
                    "kind": "log",
                    "detail": (
                        f"worker={idx} item={j} Bearer secret_tok_{idx} "
                        "colab-runtime-proxy-token=secret_proxy_val "
                        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.signature123"
                    ),
                    "nested": {"api_key": "raw-api-key-val", "safe": f"ok-{idx}-{j}"},
                }
            )

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = [ln for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 40
    for ln in lines:
        obj = json.loads(ln)
        assert "occurredAt" in obj
        assert "secret_tok_" not in obj["detail"]
        assert "secret_proxy_val" not in obj["detail"]
        assert "signature123" not in obj["detail"]
        assert obj["nested"]["api_key"] == "[REDACTED]"


def test_query_nvidia_gpu_handles_missing_and_mocked_smi(monkeypatch):
    monkeypatch.setattr(events.shutil, "which", lambda _cmd: None)
    assert events.query_nvidia_gpu() == {}

    monkeypatch.setattr(events.shutil, "which", lambda _cmd: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        events.subprocess,
        "check_output",
        lambda *a, **kw: "NVIDIA L4, 42, 1024, 24576\n",
    )
    info = events.query_nvidia_gpu()
    assert info["deviceName"] == "NVIDIA L4"
    assert info["utilizationPercent"] == 42.0
    assert info["vramUsedBytes"] == 1024 * 1024 * 1024
    assert info["vramTotalBytes"] == 24576 * 1024 * 1024


def test_external_wheel_manifest_sync_and_overrides(tmp_path: Path, monkeypatch):
    root_manifest = REPO_ROOT / "wheels" / "manifest.json"
    bundled_manifest = KERNELS_ROOT / "wheels_manifest.json"
    assert root_manifest.is_file()
    assert bundled_manifest.is_file()
    assert root_manifest.read_bytes() == bundled_manifest.read_bytes()

    bundled = wheels.load_bundled_wheel_manifest()
    assert len(bundled) >= 1
    assert bundled == wheels.PREBUILT_GSPLAT_WHEELS

    # Explicit manifest URL override via HTTPS.
    custom_manifest = {
        "schemaVersion": 1,
        "wheels": [
            {
                "gsplatVersion": "1.6.0",
                "pythonTag": "cp312",
                "torchMajorMinor": "2.15",
                "cudaVersion": "13.1",
                "machine": "x86_64",
                "filename": "gsplat-1.6.0-cp312-cp312-linux_x86_64.whl",
                "url": "https://example.test/releases/gsplat-1.6.0-cp312-cp312-linux_x86_64.whl",
                "sha256": "a" * 64,
                "arches": "8.9+PTX",
            }
        ],
    }
    manifest_bytes = json.dumps(custom_manifest).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setenv("SPLAT_GSPLAT_WHEEL_MANIFEST_URL", "https://example.test/manifest.json")
    matched = wheels.resolve_prebuilt_gsplat_wheel(
        python_tag="cp312",
        torch_version="2.15.2+cu131",
        cuda_version="13.1",
        machine="x86_64",
        system_name="Linux",
        urlopen=lambda req, timeout=30: _FakeResp(manifest_bytes),
    )
    assert matched is not None
    assert matched["gsplatVersion"] == "1.6.0"
    assert matched["sha256"] == "a" * 64
    monkeypatch.delenv("SPLAT_GSPLAT_WHEEL_MANIFEST_URL")

    # Direct SPLAT_GSPLAT_WHEEL_URL override requires https:// and .whl.
    monkeypatch.setenv("SPLAT_GSPLAT_WHEEL_URL", "http://insecure.test/gsplat.whl")
    assert wheels.resolve_prebuilt_gsplat_wheel() is None
    monkeypatch.setenv("SPLAT_GSPLAT_WHEEL_URL", "https://example.test/custom.whl")
    monkeypatch.setenv("SPLAT_GSPLAT_WHEEL_SHA256", "b" * 64)
    direct = wheels.resolve_prebuilt_gsplat_wheel()
    assert direct is not None
    assert direct["filename"] == "custom.whl"
    assert direct["sha256"] == "b" * 64


def test_modular_subpackages_pure_math_and_ply_roundtrip(tmp_path: Path):
    # Reconstruct helpers
    assert camera_groups.image_group_name("cam-01/img001.jpg") == "cam-01"
    assert camera_groups.resolve_camera_grouping({"cameraGrouping": "per_folder"}) == "per_folder"
    assert undistort.is_pinhole_camera(type("C", (), {"model": "CameraModelId.PINHOLE"})())

    # Train preview PLY + Refine PLY validation round-trip
    ply_path = tmp_path / "sample.ply"
    count = preview_ply.write_sparse_points_as_splat_ply(
        ply_path,
        [(0.0, 0.0, 1.0, 255, 128, 64), (1.0, 2.0, 3.0, 10, 20, 30)],
    )
    assert count == 2
    info = ply_io.validate_splat_ply_file(ply_path)
    assert info.vertex_count == 2
    assert info.sh_degree == 0

    tagged_path = tmp_path / "tagged.ply"
    ply_io.tag_ply_copy(ply_path, tagged_path, ["refined-by-test"])
    assert b"comment refined-by-test" in tagged_path.read_bytes()[:512]

    # Refine enhancers factory & geometry
    assert isinstance(create_enhancer("difix_ref"), DifixRefEnhancer)
    assert isinstance(create_enhancer("genfusion"), GenFusionEnhancer)
    assert issubclass(DifixRefEnhancer, RefineEnhancer)
    assert registry.resolve_difix_ref_revision() == registry.DIFIX_REF_HF_REVISION
    assert distill.scaled_refine_dims(4000, 2000, 1000) == (1000, 500, 0.25)

    q = geometry.quat_slerp_xyzw((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), 0.5)
    assert q == (0.0, 0.0, 0.0, 1.0)
    assert geometry.split_holdout_indices(16, holdout_stride=8) == (
        [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15],
        [0, 8],
    )
    assert pipeline.is_oom_error(RuntimeError("CUDA out of memory"))


def test_stateless_cli_dispatch_and_events_flags(tmp_path: Path, monkeypatch):
    seen: list[tuple[str, Path, Path]] = []

    def _fake_reconstruct(sub: dict[str, Any], *, inputs_dir: Path, output_dir: Path, emit_fn: Any, **kw: Any):
        seen.append(("reconstruct", inputs_dir, output_dir))
        emit_fn({"kind": "finished", "phase": "completed", "detail": "mock reconstruct ok"})
        return {}

    def _fake_train(sub: dict[str, Any], *, inputs_dir: Path, output_dir: Path, emit_fn: Any, **kw: Any):
        seen.append(("train", inputs_dir, output_dir))
        emit_fn({"kind": "finished", "phase": "completed", "detail": "mock train ok"})
        return {}

    def _fake_refine(sub: dict[str, Any], *, inputs_dir: Path, output_dir: Path, emit_fn: Any, **kw: Any):
        seen.append(("refine", inputs_dir, output_dir))
        emit_fn({"kind": "finished", "phase": "completed", "detail": "mock refine ok"})
        return {}

    monkeypatch.setattr(kernels_cli, "run_reconstruct_job", _fake_reconstruct)
    monkeypatch.setattr(kernels_cli, "run_train_job", _fake_train)
    monkeypatch.setattr(kernels_cli, "run_refine_job", _fake_refine)

    # Test both --events-file and --events-out alias, plus inputs/ subdirectory resolution.
    for stage, flag in (("reconstruct", "--events-file"), ("train", "--events-out"), ("refine", "--events-file")):
        job_dir = tmp_path / f"job_{stage}"
        (job_dir / "inputs").mkdir(parents=True)
        (job_dir / "submission.json").write_text(json.dumps({"stage": stage}), encoding="utf-8")
        out_dir = tmp_path / f"out_{stage}"
        ev_file = tmp_path / f"events_{stage}.jsonl"
        done_file = tmp_path / f"DONE_{stage}"

        rc = kernels_cli.main(
            [
                "run",
                "--job-dir",
                str(job_dir),
                "--output-dir",
                str(out_dir),
                flag,
                str(ev_file),
                "--done-file",
                str(done_file),
            ]
        )
        assert rc == 0
        assert done_file.is_file()
        ev = json.loads(ev_file.read_text(encoding="utf-8").strip())
        assert ev["kind"] == "finished"

    assert [s[0] for s in seen] == ["reconstruct", "train", "refine"]
    assert all(s[1].name == "inputs" for s in seen)

    # Unsupported stage redacts secrets in error detail and returns exit code 1.
    bad_job = tmp_path / "job_bad"
    bad_job.mkdir()
    (bad_job / "submission.json").write_text(
        json.dumps({"stage": "bogus Bearer supersecret99"}), encoding="utf-8"
    )
    bad_ev = tmp_path / "bad_events.jsonl"
    rc_bad = kernels_cli.main(
        ["run", "--job-dir", str(bad_job), "--output-dir", str(tmp_path / "bad_out"), "--events-out", str(bad_ev)]
    )
    assert rc_bad == 1
    bad_raw = bad_ev.read_text(encoding="utf-8")
    assert "supersecret99" not in bad_raw
    assert '"kind":"failed"' in bad_raw


def test_compatibility_shims_reexport_splat_gpu_kernels():
    from splat_compute_worker import (
        colmap_utils,
        cuda_refine,
        cuda_train,
        preview,
        refine,
        remote_payload,
    )

    assert preview.write_sh0_preview_ply is preview_ply.write_sh0_preview_ply
    assert colmap_utils.extract_features_grouped is camera_groups.extract_features_grouped
    assert colmap_utils.run_two_stage_exhaustive_matching is matching.run_two_stage_exhaustive_matching
    assert colmap_utils.undistort_colmap_to_pinhole is undistort.undistort_colmap_to_pinhole
    assert refine.validate_splat_ply_file is ply_io.validate_splat_ply_file
    assert refine.build_fill_angles_trajectories is geometry.build_fill_angles_trajectories
    assert refine.execute_sequential_refine_rounds is pipeline.execute_sequential_refine_rounds
    assert refine.DifixRefEnhancer is DifixRefEnhancer
    assert cuda_refine.cuda_phase_a_render is distill.cuda_phase_a_render
    assert cuda_train is gsplat_trainer
    assert remote_payload.PREBUILT_GSPLAT_WHEELS == wheels.PREBUILT_GSPLAT_WHEELS
    assert remote_payload.COLAB_SUPPORTED_REFINE_MODELS == colab_bootstrap.COLAB_SUPPORTED_REFINE_MODELS
