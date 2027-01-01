"""Unit tests for the modular stateless `splat_gpu_kernels` package."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import math
import sqlite3
import struct
import sys
import tarfile
import threading
import types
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


def test_sparse_points_to_sh0_preview_ply_layout_and_identity_quaternion(tmp_path: Path):
    out = tmp_path / "sparse.ply"
    pts = [(0.0, 0.0, 0.0, 255, 0, 0), (1.0, 2.0, 3.0, 0, 255, 128)]
    written = preview_ply.write_sparse_points_as_splat_ply(out, pts)
    assert written == 2
    raw = out.read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    payload = raw[header_end:]
    assert len(payload) == 2 * 14 * 4
    first_vertex = struct.unpack("<14f", payload[:56])
    assert first_vertex[0:3] == (0.0, 0.0, 0.0)
    assert first_vertex[10:14] == (1.0, 0.0, 0.0, 0.0)


def test_safe_extract_tar_rejects_traversal_and_symlinks(tmp_path: Path):
    bad_tar = tmp_path / "evil.tar"
    with tarfile.open(bad_tar, "w") as tar:
        info = tarfile.TarInfo("../escape.txt")
        data = b"pwn"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe tar path"):
        undistort.safe_extract_tar(bad_tar, tmp_path / "out")

    link_tar = tmp_path / "link.tar"
    with tarfile.open(link_tar, "w") as tar:
        info = tarfile.TarInfo("sym")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(ValueError, match="Unsupported tar entry"):
        undistort.safe_extract_tar(link_tar, tmp_path / "out2")


def test_wheels_ensure_packages_import_mapping_and_purge(tmp_path: Path, monkeypatch):
    emitted: list[dict[str, Any]] = []
    install_calls: list[list[str]] = []
    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace())  # pycolmap-cuda12 satisfied
    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace())  # pillow satisfied
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)  # import of None raises ImportError

    wheels.ensure_packages(
        ["pycolmap-cuda12", "pillow", "pytorch-msssim"],
        emit_fn=emitted.append,
        check_call=lambda cmd: install_calls.append(list(cmd)),
    )

    flat = [arg for call in install_calls for arg in call]
    assert "pytorch-msssim" in flat
    assert "pycolmap-cuda12" not in flat
    assert "pillow" not in flat
    assert any("gsplat CUDA kernels compile on first use" in ev.get("detail", "") for ev in emitted)

    # Verify ensure_packages purges stale sys.modules entries for newly installed packages.
    monkeypatch.setitem(sys.modules, "fake_stale_pkg", None)
    monkeypatch.setitem(sys.modules, "fake_stale_pkg.submod", types.SimpleNamespace(old=True))
    purge_calls: list[list[str]] = []
    wheels.ensure_packages(
        ["fake-stale-pkg"],
        check_call=lambda cmd: purge_calls.append(list(cmd)),
    )
    assert len(purge_calls) == 1
    assert "fake-stale-pkg" in purge_calls[0]
    assert "fake_stale_pkg" not in sys.modules
    assert "fake_stale_pkg.submod" not in sys.modules


def test_prebuilt_gsplat_wheel_resolution_and_sha_verified_fallback(tmp_path: Path, monkeypatch):
    # 1. Exact ABI match for Colab cp313 + torch 2.14.x + CUDA 13.0 on Linux x86_64.
    spec = wheels.resolve_prebuilt_gsplat_wheel(
        python_tag="cp313",
        torch_version="2.14.1+cu130",
        cuda_version="13.0",
        machine="x86_64",
        system_name="Linux",
    )
    assert spec is not None
    assert spec["filename"] == "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl"
    assert spec["url"].startswith("https://github.com/SplatsFactory/splat-compute-worker/releases/download/")
    assert len(spec["sha256"]) == 64

    # 2. Mismatched PyTorch/Python/OS or explicit opt-out returns None (safe JIT fallback).
    assert (
        wheels.resolve_prebuilt_gsplat_wheel(
            python_tag="cp313", torch_version="2.15.0+cu130", cuda_version="13.0", machine="x86_64", system_name="Linux"
        )
        is None
    )
    assert (
        wheels.resolve_prebuilt_gsplat_wheel(
            python_tag="cp312", torch_version="2.14.1+cu130", cuda_version="13.0", machine="x86_64", system_name="Linux"
        )
        is None
    )
    assert (
        wheels.resolve_prebuilt_gsplat_wheel(
            python_tag="cp313", torch_version="2.14.1+cu130", cuda_version="13.0", machine="x86_64", system_name="Darwin"
        )
        is None
    )

    monkeypatch.setenv("SPLAT_DISABLE_PREBUILT_GSPLAT", "1")
    assert (
        wheels.resolve_prebuilt_gsplat_wheel(
            python_tag="cp313", torch_version="2.14.1+cu130", cuda_version="13.0", machine="x86_64", system_name="Linux"
        )
        is None
    )
    monkeypatch.delenv("SPLAT_DISABLE_PREBUILT_GSPLAT")

    # 3. Happy path: verified wheel installs via pip without reinstalling gsplat from PyPI.
    wheel_bytes = b"fake-aot-gsplat-wheel-binary"
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    fake_site = tmp_path / "fake_site"
    pip_calls: list[list[str]] = []

    def _fake_pip(cmd: list[str]) -> None:
        pip_calls.append(list(cmd))
        if any(str(arg).endswith(".whl") for arg in cmd):
            pkg_dir = fake_site / "gsplat" / "cuda"
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (fake_site / "gsplat" / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "_backend.py").write_text("_C = object()\n", encoding="utf-8")
            monkeypatch.syspath_prepend(str(fake_site))

    monkeypatch.setitem(sys.modules, "gsplat", None)
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)
    ok_events: list[dict[str, Any]] = []
    wheel_spec = {
        "filename": "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl",
        "url": "https://example.test/g.whl",
        "sha256": wheel_sha,
    }
    wheels.ensure_packages(
        ["gsplat", "pytorch-msssim"],
        emit_fn=ok_events.append,
        resolve_wheel_fn=lambda: wheel_spec,
        urlopen=lambda req, timeout=120: _FakeResp(wheel_bytes),
        check_call=_fake_pip,
    )
    assert len(pip_calls) == 2
    assert pip_calls[0][-1].endswith("gsplat-1.5.3-cp313-cp313-linux_x86_64.whl")
    assert pip_calls[1][-1] == "pytorch-msssim"
    assert "gsplat" not in pip_calls[1]
    assert any("prebuilt AOT CUDA gsplat wheel ready" in ev.get("detail", "") for ev in ok_events)

    # 4. SHA-256 mismatch warns and falls back cleanly to standard PyPI gsplat.
    fb_calls: list[list[str]] = []
    fb_events: list[dict[str, Any]] = []
    monkeypatch.setitem(sys.modules, "gsplat", None)
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)
    wheels.ensure_packages(
        ["gsplat", "pytorch-msssim"],
        emit_fn=fb_events.append,
        resolve_wheel_fn=lambda: wheel_spec,
        urlopen=lambda req, timeout=120: _FakeResp(b"corrupted-bytes"),
        check_call=lambda cmd: fb_calls.append(list(cmd)),
    )
    assert len(fb_calls) == 1
    assert "gsplat" in fb_calls[0] and "pytorch-msssim" in fb_calls[0]
    fb_text = "\n".join(ev.get("detail", "") for ev in fb_events)
    assert "SHA-256 mismatch" in fb_text and "falling back" in fb_text


def test_compute_knn_initial_scales_ckdtree_fallback_and_edge_cases(monkeypatch):
    pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ]
    # Expected for point 0: 3 nearest neighbors at distances 1, 2, 3 -> dist2_avg = (1 + 4 + 9)/3
    expected_pt0 = math.log(math.sqrt((1.0 + 4.0 + 9.0) / 3.0) * 0.1)

    # 1. Pure fallback path (scipy blocked)
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.spatial", None)
    fallback_scales = gsplat_trainer.compute_knn_initial_scales(pts, init_scale=0.1, k=3)
    assert len(fallback_scales) == 4
    assert all(len(row) == 3 for row in fallback_scales)
    assert math.isclose(fallback_scales[0][0], expected_pt0, rel_tol=1e-6)
    assert fallback_scales[0][0] == fallback_scales[0][1] == fallback_scales[0][2]

    # Verify linear scaling with init_scale in exp-space.
    scaled_2x = gsplat_trainer.compute_knn_initial_scales(pts, init_scale=0.2, k=3)
    assert math.isclose(math.exp(scaled_2x[0][0]), 2.0 * math.exp(fallback_scales[0][0]), rel_tol=1e-5)

    # 2. cKDTree path (mocked scipy.spatial.cKDTree) produces identical results.
    ckdtree_calls: list[tuple[int, int]] = []

    class _FakeKDTree:
        def __init__(self, data: Any):
            self._pts = [(float(p[0]), float(p[1]), float(p[2])) for p in data]

        def query(self, data: Any, k: int) -> tuple[list[list[float]], list[list[int]]]:
            ckdtree_calls.append((len(self._pts), k))
            all_dists: list[list[float]] = []
            all_idx: list[list[int]] = []
            for p in data:
                px, py, pz = float(p[0]), float(p[1]), float(p[2])
                pairs = sorted(
                    (
                        math.sqrt((px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2),
                        j,
                    )
                    for j, (qx, qy, qz) in enumerate(self._pts)
                )[:k]
                all_dists.append([d for d, _ in pairs])
                all_idx.append([j for _, j in pairs])
            return all_dists, all_idx

    fake_scipy = types.ModuleType("scipy")
    fake_spatial = types.ModuleType("scipy.spatial")
    fake_spatial.cKDTree = _FakeKDTree
    fake_scipy.spatial = fake_spatial
    monkeypatch.setitem(sys.modules, "scipy", fake_scipy)
    monkeypatch.setitem(sys.modules, "scipy.spatial", fake_spatial)

    tree_scales = gsplat_trainer.compute_knn_initial_scales(pts, init_scale=0.1, k=3)
    assert ckdtree_calls == [(4, 4)]
    for row_a, row_b in zip(tree_scales, fallback_scales):
        for a, b in zip(row_a, row_b):
            assert math.isclose(a, b, rel_tol=1e-6)

    # 3. Edge cases: n_pts == 1, n_pts == 0, duplicate points clamped to 1e-6.
    single = gsplat_trainer.compute_knn_initial_scales([[1.0, 2.0, 3.0]], init_scale=0.1, k=3)
    assert len(single) == 1 and len(single[0]) == 3
    assert math.isclose(single[0][0], math.log(0.1), rel_tol=1e-6)

    empty = gsplat_trainer.compute_knn_initial_scales([], init_scale=0.1, k=3)
    assert len(empty) == 0

    dups = gsplat_trainer.compute_knn_initial_scales([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], init_scale=0.1, k=3)
    assert len(dups) == 2
    assert math.isclose(dups[0][0], math.log(1e-6), rel_tol=1e-6)


def _install_mcmc_training_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    frame_names: list[str],
) -> dict[str, Any]:
    """Install lightweight numeric mocks to verify MCMC LR decay, reg losses, shuffling, packed & mip."""
    monkeypatch.setattr(gsplat_trainer.os, "cpu_count", lambda: 1)  # One reader, so photos load in training order.
    trace: dict[str, Any] = {
        "strategy_kwargs": [],
        "post_backward_lrs": [],
        "raster_calls": [],
        "step_order": [],
        "losses": [],
        "frame_sequence": [],
        "init_scales": None,
        "scheduler_gamma": None,
    }

    class _NumArray:
        def __init__(self, data: Any):
            self._data = data
            if isinstance(data, list):
                rows = len(data)
                cols = len(data[0]) if rows and isinstance(data[0], list) else 0
                self.shape = (rows, cols) if cols else (rows,)
            else:
                self.shape = ()

        def __mul__(self, other: float) -> _NumArray:
            if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
                return _NumArray([[float(v) * other for v in row] for row in self._data])
            return _NumArray(self._data)

        def __sub__(self, other: float) -> _NumArray:
            return _NumArray(self._data)

        def __truediv__(self, other: float) -> _NumArray:
            return _NumArray(self._data)

    class _ScalarTensor:
        def __init__(self, val: float = 0.0, shape: tuple[int, ...] = (1,), data: Any = None):
            self.val = float(val)
            self.shape = shape
            self.data = data if data is not None else val

        def to(self, *args: Any, **kwargs: Any) -> _ScalarTensor:
            return self

        def float(self) -> _ScalarTensor:
            return self

        def detach(self) -> _ScalarTensor:
            return self

        def cpu(self) -> _ScalarTensor:
            return self

        def numpy(self) -> Any:
            return self.data

        def clone(self) -> _ScalarTensor:
            return _ScalarTensor(self.val, self.shape, self.data)

        def unsqueeze(self, dim: int) -> _ScalarTensor:
            return self

        def repeat(self, *args: int) -> _ScalarTensor:
            return _ScalarTensor(self.val, (args[0], 4), self.data)

        def clamp(self, lo: float = 0.0, hi: float = 1.0) -> _ScalarTensor:
            return self

        def permute(self, *args: int) -> _ScalarTensor:
            return self

        def mean(self, dim: int | None = None) -> _ScalarTensor:
            return _ScalarTensor(self.val, ())

        def median(self) -> _ScalarTensor:
            return _ScalarTensor(1.0, ())

        def max(self) -> _ScalarTensor:
            return _ScalarTensor(2.0, ())

        def norm(self, dim: int = -1) -> _ScalarTensor:
            return _ScalarTensor(1.0, (1,))

        def backward(self) -> None:
            trace["losses"].append(self.val)

        def __float__(self) -> float:
            return self.val

        def __getitem__(self, idx: Any) -> _ScalarTensor:
            return self

        def __setitem__(self, idx: Any, value: Any) -> None:
            return None

        def __add__(self, other: Any) -> _ScalarTensor:
            ov = other.val if isinstance(other, _ScalarTensor) else float(other)
            return _ScalarTensor(self.val + ov, self.shape)

        def __radd__(self, other: Any) -> _ScalarTensor:
            return self.__add__(other)

        def __sub__(self, other: Any) -> _ScalarTensor:
            ov = other.val if isinstance(other, _ScalarTensor) else float(other)
            return _ScalarTensor(self.val - ov, self.shape)

        def __rsub__(self, other: Any) -> _ScalarTensor:
            ov = other.val if isinstance(other, _ScalarTensor) else float(other)
            return _ScalarTensor(ov - self.val, self.shape)

        def __mul__(self, other: Any) -> _ScalarTensor:
            ov = other.val if isinstance(other, _ScalarTensor) else float(other)
            return _ScalarTensor(self.val * ov, self.shape)

        def __rmul__(self, other: Any) -> _ScalarTensor:
            return self.__mul__(other)

        def __truediv__(self, other: Any) -> _ScalarTensor:
            ov = other.val if isinstance(other, _ScalarTensor) else float(other)
            return _ScalarTensor(self.val / ov, self.shape)

        def __pow__(self, other: Any) -> _ScalarTensor:
            return _ScalarTensor(0.01, self.shape)

        def __neg__(self) -> _ScalarTensor:
            return _ScalarTensor(-self.val, self.shape)

        def __matmul__(self, other: Any) -> _ScalarTensor:
            return _ScalarTensor(0.0, (3,))

        @property
        def T(self) -> _ScalarTensor:
            return self

    fake_np = types.ModuleType("numpy")
    fake_np.uint8 = "uint8"
    fake_np.float32 = "float32"
    fake_np.array = lambda data, dtype=None: _NumArray(data if isinstance(data, list) else [])
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    def _from_numpy(arr: Any) -> _ScalarTensor:
        if isinstance(arr, _NumArray) and isinstance(arr._data, list) and arr._data:
            first = arr._data[0]
            if isinstance(first, list) and len(first) == 3:
                mean_val = sum(float(v) for row in arr._data for v in row) / (len(arr._data) * 3)
                return _ScalarTensor(mean_val, arr.shape, arr._data)
        return _ScalarTensor(0.0, getattr(arr, "shape", (1,)), getattr(arr, "_data", arr))

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.uint8 = "uint8"
    fake_torch.cuda = types.SimpleNamespace(
        OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}),
        empty_cache=lambda: None,
    )
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.isfinite = lambda t: math.isfinite(float(t))
    fake_torch.tensor = lambda data, dtype=None, device="cpu": _ScalarTensor(1.0, (1, 4), data)
    fake_torch.from_numpy = _from_numpy
    fake_torch.eye = lambda n, dtype=None, device="cpu": _ScalarTensor(1.0, (n, n))
    fake_torch.full = lambda shape, val, device="cpu": _ScalarTensor(float(val), tuple(shape))
    fake_torch.zeros = lambda shape, device="cpu": _ScalarTensor(0.0, tuple(shape))
    fake_torch.stack = lambda seq: _ScalarTensor(1.0, (len(seq), 3))
    fake_torch.cat = lambda seq, dim=-1: seq[0]
    fake_torch.exp = lambda t: _ScalarTensor(math.exp(t.val), t.shape)
    fake_torch.sigmoid = lambda t: _ScalarTensor(1.0 / (1.0 + math.exp(-t.val)), t.shape)
    fake_torch.abs = lambda t: _ScalarTensor(abs(t.val), t.shape)

    class _Param(_ScalarTensor):
        def __init__(self, t: _ScalarTensor):
            super().__init__(t.val, t.shape, t.data)

    class _ParamDict(dict):
        def __init__(self, mapping: dict[str, Any]):
            super().__init__(mapping)
            trace["init_scales"] = mapping["scales"].data

    class _Adam:
        def __init__(self, params: list[Any], lr: float = 1e-3):
            self.param_groups = [{"lr": lr}]

        def step(self) -> None:
            trace["step_order"].append("opt")

        def zero_grad(self, set_to_none: bool = True) -> None:
            return None

    class _ExponentialLR:
        def __init__(self, optimizer: _Adam, gamma: float):
            self.optimizer = optimizer
            self.gamma = gamma
            trace["scheduler_gamma"] = gamma
            self._last_lr = [g["lr"] for g in optimizer.param_groups]

        def step(self) -> None:
            trace["step_order"].append("sched")
            for g in self.optimizer.param_groups:
                g["lr"] *= self.gamma
            self._last_lr = [g["lr"] for g in self.optimizer.param_groups]

        def get_last_lr(self) -> list[float]:
            return list(self._last_lr)

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Parameter = _Param
    fake_nn.ParameterDict = _ParamDict
    fake_F = types.ModuleType("torch.nn.functional")
    fake_F.normalize = lambda t, dim=-1: t
    fake_F.l1_loss = lambda a, b: _ScalarTensor(0.25, ())
    fake_optim = types.ModuleType("torch.optim")
    fake_optim.Adam = _Adam
    fake_sched = types.ModuleType("torch.optim.lr_scheduler")
    fake_sched.ExponentialLR = _ExponentialLR
    fake_optim.lr_scheduler = fake_sched
    fake_torch.nn = fake_nn
    fake_torch.optim = fake_optim
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "torch.optim", fake_optim)
    monkeypatch.setitem(sys.modules, "torch.optim.lr_scheduler", fake_sched)

    class _FakeImg:
        def __init__(self, path: Path):
            self.path = path
            self.size = (64, 64)
            self.width, self.height = (64, 64)

        def __enter__(self) -> _FakeImg:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def convert(self, mode: str) -> _FakeImg:
            trace["frame_sequence"].append(self.path.name)
            return self

        def resize(self, new_size: tuple[int, int], resample: Any = None) -> _FakeImg:
            return self

        def thumbnail(self, max_size: tuple[int, int]) -> None:
            return None

        def save(self, out_path: Path, quality: int = 85) -> None:
            Path(out_path).write_bytes(b"jpg")

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(
        BILINEAR=2,
        open=lambda p: _FakeImg(Path(p)),
        fromarray=lambda arr: _FakeImg(Path("out.jpg")),
    )
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil.Image)

    class _Pose:
        rotation = types.SimpleNamespace(matrix=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        translation = [0.0, 0.0, 1.0]

    class _Cam:
        model = "PINHOLE"
        params = [50.0, 50.0, 32.0, 32.0]

    class _RecImg:
        def __init__(self, name: str):
            self.name = name
            self.camera_id = 1

        def cam_from_world(self) -> _Pose:
            return _Pose()

    class _Pt:
        def __init__(self, xyz: list[float]):
            self.xyz = xyz
            self.color = [128, 128, 128]

    pts_list = [
        _Pt([0.0, 0.0, 0.0]),
        _Pt([1.0, 0.0, 0.0]),
        _Pt([0.0, 1.0, 0.0]),
        _Pt([0.0, 0.0, 1.0]),
    ]

    class _Rec:
        def __init__(self, _path: str):
            self.cameras = {1: _Cam()}
            self.images = {i + 1: _RecImg(nm) for i, nm in enumerate(frame_names)}
            self.points3D = {i + 1: pt for i, pt in enumerate(pts_list)}

        def num_points3D(self) -> int:
            return len(self.points3D)

    fake_pycolmap = types.ModuleType("pycolmap")
    fake_pycolmap.Reconstruction = _Rec
    monkeypatch.setitem(sys.modules, "pycolmap", fake_pycolmap)

    class _Strategy:
        def __init__(self, **kwargs: Any):
            trace["strategy_kwargs"].append(kwargs)

        def initialize_state(self) -> dict[str, Any]:
            return {}

        def step_pre_backward(self, *args: Any, **kwargs: Any) -> None:
            return None

        def step_post_backward(self, *args: Any, lr: float, **kwargs: Any) -> None:
            trace["post_backward_lrs"].append(lr)

    def _rasterization(**kwargs: Any) -> tuple[_ScalarTensor, _ScalarTensor, dict[str, Any]]:
        trace["raster_calls"].append(
            {
                "packed": kwargs.get("packed"),
                "rasterize_mode": kwargs.get("rasterize_mode"),
            }
        )
        return _ScalarTensor(0.5, (1, kwargs["height"], kwargs["width"], 3)), _ScalarTensor(1.0), {}

    def _export_splats(*args: Any, save_to: str, **kwargs: Any) -> None:
        Path(save_to).write_bytes(b"ply")

    fake_gsplat = types.ModuleType("gsplat")
    fake_gsplat.MCMCStrategy = _Strategy
    fake_gsplat.rasterization = _rasterization
    fake_gsplat.export_splats = _export_splats
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)

    fake_msssim = types.ModuleType("pytorch_msssim")
    fake_msssim.ssim = lambda a, b, data_range=1.0: _ScalarTensor(0.9, ())
    monkeypatch.setitem(sys.modules, "pytorch_msssim", fake_msssim)

    return trace


def test_run_gsplat_training_mcmc_lr_decay_reg_shuffle_packed_and_mip(tmp_path: Path, monkeypatch):
    names = [f"view_{i:02d}.jpg" for i in range(8)]
    cap = tmp_path / "capture"
    sp = tmp_path / "sparse"
    cap.mkdir()
    sp.mkdir()
    (sp / "cameras.bin").write_bytes(b"cam")
    for nm in names:
        (cap / nm).write_bytes(b"img")

    # Block scipy so pure fallback runs deterministically.
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.spatial", None)
    trace = _install_mcmc_training_mocks(monkeypatch, frame_names=names)

    iters = 16  # 2 full epochs of 8 frames
    outcome = gsplat_trainer.run_gsplat_training(
        sparse_dir=sp,
        images_dir=cap,
        undistort_dir=tmp_path / "undist",
        output_dir=tmp_path / "out_mip",
        final_ply_name="final.ply",
        iterations=iters,
        max_splats=5000,
        preview_interval=100,
        preview_max_splats=1000,
        render_interval=100,
        render_mode="mip",
        device="cpu",
    )
    assert outcome["cancelled"] is False

    # 1. ExponentialLR decays means LR to 1% of initial over `iters` steps.
    assert math.isclose(trace["scheduler_gamma"], 0.01 ** (1.0 / iters), rel_tol=1e-9)
    assert len(trace["post_backward_lrs"]) == iters
    # The same start for every scene, however far out its farthest camera is, then down to 1% of it.
    initial_lr = trace["post_backward_lrs"][0] / trace["scheduler_gamma"]
    assert math.isclose(initial_lr, gsplat_trainer.MEANS_LR, rel_tol=1e-6)
    assert math.isclose(trace["post_backward_lrs"][-1], initial_lr * 0.01, rel_tol=1e-6)
    assert trace["post_backward_lrs"][-1] < trace["post_backward_lrs"][0]

    # 2. Loss includes opacity_reg (0.01 * sigmoid(0)=0.5) + scale_reg (0.01 * exp(init_scale)).
    expected_l1_ssim = 0.8 * 0.25 + 0.2 * (1.0 - 0.9)  # 0.22
    expected_opa_reg = 0.01 * 0.5  # 0.005
    init_scale_mean = sum(v for row in trace["init_scales"] for v in row) / (len(trace["init_scales"]) * 3)
    expected_scale_reg = 0.01 * math.exp(init_scale_mean)
    expected_total_loss = expected_l1_ssim + expected_opa_reg + expected_scale_reg
    assert len(trace["losses"]) == iters
    assert math.isclose(trace["losses"][0], expected_total_loss, rel_tol=1e-6)
    assert trace["losses"][0] > expected_l1_ssim

    # 3. Frame sampling is shuffled per epoch (not strictly sequential), visiting every frame once per epoch.
    epoch0 = trace["frame_sequence"][:8]
    epoch1 = trace["frame_sequence"][8:16]
    assert sorted(epoch0) == names
    assert sorted(epoch1) == names
    assert epoch0 != names
    assert epoch0 != epoch1

    # 4. packed=True and rasterize_mode="antialiased" for render_mode="mip", and means_scheduler steps after every optimizer.
    assert all(rc["packed"] is True for rc in trace["raster_calls"])
    assert all(rc["rasterize_mode"] == "antialiased" for rc in trace["raster_calls"])
    # The scheduler must not advance unless all 6 optimizers stepped.
    assert trace["step_order"][:7] == ["opt"] * 6 + ["sched"]

    # 5. Default render_mode uses rasterize_mode="classic" with packed=True.
    trace_default = _install_mcmc_training_mocks(monkeypatch, frame_names=names)
    gsplat_trainer.run_gsplat_training(
        sparse_dir=sp,
        images_dir=cap,
        undistort_dir=tmp_path / "undist",
        output_dir=tmp_path / "out_default",
        final_ply_name="final.ply",
        iterations=2,
        max_splats=5000,
        preview_interval=100,
        preview_max_splats=1000,
        render_interval=100,
        device="cpu",
    )
    assert len(trace_default["raster_calls"]) == 2
    assert all(rc["packed"] is True and rc["rasterize_mode"] == "classic" for rc in trace_default["raster_calls"])

    # 6. refine_stop_iter leaves a refinement tail for long runs (>600 steps).
    cancel_ev = threading.Event()
    cancel_ev.set()
    for test_iters, expected_stop in ((10_000, 8_300), (20_000, 16_600), (30_000, 24_900), (40_000, 25_000)):
        trace_tail = _install_mcmc_training_mocks(monkeypatch, frame_names=names)
        gsplat_trainer.run_gsplat_training(
            sparse_dir=sp,
            images_dir=cap,
            undistort_dir=tmp_path / "undist",
            output_dir=tmp_path / f"out_{test_iters}",
            final_ply_name="final.ply",
            iterations=test_iters,
            max_splats=5000,
            preview_interval=100,
            preview_max_splats=1000,
            render_interval=100,
            device="cpu",
            cancel_ev=cancel_ev,
        )
        assert trace_tail["strategy_kwargs"][-1]["refine_stop_iter"] == expected_stop
        assert trace_tail["strategy_kwargs"][-1]["refine_stop_iter"] < test_iters

    # Check cli.run_train_job forwards renderMode="mip" to run_gsplat_training.
    forwarded: list[str] = []

    def _capture_train(**kwargs: Any) -> dict[str, Any]:
        forwarded.append(kwargs["render_mode"])
        out_ply = kwargs["output_dir"] / kwargs["final_ply_name"]
        out_ply.write_bytes(b"ply")
        return {"cancelled": False, "iterations": 1, "splatCount": 1, "finalPly": out_ply, "frameCount": 1}

    monkeypatch.setattr(kernels_cli, "run_gsplat_training", _capture_train)
    inputs_dir = tmp_path / "job_in"
    (inputs_dir / "reconstruction" / "sparse" / "0").mkdir(parents=True)
    (inputs_dir / "reconstruction" / "sparse" / "0" / "cameras.bin").write_bytes(b"cam")
    kernels_cli.run_train_job(
        {"stage": "train", "trainingConfig": {"iterations": 1, "renderMode": "MIP"}},
        inputs_dir=inputs_dir,
        output_dir=tmp_path / "job_out",
        emit_fn=lambda ev: None,
        ensure_cuda_arch_fn=lambda: None,
    )
    assert forwarded == ["mip"]


def test_reconstruct_matching_heartbeat_emits_progress_and_stops_cleanly(tmp_path: Path):
    db_path = tmp_path / "database.db"
    assert kernels_cli._read_colmap_match_count(db_path) is None

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        conn.executemany(
            "INSERT INTO matches (pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            [(i, 10, 2, b"") for i in range(42)],
        )
        conn.commit()
    finally:
        conn.close()

    assert kernels_cli._read_colmap_match_count(db_path) == 42

    emitted: list[dict[str, Any]] = []
    got_event = threading.Event()

    def _emit(ev: dict[str, Any]) -> None:
        emitted.append(ev)
        got_event.set()

    stop_ev, thread = kernels_cli.start_matching_heartbeat(
        db_path=db_path,
        solver="glomap",
        matcher="exhaustive",
        total_images=377,
        emit_fn=_emit,
        query_gpu_fn=lambda: {"deviceName": "Tesla T4", "utilizationPercent": 98.0},
        interval_seconds=0.02,
    )
    try:
        assert thread.daemon is True
        assert got_event.wait(timeout=2.0), "Heartbeat did not emit progress event in time"
    finally:
        stop_ev.set()
        thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert len(emitted) >= 1
    ev = emitted[0]
    assert ev["kind"] == "progress"
    assert ev["phase"] == "reconstructing"
    assert ev["subphase"] == "match:exhaustive"
    assert "42 matched pairs" in ev["detail"]
    assert ev["reconstruction"] == {
        "solver": "glomap",
        "stageName": "matching",
        "registeredImages": 0,
        "totalImages": 377,
    }
    assert ev["gpu"] == {"deviceName": "Tesla T4", "utilizationPercent": 98.0}
