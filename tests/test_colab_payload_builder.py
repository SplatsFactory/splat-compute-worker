"""Tests for the deterministic `.pyz` Colab payload builder (`scripts/build_colab_payload.py`)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILDER_SCRIPT = REPO_ROOT / "scripts" / "build_colab_payload.py"


def _run_builder(out_path: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(BUILDER_SCRIPT), "--out", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Builder failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_build_colab_payload_is_deterministic_and_excludes_worker_server_modules(tmp_path: Path):
    out_a = tmp_path / "build_a" / "splat-colab-payload.pyz"
    out_b = tmp_path / "build_b" / "splat-colab-payload.pyz"

    meta_a = _run_builder(out_a)
    meta_b = _run_builder(out_b)

    bytes_a = out_a.read_bytes()
    bytes_b = out_b.read_bytes()
    assert bytes_a == bytes_b, "Zipapp build must be byte-for-byte deterministic"
    assert bytes_a.startswith(b"#!/usr/bin/env python3\n")
    assert os.access(out_a, os.X_OK)

    sha_expected = hashlib.sha256(bytes_a).hexdigest()
    assert meta_a["sha256"] == sha_expected
    assert meta_b["sha256"] == sha_expected

    sha_file = Path(f"{out_a}.sha256")
    assert sha_file.is_file()
    assert sha_file.read_text(encoding="utf-8").strip() == f"{sha_expected}  splat-colab-payload.pyz"

    with zipfile.ZipFile(out_a, "r") as zf:
        names = zf.namelist()

    assert "__main__.py" in names
    assert "splat_gpu_kernels/__init__.py" in names
    assert "splat_gpu_kernels/events.py" in names
    assert "splat_gpu_kernels/wheels.py" in names
    assert "splat_gpu_kernels/wheels_manifest.json" in names
    assert "splat_gpu_kernels/cli.py" in names
    assert "splat_gpu_kernels/colab_bootstrap.py" in names
    assert "splat_gpu_kernels/reconstruct/camera_groups.py" in names
    assert "splat_gpu_kernels/reconstruct/matching.py" in names
    assert "splat_gpu_kernels/reconstruct/undistort.py" in names
    assert "splat_gpu_kernels/train/preview_ply.py" in names
    assert "splat_gpu_kernels/train/gsplat_trainer.py" in names
    assert "splat_gpu_kernels/refine/registry.py" in names
    assert "splat_gpu_kernels/refine/ply_io.py" in names
    assert "splat_gpu_kernels/refine/geometry.py" in names
    assert "splat_gpu_kernels/refine/distill.py" in names
    assert "splat_gpu_kernels/refine/layer.py" in names
    assert "splat_gpu_kernels/refine/pipeline.py" in names
    assert "splat_gpu_kernels/refine/enhancers/base.py" in names
    assert "splat_gpu_kernels/refine/enhancers/difix.py" in names
    assert "splat_gpu_kernels/refine/enhancers/genfusion.py" in names

    # STRICT exclusion: ZERO worker HTTP/store/bridge modules or bytecode caches.
    forbidden = ("splat_compute_worker", "colab_bridge", "server.py", "store.py", "runners.py", "__pycache__", ".pyc")
    for entry in names:
        for bad in forbidden:
            assert bad not in entry, f"Forbidden entry {entry!r} found in Colab payload zipapp"


def test_colab_payload_pyz_runs_help_imports_isolated_and_executes_cleanly(tmp_path: Path):
    pyz_path = tmp_path / "splat-colab-payload.pyz"
    _run_builder(pyz_path)

    # 1. --help succeeds with isolated Python (-I ignores site-packages/repo src!).
    help_proc = subprocess.run(
        [sys.executable, "-I", str(pyz_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, f"--help failed: {help_proc.stderr}"
    assert "splat-colab-payload" in help_proc.stdout
    assert "--job-dir" in help_proc.stdout

    # 2. Isolated module imports purely from the .pyz archive (no repo checkout on sys.path).
    import_check = (
        "import sys; "
        f"sys.path.insert(0, {str(pyz_path)!r}); "
        "import splat_gpu_kernels; "
        "from splat_gpu_kernels import events, wheels, cli, colab_bootstrap, reconstruct, train, refine; "
        "assert len(wheels.PREBUILT_GSPLAT_WHEELS) >= 1; "
        "assert callable(colab_bootstrap.main); "
        "assert callable(cli.main); "
        "assert callable(reconstruct.undistort_colmap_to_pinhole); "
        "assert callable(train.run_gsplat_training); "
        "assert callable(refine.execute_sequential_refine_rounds); "
        "print('PYZ_ISOLATED_IMPORT_OK')"
    )
    imp_proc = subprocess.run(
        [sys.executable, "-I", "-c", import_check],
        capture_output=True,
        text=True,
        check=False,
    )
    assert imp_proc.returncode == 0, f"Isolated pyz import failed: {imp_proc.stderr}"
    assert "PYZ_ISOLATED_IMPORT_OK" in imp_proc.stdout

    # 3. End-to-end execution of the zipapp writes redacted failure event & DONE marker.
    job_dir = tmp_path / "job_in"
    out_dir = tmp_path / "job_out"
    job_dir.mkdir()
    (job_dir / "submission.json").write_text(
        json.dumps({"stage": "unknown Bearer secret_zipapp_tok"}), encoding="utf-8"
    )
    run_proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(pyz_path),
            "--job-dir",
            str(job_dir),
            "--output-dir",
            str(out_dir),
            "--no-install",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 1
    assert (out_dir / "DONE").is_file()
    ev_lines = (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ev_lines) == 1
    ev = json.loads(ev_lines[0])
    assert ev["kind"] == "failed"
    assert "secret_zipapp_tok" not in ev["detail"]
    assert "secret_zipapp_tok" not in run_proc.stderr
