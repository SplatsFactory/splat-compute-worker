"""Unit tests for `splat_gpu_kernels.refine`, Colab bootstrap dispatch, PLY validation, and pure-math helpers."""

from __future__ import annotations

import contextlib
import json
import math
import struct
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import pytest

from splat_gpu_kernels import cli as kernels_cli
from splat_gpu_kernels import colab_bootstrap
from splat_gpu_kernels.events import redact_secrets, redact_secrets_in_obj
from splat_gpu_kernels.reconstruct import (
    camera_intrinsics,
    undistort_colmap_to_pinhole,
)
from splat_gpu_kernels.refine import (
    DIFIX_REF_HF_REVISION,
    DifixRefEnhancer,
    build_brush_cameras,
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    camera_center_from_w2c,
    cameras_seeing_region,
    compute_alpha_void_fraction,
    cuda_phase_a_render,
    execute_sequential_refine_rounds,
    get_difix_pipeline_class,
    is_cuda_enhancer_installed,
    mask_points_in_surface_obb,
    point_in_surface_obb,
    quat_slerp_xyzw,
    quat_xyzw_to_matrix,
    rasterize_camera_chunked_splats,
    reconcile_matched_holdout_eval,
    resolve_difix_ref_revision,
    run_with_oom_resolution_backoff,
    select_distill_view_step,
    should_use_real_view,
    split_holdout_indices,
    validate_rigid_w2c_matrix,
    validate_splat_ply_file,
    w2c_from_rotation_and_center,
)


def _identity_w2c(tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


# ---------------------------------------------------------------------------
# 1. Colab Bootstrap Explicit Refine Dispatch & Error Redaction
# ---------------------------------------------------------------------------


def test_colab_bootstrap_explicit_refine_dispatch_and_unknown_stage(tmp_path: Path, monkeypatch):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    called: list[str] = []
    monkeypatch.setattr(kernels_cli, "run_reconstruct_job", lambda *a, **kw: called.append("reconstruct"))
    monkeypatch.setattr(kernels_cli, "run_train_job", lambda *a, **kw: called.append("train"))
    monkeypatch.setattr(kernels_cli, "run_refine_job", lambda *a, **kw: called.append("refine"))

    (in_dir / "submission.json").write_text(json.dumps({"stage": "refine"}), encoding="utf-8")
    colab_bootstrap.main(["--job-dir", str(in_dir), "--output-dir", str(out_dir), "--no-install"])
    assert called == ["refine"]
    assert (out_dir / "DONE").exists()

    # Unknown stage must fail explicitly rather than falling through to train, exiting cleanly without raw raise.
    (in_dir / "submission.json").write_text(json.dumps({"stage": "bogus"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        colab_bootstrap.main(["--job-dir", str(in_dir), "--output-dir", str(out_dir), "--no-install"])
    assert exit_info.value.code == 1
    assert called == ["refine"]
    ev_lines = [
        json.loads(ln)
        for ln in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert any(ev.get("kind") == "failed" and "Unsupported job stage" in ev.get("detail", "") for ev in ev_lines)


def test_colab_bootstrap_rejects_unimplemented_refine_model(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "submission.json").write_text(
        json.dumps(
            {
                "stage": "refine",
                "refineConfig": {"mode": "repair_artifacts", "model": "genfusion"},
                "files": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exit_info:
        colab_bootstrap.main(["--job-dir", str(in_dir), "--output-dir", str(out_dir), "--no-install"])
    assert exit_info.value.code == 1
    ev_lines = [
        json.loads(ln)
        for ln in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert any(ev.get("kind") == "failed" and "not implemented" in ev.get("detail", "") for ev in ev_lines)


# ---------------------------------------------------------------------------
# 2. Pure-Math Unit Tests: SLERP Trajectories, Finite OBB Masking, Alpha Void, Sequential Phases
# ---------------------------------------------------------------------------


def test_brushed_region_is_seen_from_the_brush_and_around_it():
    lens = {"width": 1280, "height": 720, "fx": 900.0, "fy": 900.0, "cx": 640.0, "cy": 360.0}
    turned_away = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
    photos = [
        {**lens, "worldToCamera": w2c_from_rotation_and_center(turned_away, (0.0, 0.0, 0.5))},
        {**lens, "worldToCamera": _identity_w2c(-0.5, 0.0, 0.0)},
    ]
    region = [{"center": [0.1, 0.0, 3.0], "radius": 0.2}, {"center": [-0.1, 0.0, 3.0], "radius": 0.2}]
    brushed = [{**lens, "id": f"brush-{i}", "worldToCamera": _identity_w2c(0.0, 0.0, 0.0)} for i in (1, 2)]

    assert cameras_seeing_region(region, photos) == [photos[1]]
    views = build_brush_cameras(brushed, region, [photos[1]], max_candidates=12)
    assert len(views) == 12 and len({v["id"] for v in views}) == 12
    assert [v["id"] for v in views if v["isBrushed"]] == ["brush-1", "brush-2"]
    for view in views:
        validate_rigid_w2c_matrix(view["worldToCamera"])
        if "_side_" in view["id"] or "_up_" in view["id"]:
            # Turning around the middle of the region keeps it in the same place, at the same distance.
            middle = [sum(row[i] * v for i, v in enumerate((0.0, 0.0, 3.0, 1.0))) for row in view["worldToCamera"][:3]]
            assert middle == pytest.approx([0.0, 0.0, 3.0], abs=1e-9)


def test_slerp_trajectory_generation_fill_angles():
    src_cam_0 = {
        "name": "cam0.jpg",
        "worldToCamera": _identity_w2c(0.0, 0.0, 0.0),
        "width": 1280,
        "height": 720,
        "fx": 900.0,
        "fy": 900.0,
        "cx": 640.0,
        "cy": 360.0,
    }
    r_y90 = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ]
    src_cam_1 = {
        "name": "cam1.jpg",
        "worldToCamera": w2c_from_rotation_and_center(r_y90, (10.0, 0.0, 0.0)),
        "width": 1280,
        "height": 720,
        "fx": 900.0,
        "fy": 900.0,
        "cx": 640.0,
        "cy": 360.0,
    }

    r_x90 = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
    tgt_0 = {
        "id": "elevated-1",
        "worldToCamera": w2c_from_rotation_and_center(r_x90, (0.0, 3.0, 0.0)),
        "width": 1024,
        "height": 768,
        "fx": 800.0,
        "fy": 800.0,
        "cx": 512.0,
        "cy": 384.0,
    }

    rounds = build_fill_angles_trajectories([src_cam_0, src_cam_1], [tgt_0], rounds=(1.0 / 3.0, 2.0 / 3.0, 1.0))
    assert len(rounds) == 3

    expected_y = [1.0, 2.0, 3.0]
    expected_angles_deg = [30.0, 60.0, 90.0]
    for round_cams, exp_y, exp_deg in zip(rounds, expected_y, expected_angles_deg):
        assert len(round_cams) == 1
        c = round_cams[0]
        assert c["nearestRefIndex"] == 0
        w2c = validate_rigid_w2c_matrix(c["worldToCamera"])
        center = camera_center_from_w2c(w2c)
        assert center == pytest.approx((0.0, exp_y, 0.0), abs=1e-5)

        r = [w2c[i][:3] for i in range(3)]
        trace = r[0][0] + r[1][1] + r[2][2]
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) * 0.5))))
        assert angle_deg == pytest.approx(exp_deg, abs=1e-3)

    # Shortest-arc SLERP handles antipodal-sign quaternions (-q represents same rotation).
    q_id = (0.0, 0.0, 0.0, 1.0)
    q_neg_id = (0.0, 0.0, 0.0, -1.0)
    q_mid = quat_slerp_xyzw(q_id, q_neg_id, 0.5)
    r_mid = quat_xyzw_to_matrix(q_mid)
    assert r_mid[0][0] == pytest.approx(1.0, abs=1e-6)
    assert r_mid[1][1] == pytest.approx(1.0, abs=1e-6)
    assert r_mid[2][2] == pytest.approx(1.0, abs=1e-6)

    # Repair candidate builder produces valid poses including surface constraint views.
    surface_cands = build_repair_candidate_cameras(
        [src_cam_0, src_cam_1],
        surface_constraints=[
            {
                "kind": "water",
                "center": [2.0, 0.0, 2.0],
                "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
                "halfExtentsXZ": [3.0, 3.0],
                "thicknessMeters": 0.4,
            }
        ],
    )
    assert any(c["id"].startswith("surface_") for c in surface_cands)
    for cand in surface_cands:
        validate_rigid_w2c_matrix(cand["worldToCamera"])


def test_finite_obb_surface_constraint_masking():
    angle = math.pi / 2.0
    q_z90 = [0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)]
    constraint = {
        "kind": "glass",
        "center": [10.0, 2.0, 0.0],
        "rotationXYZW": q_z90,
        "halfExtentsXZ": [2.0, 3.0],
        "thicknessMeters": 0.5,
    }
    meters_per_unit = 0.5

    pts = [
        (10.0, 2.0, 0.0),
        (9.4, 3.5, 2.5),
        (10.0, 5.0, 0.0),
        (10.0, 2.0, 4.0),
        (8.5, 2.0, 0.0),
    ]
    mask, signed_y = mask_points_in_surface_obb(pts, constraint, meters_per_unit)
    assert mask == [True, True, False, False, False]
    assert signed_y[0] == pytest.approx(0.0, abs=1e-6)
    assert signed_y[1] == pytest.approx(0.6, abs=1e-6)
    assert signed_y[4] == pytest.approx(1.5, abs=1e-6)

    with pytest.raises(ValueError, match="metersPerSourceUnit"):
        point_in_surface_obb((0.0, 0.0, 0.0), constraint, 0.0)


def test_alpha_void_detection_and_holdout_split():
    assert compute_alpha_void_fraction([1.0, 0.95, 0.8, 0.5]) == pytest.approx(0.0)
    assert compute_alpha_void_fraction([0.0, 0.25, 0.49, 0.5, 1.0]) == pytest.approx(0.6)

    train_idx, holdout_idx = split_holdout_indices(16, holdout_stride=8)
    assert holdout_idx == [0, 8]
    assert set(train_idx).isdisjoint(set(holdout_idx))
    assert sorted(train_idx + holdout_idx) == list(range(16))


def test_sequential_phase_dispatch_enforces_no_co_residency_and_oom_backoff():
    trace: list[str] = []
    enhancer_loaded = {"active": False}

    def render_phase(round_idx: int, cands: Any) -> list[dict[str, Any]]:
        assert not enhancer_loaded["active"], "Enhancer must NEVER be loaded during Phase A Render"
        trace.append(f"r{round_idx}:render")
        return list(cands)

    def enhance_phase(round_idx: int, rendered: list[dict[str, Any]]) -> list[dict[str, Any]]:
        enhancer_loaded["active"] = True
        trace.append(f"r{round_idx}:enhance_load")
        trace.append(f"r{round_idx}:enhance_run")
        enhancer_loaded["active"] = False
        trace.append(f"r{round_idx}:enhance_unload")
        return rendered

    def distill_phase(round_idx: int, enhanced: list[dict[str, Any]]) -> dict[str, Any]:
        assert not enhancer_loaded["active"], "Enhancer must NEVER be loaded during Phase C Distill"
        trace.append(f"r{round_idx}:distill")
        return {"round": round_idx, "count": len(enhanced)}

    def clear_cache() -> None:
        trace.append("clear_vram")

    summaries = execute_sequential_refine_rounds(
        rounds_candidates=[[{"id": "a"}], [{"id": "b"}], [{"id": "c"}]],
        render_phase=render_phase,
        enhance_phase=enhance_phase,
        distill_phase=distill_phase,
        clear_cache=clear_cache,
    )
    assert len(summaries) == 3
    assert trace == [
        "r0:render", "clear_vram", "r0:enhance_load", "r0:enhance_run", "r0:enhance_unload", "clear_vram", "r0:distill", "clear_vram",
        "r1:render", "clear_vram", "r1:enhance_load", "r1:enhance_run", "r1:enhance_unload", "clear_vram", "r1:distill", "clear_vram",
        "r2:render", "clear_vram", "r2:enhance_load", "r2:enhance_run", "r2:enhance_unload", "clear_vram", "r2:distill", "clear_vram",
    ]

    tried_res: list[int] = []
    backoffs: list[tuple[int, int]] = []

    def _oom_until_800(res: int) -> str:
        tried_res.append(res)
        if res > 800:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return f"ok@{res}"

    out, final_res = run_with_oom_resolution_backoff(
        _oom_until_800,
        initial_resolution=1600,
        min_resolution=512,
        on_backoff=lambda old, new: backoffs.append((old, new)),
        clear_cache=lambda: None,
    )
    assert out == "ok@800" and final_res == 800
    assert tried_res == [1600, 800]
    assert backoffs == [(1600, 800)]

    with pytest.raises(RuntimeError, match="without truncating parent splats"):
        run_with_oom_resolution_backoff(
            lambda res: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            initial_resolution=1024,
            min_resolution=512,
            clear_cache=lambda: None,
        )


# ---------------------------------------------------------------------------
# 3. Security, PLY Validation, GPU Residency, Undistortion, Difix & Eval Regressions
# ---------------------------------------------------------------------------


def test_distill_uses_sequential_filenames_not_camera_id():
    distill_path = Path(__file__).resolve().parent.parent / "src/splat_gpu_kernels/refine/distill.py"
    distill_src = distill_path.read_text(encoding="utf-8")
    assert 'f"{cand[\'id\']}.png"' not in distill_src
    assert 'f"{cand[\'id\']}_alpha.npy"' not in distill_src
    assert 'f"{item[\'id\']}.png"' not in distill_src
    assert "render_{cand_idx:04d}.png" in distill_src
    assert "render_{cand_idx:04d}_alpha.npy" in distill_src
    assert "enhanced_{cand_idx:04d}.png" in distill_src


def test_strict_ply_validation_regressions(tmp_path: Path):
    # Case 1: NaN position at vertex index 1 of 32,768 -> rejected.
    n_verts = 32_768
    hdr_32k = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n_verts}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    good_row = struct.pack("<14f", 1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0)
    nan_pos_row = struct.pack("<14f", float("nan"), 2.0, 3.0, 0.1, 0.2, 0.3, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0)
    p_nan_32k = tmp_path / "nan_idx1_of_32768.ply"
    p_nan_32k.write_bytes(hdr_32k + good_row + nan_pos_row + good_row * (n_verts - 2))
    with pytest.raises(ValueError, match="non-finite"):
        validate_splat_ply_file(p_nan_32k)

    # Case 2: NaN f_rest_0 in a single-vertex SH3 file -> rejected.
    sh3_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in range(45))
        + "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    sh3_vals_bad = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3] + [float("nan")] + [0.0] * 44 + [1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0]
    p_nan_sh3 = tmp_path / "nan_f_rest_0_sh3.ply"
    p_nan_sh3.write_bytes(sh3_hdr + struct.pack("<59f", *sh3_vals_bad))
    with pytest.raises(ValueError, match="non-finite"):
        validate_splat_ply_file(p_nan_sh3)

    # Valid SH3 passes with sh_degree == 3.
    sh3_vals_ok = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3] + [0.0] * 45 + [1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0]
    p_ok_sh3 = tmp_path / "valid_sh3.ply"
    p_ok_sh3.write_bytes(sh3_hdr + struct.pack("<59f", *sh3_vals_ok))
    assert validate_splat_ply_file(p_ok_sh3).sh_degree == 3

    # Duplicate property name rejected.
    dup_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_dup = tmp_path / "dup_prop.ply"
    p_dup.write_bytes(dup_hdr + struct.pack("<15f", *([0.0] * 15)))
    with pytest.raises(ValueError, match="Duplicate PLY property"):
        validate_splat_ply_file(p_dup)

    # Non-float32 vertex property rejected.
    dbl_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property double x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_dbl = tmp_path / "double_prop.ply"
    p_dbl.write_bytes(dbl_hdr + struct.pack("<d13f", *([0.0] * 14)))
    with pytest.raises(ValueError, match="float/float32"):
        validate_splat_ply_file(p_dbl)

    # Multiple elements rejected.
    multi_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "element extra 1\nproperty float foo\n"
        "end_header\n"
    ).encode("ascii")
    p_multi = tmp_path / "multi_elem.ply"
    p_multi.write_bytes(multi_hdr + struct.pack("<15f", *([0.0] * 15)))
    with pytest.raises(ValueError, match="Unsupported PLY element"):
        validate_splat_ply_file(p_multi)

    # Invalid f_rest_* count (6) and non-contiguous f_rest_* indices rejected.
    bad_cnt_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in range(6))
        + "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_bad_cnt = tmp_path / "bad_rest_count.ply"
    p_bad_cnt.write_bytes(bad_cnt_hdr + struct.pack("<20f", *([0.0] * 20)))
    with pytest.raises(ValueError, match=r"Unsupported f_rest_\* count"):
        validate_splat_ply_file(p_bad_cnt)

    non_contig_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in (0, 1, 2, 3, 4, 5, 6, 7, 99))
        + "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_non_contig = tmp_path / "non_contig_rest.ply"
    p_non_contig.write_bytes(non_contig_hdr + struct.pack("<23f", *([0.0] * 23)))
    with pytest.raises(ValueError, match="Non-contiguous"):
        validate_splat_ply_file(p_non_contig)


def test_oom_backoff_smaller_active_region_fallback():
    tried: list[int] = []
    fallback_calls: list[int] = []
    warned_fallback: list[int] = []

    def _always_oom(res: int) -> str:
        tried.append(res)
        raise RuntimeError("CUDA out of memory")

    def _fallback_ok(res: int) -> str:
        fallback_calls.append(res)
        return f"fallback@{res}"

    out, final_res = run_with_oom_resolution_backoff(
        _always_oom,
        initial_resolution=1600,
        min_resolution=512,
        fallback_fn=_fallback_ok,
        on_fallback=lambda r: warned_fallback.append(r),
        clear_cache=lambda: None,
    )
    assert out == "fallback@512"
    assert final_res == 512
    assert tried == [1600, 800, 512]
    assert fallback_calls == [512]
    assert warned_fallback == [512]

    with pytest.raises(RuntimeError, match="smaller-active-region/chunked-camera fallback"):
        run_with_oom_resolution_backoff(
            _always_oom,
            initial_resolution=512,
            min_resolution=512,
            fallback_fn=lambda r: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            clear_cache=lambda: None,
        )


def test_colab_bootstrap_redacts_secrets_in_events_and_stderr(tmp_path: Path, monkeypatch, capsys):
    in_dir = tmp_path / "rp_in"
    out_dir = tmp_path / "rp_out"
    in_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.setattr(
        kernels_cli,
        "run_train_job",
        lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("Failed https://h/?colab-runtime-proxy-token=SECRET_JWT Bearer SECRET_TOKEN")
        ),
    )
    (in_dir / "submission.json").write_text(json.dumps({"stage": "train"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        colab_bootstrap.main(["--job-dir", str(in_dir), "--output-dir", str(out_dir), "--no-install"])
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "SECRET_JWT" not in captured.out and "SECRET_TOKEN" not in captured.out
    assert "SECRET_JWT" not in captured.err and "SECRET_TOKEN" not in captured.err
    assert "[REDACTED]" in captured.err
    assert "[REDACTED]]" not in captured.err
    rp_events = (out_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "SECRET_JWT" not in rp_events
    assert "SECRET_TOKEN" not in rp_events
    assert "[REDACTED]]" not in rp_events
    assert rp_events.count("[REDACTED]") >= 2


def test_distorted_cameras_undistorted_to_pinhole_or_rejected(tmp_path: Path):
    class FakeCamera:
        def __init__(self, model: str, params: list[float]):
            self.model = model
            self.params = params

    class FakeImage:
        def __init__(self, name: str, camera_id: int = 1):
            self.name = name
            self.camera_id = camera_id

    class FakeReconstruction:
        def __init__(self, cams: dict[int, FakeCamera], imgs: dict[int, FakeImage]):
            self.cameras = cams
            self.images = imgs

        def num_reg_images(self) -> int:
            return len(self.images)

    # Strict pinhole intrinsics rejects SIMPLE_RADIAL directly.
    rad_cam = FakeCamera("SIMPLE_RADIAL", [1000.0, 640.0, 360.0, -0.05])
    with pytest.raises(ValueError, match="must be undistorted to PINHOLE"):
        camera_intrinsics(rad_cam, 1280, 720, strict_pinhole=True)

    images_dir = tmp_path / "capture"
    sparse_dir = tmp_path / "sparse"
    images_dir.mkdir()
    sparse_dir.mkdir()
    (images_dir / "img_001.jpg").write_bytes(b"fake")
    (sparse_dir / "cameras.bin").write_bytes(b"fake")

    undistort_called: list[tuple[str, str, str]] = []

    class FakePycolmapOK:
        def Reconstruction(self, path: str):
            if "undistorted" in path:
                return FakeReconstruction(
                    {1: FakeCamera("PINHOLE", [1000.0, 1000.0, 640.0, 360.0])},
                    {1: FakeImage("img_001.jpg", 1)},
                )
            return FakeReconstruction(
                {1: FakeCamera("SIMPLE_RADIAL", [1000.0, 640.0, 360.0, -0.05])},
                {1: FakeImage("img_001.jpg", 1)},
            )

        def undistort_images(self, out_dir: str, sp_dir: str, im_dir: str):
            undistort_called.append((out_dir, sp_dir, im_dir))
            out_p = Path(out_dir)
            (out_p / "sparse").mkdir(parents=True, exist_ok=True)
            (out_p / "sparse" / "cameras.bin").write_bytes(b"pinhole")
            (out_p / "images").mkdir(parents=True, exist_ok=True)
            (out_p / "images" / "img_001.jpg").write_bytes(b"undistorted")

    m1, d1 = undistort_colmap_to_pinhole(
        FakePycolmapOK(), sparse_dir, images_dir, tmp_path / "undistorted_1"
    )
    assert str(m1.cameras[1].model) == "PINHOLE"
    assert d1 == tmp_path / "undistorted_1" / "images"
    assert len(undistort_called) == 1

    class FakePycolmapNoUndistort:
        def Reconstruction(self, _path: str):
            return FakeReconstruction(
                {1: FakeCamera("OPENCV", [1000.0, 1000.0, 640.0, 360.0, -0.1, 0.01, 0.0, 0.0])},
                {1: FakeImage("img_001.jpg", 1)},
            )

    with pytest.raises(RuntimeError, match="undistort_images is unavailable"):
        undistort_colmap_to_pinhole(
            FakePycolmapNoUndistort(), sparse_dir, images_dir, tmp_path / "und_fail_1"
        )


def test_short_round_bresenham_schedule_uses_enhanced_every_round():
    global_step = 0
    for round_idx in range(3):
        real_count = 0
        enh_count = 0
        for local_step in range(50):
            if should_use_real_view(global_step + local_step, 0.7, has_enhanced_views=True):
                real_count += 1
            else:
                enh_count += 1
        global_step += 50
        assert real_count == 35, f"round {round_idx}: expected 35 real steps, got {real_count}"
        assert enh_count == 15, f"round {round_idx}: expected 15 enhanced steps, got {enh_count}"

    assert all(not should_use_real_view(k, 0.0, has_enhanced_views=True) for k in range(20))
    assert all(should_use_real_view(k, 1.0, has_enhanced_views=True) for k in range(20))
    assert all(should_use_real_view(k, 0.5, has_enhanced_views=False) for k in range(20))


def test_difix_ref_revision_pin_and_loader_config(monkeypatch):
    monkeypatch.delenv("SPLAT_DIFIX_REF_REVISION", raising=False)
    assert len(DIFIX_REF_HF_REVISION) == 40
    assert all(ch in "0123456789abcdef" for ch in DIFIX_REF_HF_REVISION)
    assert DifixRefEnhancer().hf_revision == DIFIX_REF_HF_REVISION

    monkeypatch.setenv("SPLAT_DIFIX_REF_REVISION", "deadbeef" * 5)
    assert resolve_difix_ref_revision() == "deadbeef" * 5
    assert DifixRefEnhancer().hf_revision == "deadbeef" * 5
    assert DifixRefEnhancer(hf_revision="12345678" * 5).hf_revision == "12345678" * 5

    recorded_load: dict[str, Any] = {"slicing": []}

    class FakePipe:
        def to(self, dev: str) -> None:
            recorded_load["device"] = dev

        def enable_attention_slicing(self) -> None:
            recorded_load["slicing"].append("attention")

        def enable_vae_slicing(self) -> None:
            recorded_load["slicing"].append("vae_slicing")

        def enable_vae_tiling(self) -> None:
            recorded_load["slicing"].append("vae_tiling")

        def set_progress_bar_config(self, disable: bool = True) -> None:
            recorded_load["progress_disabled"] = disable

    class FakeDiffusionPipeline:
        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: Any) -> FakePipe:
            recorded_load["cls"] = cls
            recorded_load["repo_id"] = repo_id
            recorded_load["kwargs"] = kwargs
            return FakePipe()

    class FakeVaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 8) -> None:
            self.vae_scale_factor = vae_scale_factor

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    fake_diffusers = types.SimpleNamespace(
        DiffusionPipeline=FakeDiffusionPipeline,
        DDPMScheduler=type("DDPMScheduler", (), {}),
        VaeImageProcessor=FakeVaeImageProcessor,
    )
    fake_transformers = types.SimpleNamespace(
        CLIPTextModel=type("CLIPTextModel", (), {}),
        CLIPTokenizer=type("CLIPTokenizer", (), {}),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_condition", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_blocks", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(LoraConfig=object))
    monkeypatch.setitem(sys.modules, "einops", types.SimpleNamespace(rearrange=lambda x, *a, **kw: x))

    enh = DifixRefEnhancer(hf_revision=DIFIX_REF_HF_REVISION)
    enh.load(device="cuda", dtype="bfloat16", low_vram=True)
    assert recorded_load["cls"].__name__ == "DifixPipeline"
    assert recorded_load["cls"] is not FakeDiffusionPipeline
    assert recorded_load["repo_id"] == "nvidia/difix_ref"
    assert recorded_load["kwargs"]["revision"] == DIFIX_REF_HF_REVISION
    assert recorded_load["kwargs"]["trust_remote_code"] is True
    assert recorded_load["slicing"] == ["attention", "vae_slicing", "vae_tiling"]
    enh.unload()


def test_difix_pipeline_loader_invocation_and_capability_gate(monkeypatch):
    class FakeTensor:
        def __init__(self, rows: list[list[float]]) -> None:
            self.rows = [list(r) for r in rows]

        @property
        def shape(self) -> tuple[int, int]:
            return (len(self.rows), len(self.rows[0]) if self.rows else 0)

        def to(self, *args: Any, **kwargs: Any) -> "FakeTensor":
            return self

        def __mul__(self, scalar: float) -> "FakeTensor":
            return FakeTensor([[v * scalar for v in r] for r in self.rows])

        def __truediv__(self, scalar: float) -> "FakeTensor":
            return FakeTensor([[v / scalar for v in r] for r in self.rows])

        def __getitem__(self, sl: Any) -> "FakeTensor":
            res = self.rows[sl]
            return FakeTensor(res if isinstance(res, list) and res and isinstance(res[0], list) else [res])

    def _fake_cat(tensors: list[FakeTensor], dim: int = 0) -> FakeTensor:
        assert dim == 0
        merged: list[list[float]] = []
        for t in tensors:
            merged.extend(t.rows)
        return FakeTensor(merged)

    recorded: dict[str, Any] = {}

    class FakeDiffusionPipeline:
        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: Any) -> Any:
            if cls is FakeDiffusionPipeline:
                raise AttributeError("module 'diffusers' has no attribute 'DifixPipeline'")
            recorded["from_pretrained_cls"] = cls
            recorded["repo_id"] = repo_id
            recorded["kwargs"] = kwargs
            return cls(
                vae=fake_vae,
                text_encoder=fake_text_encoder,
                tokenizer=fake_tokenizer,
                unet=fake_unet,
                scheduler=fake_scheduler,
            )

        def to(self, device: str) -> Any:
            self._execution_device = device
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            recorded["progress_disabled"] = disable

    class FakeVaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 8) -> None:
            self.vae_scale_factor = vae_scale_factor

        def preprocess(self, image: Any) -> FakeTensor:
            return FakeTensor([[float(image)]])

        def postprocess(self, tensor: FakeTensor, output_type: str = "pil", do_denormalize: Any = None) -> list[str]:
            recorded["postprocess_batch"] = tensor.shape[0]
            return [f"enhanced:{r[0]:.2f}" for r in tensor.rows]

    class FakeDDPMScheduler:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(steps_offset=1, clip_sample=False)
            self.timesteps: list[int] = []

        def set_timesteps(self, timesteps: list[int] | None = None, device: Any = None, **kw: Any) -> None:
            self.timesteps = list(timesteps or [199])

        def scale_model_input(self, latents: FakeTensor, t: int) -> FakeTensor:
            return latents

        def step(self, noise_pred: FakeTensor, t: int, latents: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            recorded["sched_step_batch"] = latents.shape[0]
            recorded["sched_timestep"] = t
            return (latents,)

    class FakeVAE:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(block_out_channels=(128, 256, 512, 512), scaling_factor=0.5)
            self.dtype = "fp32"
            self.encoder = types.SimpleNamespace(current_down_blocks=[])
            self.decoder = types.SimpleNamespace(incoming_skip_acts=None)

        def encode(self, x: FakeTensor) -> Any:
            recorded["vae_encode_batch"] = x.shape[0]
            self.encoder.current_down_blocks = [FakeTensor([[10.0], [20.0]])]
            return types.SimpleNamespace(latents=x)

        def decode(self, z: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            recorded["vae_decode_batch"] = z.shape[0]
            recorded["decoder_skip_batches"] = [b.shape[0] for b in self.decoder.incoming_skip_acts]
            return (z,)

    class FakeUNet:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(sample_size=64)
            self.dtype = "bf16"
            self.device = "cuda"

        def __call__(self, latents: FakeTensor, t: int, encoder_hidden_states: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            recorded["unet_latent_batch"] = latents.shape[0]
            recorded["unet_prompt_batch"] = encoder_hidden_states.shape[0]
            return (latents,)

    class FakeTokenizer:
        model_max_length = 77

        def __call__(self, prompts: Any, **kw: Any) -> Any:
            return types.SimpleNamespace(input_ids=FakeTensor([[1.0]]))

    fake_vae = FakeVAE()
    fake_unet = FakeUNet()
    fake_scheduler = FakeDDPMScheduler()
    fake_text_encoder = lambda ids: (FakeTensor([[1.0]]),)
    fake_tokenizer = FakeTokenizer()

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cat=_fake_cat,
        tensor=lambda vals, **kw: list(vals),
        inference_mode=lambda: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None),
    )
    fake_gsplat = types.SimpleNamespace(rasterization=lambda **kw: None)
    fake_transformers = types.SimpleNamespace(CLIPTextModel=type("CLIPTextModel", (), {}), CLIPTokenizer=type("CLIPTokenizer", (), {}))
    fake_peft = types.SimpleNamespace(LoraConfig=type("LoraConfig", (), {}))
    fake_diffusers_full = types.SimpleNamespace(
        DiffusionPipeline=FakeDiffusionPipeline,
        DDPMScheduler=FakeDDPMScheduler,
        VaeImageProcessor=FakeVaeImageProcessor,
    )

    # Incomplete diffusers -> False
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(DiffusionPipeline=FakeDiffusionPipeline))
    assert is_cuda_enhancer_installed("difix_ref") is False

    # Missing peft -> False
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers_full)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace())
    assert is_cuda_enhancer_installed("difix_ref") is False

    # Missing transformers CLIPTokenizer -> False
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(CLIPTextModel=object))
    assert is_cuda_enhancer_installed("difix_ref") is False

    # CUDA unavailable -> False
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(fake_torch.cuda, "is_available", lambda: False)
    assert is_cuda_enhancer_installed("difix_ref") is False

    # Incompatible diffusers lacking both legacy and modern UNet blocks -> False
    monkeypatch.setattr(fake_torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "einops", types.SimpleNamespace(rearrange=lambda x, *a, **kw: x))
    monkeypatch.delitem(sys.modules, "diffusers.models.unet_2d_condition", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers.models.unet_2d_blocks", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers.models.unets.unet_2d_blocks", raising=False)
    assert is_cuda_enhancer_installed("difix_ref") is False

    # Missing einops -> False
    monkeypatch.setitem(sys.modules, "diffusers.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_condition", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_blocks", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "einops", None)
    assert is_cuda_enhancer_installed("difix_ref") is False

    # All components + CUDA available -> True
    monkeypatch.setitem(sys.modules, "einops", types.SimpleNamespace(rearrange=lambda x, *a, **kw: x))

    def _strict_register(self: Any, **kwargs: Any) -> None:
        for name, mod in kwargs.items():
            if mod is not None:
                assert hasattr(mod, "__module__") and isinstance(mod.__module__, str), f"{name} missing __module__"
            setattr(self, name, mod)

    monkeypatch.setattr(FakeDiffusionPipeline, "register_modules", _strict_register, raising=False)
    assert is_cuda_enhancer_installed("difix_ref") is True
    assert get_difix_pipeline_class().__name__ == "DifixPipeline"

    enh = DifixRefEnhancer()
    enh.load(device="cuda", dtype="bfloat16")
    assert recorded["from_pretrained_cls"].__name__ == "DifixPipeline"
    assert recorded["from_pretrained_cls"] is not FakeDiffusionPipeline
    result = enh.enhance_view(rendered_image=7.0, reference_image=9.0, strength="balanced")
    assert result == "enhanced:7.00"
    assert recorded["vae_encode_batch"] == 2
    assert recorded["unet_latent_batch"] == 2
    assert recorded["unet_prompt_batch"] == 2
    assert recorded["sched_timestep"] == 199
    assert recorded["vae_decode_batch"] == 1
    assert recorded["decoder_skip_batches"] == [1]
    assert recorded["postprocess_batch"] == 1
    enh.unload()


def test_oom_backoff_weakref_zero_live_refs_before_retry_and_fallback():
    class TrackedGPUTensor:
        def __init__(self, tag: str) -> None:
            self.tag = tag

    refs: list[weakref.ReferenceType[TrackedGPUTensor]] = []
    live_at_retry_start: list[tuple[str, int]] = []

    def _failing_phase(res: int) -> str:
        live_count = sum(1 for r in refs if r() is not None)
        live_at_retry_start.append((f"main@{res}", live_count))
        gpu_buf = TrackedGPUTensor(f"main@{res}")
        refs.append(weakref.ref(gpu_buf))
        raise RuntimeError("CUDA out of memory")

    def _fallback_phase(res: int) -> str:
        live_count = sum(1 for r in refs if r() is not None)
        live_at_retry_start.append((f"fallback@{res}", live_count))
        fb_buf = TrackedGPUTensor(f"fallback@{res}")
        refs.append(weakref.ref(fb_buf))
        return f"ok@{res}"

    out, final_res = run_with_oom_resolution_backoff(
        _failing_phase,
        initial_resolution=1600,
        min_resolution=512,
        fallback_fn=_fallback_phase,
    )
    assert out == "ok@512"
    assert final_res == 512
    assert live_at_retry_start == [
        ("main@1600", 0),
        ("main@800", 0),
        ("main@512", 0),
        ("fallback@512", 0),
    ]
    assert sum(1 for r in refs if r() is not None) == 0

    fb_refs: list[weakref.ReferenceType[TrackedGPUTensor]] = []

    def _oom_fallback(res: int) -> str:
        t = TrackedGPUTensor(f"fb_oom@{res}")
        fb_refs.append(weakref.ref(t))
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="smaller-active-region/chunked-camera fallback"):
        run_with_oom_resolution_backoff(
            _failing_phase,
            initial_resolution=512,
            min_resolution=512,
            fallback_fn=_oom_fallback,
        )
    assert sum(1 for r in fb_refs if r() is not None) == 0


def test_phase_a_render_fallback_uses_chunked_splats_and_lower_res(tmp_path: Path, monkeypatch):
    class MiniTensor:
        def __init__(self, data: Any) -> None:
            self.data = data

        @property
        def dtype(self) -> str:
            return "float32"

        @property
        def ndim(self) -> int:
            d = self.data
            n = 0
            while isinstance(d, list):
                n += 1
                if not d:
                    break
                d = d[0]
            return n

        @property
        def shape(self) -> tuple[int, ...]:
            dims: list[int] = []
            cur = self.data
            while isinstance(cur, list):
                dims.append(len(cur))
                if not cur:
                    break
                cur = cur[0]
            return tuple(dims)

        def numel(self) -> int:
            prod = 1
            for s in self.shape:
                prod *= s
            return prod

        def to(self, *args: Any, **kwargs: Any) -> "MiniTensor":
            return self

        def detach(self) -> "MiniTensor":
            return self

        def cpu(self) -> "MiniTensor":
            return self

        def numpy(self) -> Any:
            return self.data

        def float(self) -> "MiniTensor":
            return self

        @property
        def T(self) -> "MiniTensor":
            rows = self.data
            return MiniTensor([[rows[r][c] for r in range(len(rows))] for c in range(len(rows[0]))])

        def __matmul__(self, other: "MiniTensor") -> "MiniTensor":
            out = []
            for row in self.data:
                out.append([sum(row[k] * other.data[k][j] for k in range(len(row))) for j in range(len(other.data[0]))])
            return MiniTensor(out)

        def _map(self, other: Any, op: Any) -> "MiniTensor":
            def rec(a: Any, b: Any) -> Any:
                if isinstance(a, list):
                    if isinstance(b, list):
                        if len(b) == 1 and len(a) > 1:
                            return [rec(x, b[0]) for x in a]
                        if len(a) == 1 and len(b) > 1:
                            return [rec(a[0], y) for y in b]
                        return [rec(x, y) for x, y in zip(a, b)]
                    return [rec(x, b) for x in a]
                return op(a, b)

            b_val = other.data if isinstance(other, MiniTensor) else other
            return MiniTensor(rec(self.data, b_val))

        def __add__(self, other: Any) -> "MiniTensor":
            if isinstance(other, MiniTensor) and self.ndim == 2 and other.ndim == 1:
                return MiniTensor([[r[j] + other.data[j] for j in range(len(r))] for r in self.data])
            return self._map(other, lambda a, b: a + b)

        def __rsub__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: b - a)

        def __mul__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a * b)

        def __rmul__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: b * a)

        def __truediv__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a / b)

        def __gt__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a > b)

        def __ge__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a >= b)

        def __le__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a <= b)

        def __and__(self, other: "MiniTensor") -> "MiniTensor":
            return self._map(other, lambda a, b: bool(a) and bool(b))

        def clamp(self, min: float | None = None, max: float | None = None) -> "MiniTensor":
            def c(v: float) -> float:
                if min is not None and v < min:
                    v = min
                if max is not None and v > max:
                    v = max
                return v

            return self._map(0.0, lambda a, _: c(a))

        def reshape(self, *shape: int) -> "MiniTensor":
            if shape == (-1,):
                flat: list[Any] = []

                def _f(x: Any) -> None:
                    if isinstance(x, list):
                        for item in x:
                            _f(item)
                    else:
                        flat.append(x)

                _f(self.data)
                return MiniTensor(flat)
            return self

        def unsqueeze(self, dim: int) -> "MiniTensor":
            if dim == -1:
                return MiniTensor([[[v] for v in row] for row in self.data])
            return self

        def squeeze(self, dim: int = -1) -> "MiniTensor":
            if dim == -1 and self.ndim == 3 and self.shape[2] == 1:
                return MiniTensor([[cell[0] for cell in row] for row in self.data])
            return self

        def __getitem__(self, idx: Any) -> "MiniTensor":
            if idx is None:
                return MiniTensor([self.data])
            if isinstance(idx, MiniTensor):
                return MiniTensor([self.data[int(i)] for i in idx.data])
            if isinstance(idx, tuple):
                r_idx, c_idx = idx
                rows = self.data[r_idx] if isinstance(r_idx, slice) else [self.data[r_idx]]
                out = [r[c_idx] for r in rows]
                return MiniTensor(out if isinstance(r_idx, slice) else out[0])
            return MiniTensor(self.data[idx])

    def _zeros(shape: tuple[int, ...], dtype: Any = None) -> MiniTensor:
        def build(dims: tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return [0.0] * dims[0]
            return [build(dims[1:]) for _ in range(dims[0])]

        return MiniTensor(build(shape))

    def _ones(shape: tuple[int, ...], dtype: Any = None) -> MiniTensor:
        def build(dims: tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return [1.0] * dims[0]
            return [build(dims[1:]) for _ in range(dims[0])]

        return MiniTensor(build(shape))

    fake_F = types.SimpleNamespace(normalize=lambda t, dim=-1: t)
    fake_torch = types.SimpleNamespace(
        float32="float32",
        uint8="uint8",
        nn=types.SimpleNamespace(functional=fake_F),
        tensor=lambda d, **kw: MiniTensor(d),
        zeros=_zeros,
        ones=_ones,
        nonzero=lambda mask, as_tuple=False: MiniTensor([[i] for i, v in enumerate(mask.data) if v]),
        argsort=lambda t, descending=False: MiniTensor(
            sorted(range(len(t.data)), key=lambda i: t.data[i], reverse=descending)
        ),
        exp=lambda t: t,
        sigmoid=lambda t: t,
        cat=lambda ts, dim=1: ts[0],
        no_grad=lambda: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
    )

    rast_calls: list[dict[str, Any]] = []

    def _fake_rasterization(*, means: MiniTensor, width: int, height: int, **kw: Any) -> tuple[MiniTensor, MiniTensor, dict]:
        zs = [row[2] for row in means.data]
        rast_calls.append({"n": means.shape[0], "width": width, "height": height, "zs": zs})
        is_near = (sum(zs) / len(zs)) < 5.5
        rgb_pix = [0.4, 0.0, 0.0] if is_near else [0.0, 0.8, 0.0]
        ren = MiniTensor([[[list(rgb_pix) for _ in range(width)] for _ in range(height)]])
        alp = MiniTensor([[[[0.5] for _ in range(width)] for _ in range(height)]])
        return ren, alp, {}

    class FakeArr:
        def __init__(self, data: Any) -> None:
            self.data = data

        def astype(self, _dt: Any) -> "FakeArr":
            return self

        def __lt__(self, thresh: float) -> "FakeArr":
            flat = [v < thresh for row in self.data for v in row]
            return FakeArr(flat)

        def mean(self) -> float:
            return sum(1.0 for x in self.data if x) / max(1, len(self.data))

    class FakePILImg:
        def save(self, path: Path) -> None:
            Path(path).write_bytes(b"fake-png")

    fake_np = types.SimpleNamespace(
        float32="f32",
        save=lambda p, arr: Path(p).write_bytes(b"fake-npy"),
    )
    fake_pil = types.SimpleNamespace(Image=types.SimpleNamespace(fromarray=lambda arr: FakePILImg()))

    orig_numpy = MiniTensor.numpy
    monkeypatch.setattr(MiniTensor, "numpy", lambda self: FakeArr(orig_numpy(self)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "gsplat", types.SimpleNamespace(rasterization=_fake_rasterization))
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    depths = [9.0, 2.0, 7.0, 1.0, 10.0, 4.0, 8.0, 3.0, 6.0, 5.0]
    cpu_params = {
        "means": MiniTensor([[0.0, 0.0, z] for z in depths]),
        "quats": MiniTensor([[1.0, 0.0, 0.0, 0.0] for _ in depths]),
        "scales": MiniTensor([[0.0, 0.0, 0.0] for _ in depths]),
        "opacities": MiniTensor([0.5 for _ in depths]),
        "sh0": MiniTensor([[[0.5, 0.5, 0.5]] for _ in depths]),
        "shN": MiniTensor([[] for _ in depths]),
    }
    cand = {
        "id": "c0",
        "worldToCamera": _identity_w2c(),
        "width": 512,
        "height": 32,
        "fx": 500.0,
        "fy": 500.0,
        "cx": 256.0,
        "cy": 16.0,
    }

    out_dir = tmp_path / "phase_a_chunked"
    out_dir.mkdir()
    items, voids = cuda_phase_a_render(
        cpu_params, [cand], 0, out_dir, 512, cancel_ev=threading.Event(), chunked_camera=True, device="cpu"
    )
    assert len(items) == 1
    assert len(rast_calls) == 2
    assert all(c["n"] == 5 for c in rast_calls)
    assert rast_calls[0]["zs"] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert rast_calls[1]["zs"] == [6.0, 7.0, 8.0, 9.0, 10.0]
    assert all(c["width"] == 256 and c["height"] == 16 for c in rast_calls)
    assert voids == [0.0]

    # Direct front-to-back compositing math check.
    rgb_c, alp_c = rasterize_camera_chunked_splats(
        cpu_params, _identity_w2c(), fx=500.0, fy=500.0, cx=2.0, cy=2.0, rw=4, rh=4, sh_degree=0, device="cpu"
    )
    assert math.isclose(rgb_c.data[0][0][0], 0.4, abs_tol=1e-6)
    assert math.isclose(rgb_c.data[0][0][1], 0.4, abs_tol=1e-6)
    assert math.isclose(alp_c.data[0][0][0], 0.75, abs_tol=1e-6)


def test_unbiased_target_pin_supervision_500_steps_70_percent():
    real_idx = 0
    enh_idx = 0
    enh_hits = {i: 0 for i in range(5)}
    real_hits = {i: 0 for i in range(20)}

    for step in range(500):
        use_real, view_idx, real_idx, enh_idx = select_distill_view_step(
            step, real_idx, enh_idx, num_real_views=20, num_enhanced_views=5, anchor_real_view_weight=0.7
        )
        if use_real:
            real_hits[view_idx] += 1
        else:
            enh_hits[view_idx] += 1

    assert real_idx == 350
    assert enh_idx == 150
    assert enh_hits == {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}
    assert min(real_hits.values()) == 17 and max(real_hits.values()) == 18

    # Multi-round continuity preserves exact 30 hits per pin.
    g_cursor = 0
    r_cursor = 0
    e_cursor = 0
    multi_enh_hits = {i: 0 for i in range(5)}
    for r_steps in (166, 166, 168):
        r_local = r_cursor
        e_local = e_cursor
        for lstep in range(r_steps):
            use_real, view_idx, r_local, e_local = select_distill_view_step(
                g_cursor + lstep, r_local, e_local, num_real_views=20, num_enhanced_views=5, anchor_real_view_weight=0.7
            )
            if not use_real:
                multi_enh_hits[view_idx] += 1
        g_cursor += r_steps
        r_cursor = r_local
        e_cursor = e_local
    assert multi_enh_hits == {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}


def test_matched_baseline_and_post_refine_holdout_eval_after_oom_backoff():
    reeval_calls: list[tuple[int, bool]] = []
    b1, r1, cfg1 = reconcile_matched_holdout_eval(
        baseline_psnr=25.0,
        baseline_config=(1600, False),
        eval_post=lambda res, ch: (27.5, (1600, False)),
        eval_baseline_at=lambda res, ch: (reeval_calls.append((res, ch)) or 25.0, (res, ch)),
    )
    assert (b1, r1, cfg1) == (25.0, 27.5, (1600, False))
    assert reeval_calls == []

    reeval_notice: list[tuple[tuple[int, bool], tuple[int, bool]]] = []
    b2, r2, cfg2 = reconcile_matched_holdout_eval(
        baseline_psnr=25.0,
        baseline_config=(1600, False),
        eval_post=lambda res, ch: (31.0, (512, True)),
        eval_baseline_at=lambda res, ch: (reeval_calls.append((res, ch)) or 29.5, (res, ch)),
        on_reeval_baseline=lambda old_c, new_c: reeval_notice.append((old_c, new_c)),
    )
    assert reeval_calls == [(512, True)]
    assert reeval_notice == [((1600, False), (512, True))]
    assert (b2, r2, cfg2) == (29.5, 31.0, (512, True))
    assert round(r2 - b2, 2) == 1.5

    post_calls: list[tuple[int, bool]] = []

    def _post_eval(res: int, ch: bool) -> tuple[float, tuple[int, bool]]:
        post_calls.append((res, ch))
        if not ch:
            return (28.0, (800, False))
        return (30.2, (512, True))

    b3, r3, cfg3 = reconcile_matched_holdout_eval(
        baseline_psnr=25.0,
        baseline_config=(1600, False),
        eval_post=_post_eval,
        eval_baseline_at=lambda res, ch: (29.0, (512, True)),
    )
    assert post_calls == [(1600, False), (512, True)]
    assert (b3, r3, cfg3) == (29.0, 30.2, (512, True))


def test_structured_secret_redaction_and_traceback_hygiene(tmp_path: Path, monkeypatch, capsys):
    raw_jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyMTIzNCJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    payload = {
        "token": "tok_plain_123",
        "authorization": "Bearer bearer_secret_456",
        "api_key": "sk-apikey-789",
        "apiKey": "sk-camel-000",
        "proxy_token": "prox_abc",
        "proxyToken": "prox_camel",
        "secret": "my_super_secret",
        "jwt": raw_jwt,
        "password": "hunter2_password",
        "nested": {
            "headers": {"Authorization": f"Bearer {raw_jwt}", "X-API-Key": "xkey_999"},
            "items": [f"raw jwt inside list: {raw_jwt}", "safe status text"],
        },
        "safeCount": 42,
    }

    cleaned = redact_secrets_in_obj(payload)
    dumped = json.dumps(cleaned)
    for leak in (
        "tok_plain_123",
        "bearer_secret_456",
        "sk-apikey-789",
        "sk-camel-000",
        "prox_abc",
        "prox_camel",
        "my_super_secret",
        raw_jwt,
        "hunter2_password",
        "xkey_999",
    ):
        assert leak not in dumped, f"leaked secret {leak!r} in {dumped}"
    assert cleaned["safeCount"] == 42
    assert "safe status text" in dumped

    tb_sample = (
        "Traceback (most recent call last):\n"
        f"  RuntimeError: headers={{'Authorization': 'Bearer b_tok_1', 'api_key': 'k_2', 'password': 'p_3'}} "
        f"url=https://colab/?colab-runtime-proxy-token=pt_4 jwt={raw_jwt}\n"
    )
    redacted_tb = redact_secrets(tb_sample)
    for leak in ("b_tok_1", "k_2", "p_3", "pt_4", raw_jwt):
        assert leak not in redacted_tb
    assert "[REDACTED]]" not in redacted_tb
    assert redact_secrets(redacted_tb) == redacted_tb

    # colab_bootstrap.main() never leaks raw secrets to stdout, stderr, or events.jsonl.
    in_dir = tmp_path / "rp_tb_in"
    out_dir = tmp_path / "rp_tb_out"
    in_dir.mkdir()
    out_dir.mkdir()

    def _boom_with_secrets(*a: Any, **kw: Any) -> None:
        raise RuntimeError(f"Auth failed Authorization: Bearer secret_b99 api_key=sk_99 {raw_jwt}")

    monkeypatch.setattr(kernels_cli, "run_train_job", _boom_with_secrets)
    (in_dir / "submission.json").write_text(json.dumps({"stage": "train"}), encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        colab_bootstrap.main(["--job-dir", str(in_dir), "--output-dir", str(out_dir), "--no-install"])
    assert exit_info.value.code == 1
    assert (out_dir / "DONE").exists()
    captured = capsys.readouterr()
    events_raw = (out_dir / "events.jsonl").read_text(encoding="utf-8")
    for text in (captured.out, captured.err, events_raw):
        for leak in ("secret_b99", "sk_99", raw_jwt):
            assert leak not in text
    assert "[REDACTED]" in captured.err
    assert "[REDACTED]" in events_raw


def test_holdout_suppression_on_non_convergent_backoff_and_quoted_secret_redaction():
    post_calls = iter([(22.5, (512, True)), (22.1, (256, True)), (22.0, (256, True)), (21.9, (128, True))])
    base_calls = iter([(23.0, (512, False)), (22.8, (256, False)), (22.7, (128, False))])
    b, r, cfg = reconcile_matched_holdout_eval(
        baseline_psnr=24.0,
        baseline_config=(1024, False),
        eval_post=lambda _res, _ch: next(post_calls),
        eval_baseline_at=lambda _res, _ch: next(base_calls),
    )
    assert b is None and r is None and cfg == (128, True)

    sample_text = (
        'api_key="SUPER_SECRET_KEY_1" token=\'SUPER_SECRET_KEY_2\' '
        'Proxy-Token: MY_PROXY_SECRET x-colab-runtime-proxy-token: "MY_PROXY_2"'
    )
    scrubbed = redact_secrets(sample_text)
    for leak in ("SUPER_SECRET_KEY_1", "SUPER_SECRET_KEY_2", "MY_PROXY_SECRET", "MY_PROXY_2"):
        assert leak not in scrubbed

    url_key_obj = {
        "https://colab.example/upload?colab-runtime-proxy-token=LEAKED_URL_TOK": "ok",
        "nested": {"https://x/?token=LEAKED_NESTED_KEY": "ok"},
    }
    serialized = json.dumps(redact_secrets_in_obj(url_key_obj))
    assert "LEAKED_URL_TOK" not in serialized
    assert "LEAKED_NESTED_KEY" not in serialized


def test_difix_modern_diffusers_043_compat_shims(monkeypatch):
    """Regression test for live Colab L4 diffusers 0.43.0 + transformers 5.x findings."""

    class FakeBasePipeline:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            return cls()

    class FakeFromOriginalModelMixin:
        pass

    class FakePeftAdapterMixin:
        def add_adapter(self, cfg: Any, adapter_name: str = "default") -> str:
            return f"added:{adapter_name}"

    class FakeGLIGENProjection:
        pass

    fake_blocks_mod = types.SimpleNamespace(get_down_block=object, get_up_block=object)
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: True),
    )

    class FakeVaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 8) -> None:
            self.vae_scale_factor = vae_scale_factor

    fake_diffusers = types.SimpleNamespace(
        DiffusionPipeline=FakeBasePipeline,
        DDPMScheduler=type("DDPMScheduler", (), {}),
        VaeImageProcessor=FakeVaeImageProcessor,
    )
    fake_transformers = types.SimpleNamespace(
        CLIPTextModel=type("CLIPTextModel", (), {}),
        CLIPTokenizer=type("CLIPTokenizer", (), {}),
    )
    fake_peft = types.SimpleNamespace(LoraConfig=type("LoraConfig", (), {}))
    fake_einops = types.SimpleNamespace(rearrange=lambda x, *a, **kw: x)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "gsplat", types.SimpleNamespace(rasterization=lambda **kw: None))
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unets", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unets.unet_2d_blocks", fake_blocks_mod)
    monkeypatch.delitem(sys.modules, "diffusers.models.unet_2d_blocks", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "diffusers.loaders",
        types.SimpleNamespace(
            FromOriginalModelMixin=FakeFromOriginalModelMixin,
            PeftAdapterMixin=FakePeftAdapterMixin,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "diffusers.models.embeddings",
        types.SimpleNamespace(GLIGENTextBoundingboxProjection=FakeGLIGENProjection),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "einops", fake_einops)
    monkeypatch.delitem(sys.modules, "pipeline_difix", raising=False)
    monkeypatch.delitem(sys.modules, "difix.pipeline_difix", raising=False)

    cls = get_difix_pipeline_class()
    assert cls.__name__ == "DifixPipeline"
    assert sys.modules["diffusers.models.unet_2d_blocks"] is fake_blocks_mod
    vae_mixin = getattr(sys.modules["diffusers.loaders"], "FromOriginalVAEMixin")
    assert issubclass(vae_mixin, FakeFromOriginalModelMixin)
    assert issubclass(vae_mixin, FakePeftAdapterMixin)
    assert vae_mixin().add_adapter(object(), adapter_name="vae_skip") == "added:vae_skip"
    assert getattr(sys.modules["diffusers.models.embeddings"], "PositionNet") is FakeGLIGENProjection
    assert is_cuda_enhancer_installed("difix_ref") is True
