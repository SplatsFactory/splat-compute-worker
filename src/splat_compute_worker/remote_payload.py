"""Compatibility shim delegating Colab remote execution to `splat_gpu_kernels`.

Preserves module-level paths, helpers, and monkeypatch points used by `ColabBridgeRunner`
and the existing test suite during Wave 1->2 migration.
"""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from splat_gpu_kernels.cli import (
    ensure_cuda_arch_env as _ensure_cuda_arch_env,
    run_reconstruct_job,
    run_refine_job,
    run_train_job,
)
from splat_gpu_kernels.colab_bootstrap import (
    COLAB_SUPPORTED_REFINE_MODELS,
    DEFAULT_DONE_PATH,
    DEFAULT_EVENTS_PATH,
    DEFAULT_INPUT_DIR,
    DEFAULT_OUT_DIR,
)
from splat_gpu_kernels.events import (
    EventWriter,
    query_nvidia_gpu as query_gpu,
    redact_secrets,
    redact_secrets_in_obj as _redact_obj,
    utc_now_iso as now_iso,
)
from splat_gpu_kernels.reconstruct import (
    camera_intrinsics,
    compute_camera_group_stats,
    extract_features_compat,
    extract_features_grouped,
    is_pinhole_camera as _is_pinhole_camera,
    list_capture_images,
    locate_sparse_model as _locate_sparse_model,
    resolve_match_pairs_file,
    run_custom_pairs_matching,
    run_two_stage_exhaustive_matching,
    safe_extract_tar as _safe_extract_tar,
    safe_image_path as _safe_image_path,
    undistort_colmap_to_pinhole,
)
from splat_gpu_kernels.refine import (
    DIFIX_REF_HF_REVISION,
    SH_C0,
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    clear_cuda_cache as _clear_vram,
    cuda_eval_holdout as _refine_eval_holdout,
    cuda_phase_a_render,
    cuda_phase_b_enhance,
    cuda_phase_c_distill,
    execute_sequential_refine_rounds,
    get_cuda_vram_stats as _vram_stats,
    get_difix_pipeline_class as _get_difix_pipeline_class,
    load_ply_to_gsplat_params,
    reconcile_matched_holdout_eval as _reconcile_matched_holdout_eval,
    reset_cuda_peak_memory_stats as _reset_vram_peak,
    run_with_oom_resolution_backoff as _run_with_oom_backoff,
    save_gsplat_params_to_ply as _save_cpu_params_to_ply,
    select_distill_view_step as _core_select_distill_view_step,
    should_use_real_view as _should_use_real_view,
    split_holdout_indices,
    validate_splat_ply_file as _core_validate_splat_ply_file,
)
from splat_gpu_kernels.train import (
    export_compact_gsplat_preview_ply,
    run_gsplat_training,
    write_sparse_points_as_splat_ply,
)
from splat_gpu_kernels.wheels import (
    PREBUILT_GSPLAT_WHEELS,
    ensure_packages as _core_ensure_packages,
    purge_modules as _purge_modules,
    resolve_prebuilt_gsplat_wheel as _resolve_prebuilt_gsplat_wheel,
    try_install_prebuilt_gsplat as _core_try_install_prebuilt_gsplat,
)

EVENTS_PATH = DEFAULT_EVENTS_PATH
OUT_DIR = DEFAULT_OUT_DIR
INPUT_DIR = DEFAULT_INPUT_DIR
DONE_PATH = DEFAULT_DONE_PATH


def emit(event: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EventWriter(events_path=EVENTS_PATH).emit(event)


def _try_install_prebuilt_gsplat(spec: dict[str, str]) -> bool:
    return _core_try_install_prebuilt_gsplat(
        spec,
        emit_fn=emit,
        urlopen=urllib.request.urlopen,
        check_call=subprocess.check_call,
    )


def ensure_packages(pkgs: list[str]) -> None:
    _core_ensure_packages(
        pkgs,
        emit_fn=emit,
        resolve_wheel_fn=lambda: _resolve_prebuilt_gsplat_wheel(),
        urlopen=urllib.request.urlopen,
        check_call=subprocess.check_call,
    )


def write_sh0_ply(
    path: Path, means: Any, scales: Any, quats: Any, opacities: Any, sh0: Any, max_splats: int
) -> None:
    export_compact_gsplat_preview_ply(
        path, means=means, scales=scales, quats=quats, opacities=opacities, sh0=sh0, max_splats=max_splats
    )


def write_sparse_snapshot_ply(path: Path, pts: Any, max_points: int = 120_000) -> None:
    rows = [
        (float(r[0]), float(r[1]), float(r[2]), int(r[3]), int(r[4]), int(r[5]))
        for r in pts
    ]
    write_sparse_points_as_splat_ply(path, rows, max_points=max_points)


def _cam_intr_pinhole(cam: Any, w: int, h: int) -> tuple[float, float, float, float]:
    return camera_intrinsics(cam, w, h, strict_pinhole=True)


def _undistort_colmap_to_pinhole(
    pycolmap: Any, sparse_dir: Path, images_dir: Path, und_dir: Path
) -> tuple[Any, Path]:
    return undistort_colmap_to_pinhole(
        pycolmap,
        sparse_dir,
        images_dir,
        und_dir,
        on_progress=lambda detail: emit(
            {"kind": "progress", "phase": "refining", "subphase": "refine:undistort", "detail": detail}
        ),
    )


def _validate_splat_ply_file(ply_path: Path) -> dict[str, Any]:
    info = _core_validate_splat_ply_file(ply_path)
    return {
        "vertex_count": info.vertex_count,
        "sh_degree": info.sh_degree,
        "header_bytes": info.header_bytes,
        "vertex_stride": info.vertex_stride,
        "vertex_properties": [p[0] for p in info.vertex_properties],
    }


def _load_ply_to_cpu_params(ply_path: Path) -> tuple[dict[str, Any], int]:
    return load_ply_to_gsplat_params(ply_path, device="cpu")


def _select_distill_view_step(
    global_idx: int,
    real_step_idx: int,
    enhanced_step_idx: int,
    *,
    num_real_views: int,
    num_enhanced_views: int,
    anchor_weight: float,
) -> tuple[bool, int, int, int]:
    return _core_select_distill_view_step(
        global_idx,
        real_step_idx,
        enhanced_step_idx,
        num_real_views=num_real_views,
        num_enhanced_views=num_enhanced_views,
        anchor_real_view_weight=anchor_weight,
    )


def _refine_phase_a_render(
    cpu_params: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    sh_deg: int,
    r_dir: Path,
    working_res: int,
    *,
    chunked_camera: bool = False,
    device: str = "cuda",
    max_splats_per_chunk: int | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    return cuda_phase_a_render(
        cpu_params,
        candidates,
        sh_deg,
        r_dir,
        working_res,
        chunked_camera=chunked_camera,
        device=device,
        max_splats_per_chunk=max_splats_per_chunk,
    )


def _emit_vram_checkpoint(phase_label: str) -> dict[str, int]:
    peak_bytes = _vram_stats()["peakAllocatedBytes"]
    _clear_vram()
    post_bytes = _vram_stats()["allocatedBytes"]
    emit(
        {
            "kind": "log",
            "phase": "refining",
            "subphase": f"refine:vram:{phase_label}",
            "detail": (
                f"VRAM after {phase_label}: peak={peak_bytes / (1024 ** 2):.1f} MiB, "
                f"post={post_bytes / (1024 ** 2):.1f} MiB"
            ),
        }
    )
    return {"peakAllocatedBytes": peak_bytes, "postPhaseAllocatedBytes": post_bytes}


def run_reconstruct(submission: dict[str, Any]) -> None:
    run_reconstruct_job(
        submission,
        inputs_dir=INPUT_DIR,
        output_dir=OUT_DIR,
        emit_fn=emit,
        query_gpu_fn=query_gpu,
        ensure_packages_fn=lambda pkgs: ensure_packages(list(pkgs)),
        write_sparse_snapshot_fn=write_sparse_snapshot_ply,
    )


def run_train(submission: dict[str, Any]) -> None:
    run_train_job(
        submission,
        inputs_dir=INPUT_DIR,
        output_dir=OUT_DIR,
        emit_fn=emit,
        query_gpu_fn=query_gpu,
        ensure_packages_fn=lambda pkgs: ensure_packages(list(pkgs)),
        ensure_cuda_arch_fn=lambda: _ensure_cuda_arch_env(),
        final_ply_prefix="colab_gsplat",
        finished_detail_suffix="on Colab GPU",
    )


def run_refine(submission: dict[str, Any]) -> None:
    run_refine_job(
        submission,
        inputs_dir=INPUT_DIR,
        output_dir=OUT_DIR,
        emit_fn=emit,
        query_gpu_fn=query_gpu,
        ensure_packages_fn=lambda pkgs: ensure_packages(list(pkgs)),
        ensure_cuda_arch_fn=lambda: _ensure_cuda_arch_env(),
        supported_models=COLAB_SUPPORTED_REFINE_MODELS,
        runtime_label="Colab",
        final_ply_prefix="colab_refined",
    )


def main() -> None:
    exit_code = 0
    try:
        sub = json.loads((INPUT_DIR / "submission.json").read_text(encoding="utf-8"))
        stage = sub.get("stage")
        if stage == "reconstruct":
            run_reconstruct(sub)
        elif stage == "train":
            run_train(sub)
        elif stage == "refine":
            run_refine(sub)
        else:
            raise ValueError(f"Unsupported job stage: {stage!r}")
    except Exception as exc:
        safe_detail = redact_secrets(str(exc))
        safe_tb = redact_secrets(traceback.format_exc())
        emit({"kind": "failed", "phase": "failed", "detail": safe_detail})
        sys.stderr.write(safe_tb)
        sys.stderr.flush()
        exit_code = 1
    finally:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        DONE_PATH.write_text("1", encoding="utf-8")
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
