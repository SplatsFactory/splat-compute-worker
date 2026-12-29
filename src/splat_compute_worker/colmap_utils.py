"""Compatibility shim re-exporting COLMAP/GLOMAP reconstruction helpers from `splat_gpu_kernels.reconstruct`."""

from __future__ import annotations

from splat_gpu_kernels.reconstruct import (
    IMAGE_EXTENSIONS,
    build_undistort_camera_options,
    camera_intrinsics,
    compute_camera_group_stats,
    extract_features_compat,
    extract_features_grouped,
    image_group_name,
    is_pinhole_camera,
    list_capture_images,
    locate_sparse_model,
    resolve_camera_grouping,
    resolve_camera_models_by_group,
    resolve_match_pairs_file,
    run_custom_pairs_matching,
    run_two_stage_exhaustive_matching,
    safe_extract_tar,
    safe_image_path,
    undistort_colmap_to_pinhole,
    verify_database_camera_models,
)
from splat_gpu_kernels.reconstruct.camera_groups import (
    _COLMAP_CAMERA_MODEL_IDS,
    _camera_model_id_for_name,
)

__all__ = [
    "IMAGE_EXTENSIONS",
    "_COLMAP_CAMERA_MODEL_IDS",
    "_camera_model_id_for_name",
    "build_undistort_camera_options",
    "camera_intrinsics",
    "compute_camera_group_stats",
    "extract_features_compat",
    "extract_features_grouped",
    "image_group_name",
    "is_pinhole_camera",
    "list_capture_images",
    "locate_sparse_model",
    "resolve_camera_grouping",
    "resolve_camera_models_by_group",
    "resolve_match_pairs_file",
    "run_custom_pairs_matching",
    "run_two_stage_exhaustive_matching",
    "safe_extract_tar",
    "safe_image_path",
    "undistort_colmap_to_pinhole",
    "verify_database_camera_models",
]
