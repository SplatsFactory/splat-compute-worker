"""COLMAP/GLOMAP camera grouping, feature extraction, matching, and undistortion kernels."""

from __future__ import annotations

from .camera_groups import (
    IMAGE_EXTENSIONS,
    compute_camera_group_stats,
    extract_features_compat,
    extract_features_grouped,
    image_group_name,
    list_capture_images,
    normalize_camera_model_name,
    resolve_camera_grouping,
    resolve_camera_models_by_group,
    safe_resolve_under,
    validate_relative_path,
    verify_database_camera_models,
)
from .mapping import cluster_stats, clusters_to_keep, require_solver, run_mapping
from .matching import (
    resolve_match_pairs_file,
    run_custom_pairs_matching,
    run_two_stage_exhaustive_matching,
)
from .undistort import (
    build_undistort_camera_options,
    camera_intrinsics,
    is_pinhole_camera,
    locate_sparse_model,
    safe_extract_tar,
    safe_image_path,
    undistort_colmap_to_pinhole,
)

__all__ = [
    "IMAGE_EXTENSIONS",
    "build_undistort_camera_options",
    "camera_intrinsics",
    "cluster_stats",
    "clusters_to_keep",
    "compute_camera_group_stats",
    "extract_features_compat",
    "extract_features_grouped",
    "image_group_name",
    "is_pinhole_camera",
    "list_capture_images",
    "locate_sparse_model",
    "normalize_camera_model_name",
    "require_solver",
    "resolve_camera_grouping",
    "resolve_camera_models_by_group",
    "resolve_match_pairs_file",
    "run_custom_pairs_matching",
    "run_mapping",
    "run_two_stage_exhaustive_matching",
    "safe_extract_tar",
    "safe_image_path",
    "safe_resolve_under",
    "undistort_colmap_to_pinhole",
    "validate_relative_path",
    "verify_database_camera_models",
]
