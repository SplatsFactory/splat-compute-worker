"""Compatibility shim re-exporting preview PLY builders from `splat_gpu_kernels.train.preview_ply`."""

from __future__ import annotations

from splat_gpu_kernels.train.preview_ply import (
    SH0_PLY_HEADER_TEMPLATE,
    SH_C0,
    export_compact_gsplat_preview_ply,
    rgb_to_sh0,
    write_sh0_preview_ply,
    write_sparse_points_as_splat_ply,
)

__all__ = [
    "SH_C0",
    "SH0_PLY_HEADER_TEMPLATE",
    "export_compact_gsplat_preview_ply",
    "rgb_to_sh0",
    "write_sh0_preview_ply",
    "write_sparse_points_as_splat_ply",
]
