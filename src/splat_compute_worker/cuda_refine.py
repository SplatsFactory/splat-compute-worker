"""Compatibility shim re-exporting CUDA refine phase helpers from `splat_gpu_kernels.refine.distill`.

Sequential integer-indexed output filename contract (enforced in `splat_gpu_kernels.refine.distill`):
- `render_{cand_idx:04d}.png`
- `render_{cand_idx:04d}_alpha.npy`
- `enhanced_{cand_idx:04d}.png`
"""

from __future__ import annotations

from splat_gpu_kernels.refine.distill import (
    cuda_eval_holdout,
    cuda_phase_a_render,
    cuda_phase_b_enhance,
    cuda_phase_c_distill,
    load_frame_tensor_cuda,
    make_gsplat_colors,
    rasterize_camera_chunked_splats,
    scaled_refine_dims,
    select_active_region_indices,
)

__all__ = [
    "cuda_eval_holdout",
    "cuda_phase_a_render",
    "cuda_phase_b_enhance",
    "cuda_phase_c_distill",
    "load_frame_tensor_cuda",
    "make_gsplat_colors",
    "rasterize_camera_chunked_splats",
    "scaled_refine_dims",
    "select_active_region_indices",
]
