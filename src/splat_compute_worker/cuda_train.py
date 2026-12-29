"""Compatibility shim aliasing `splat_gpu_kernels.train.gsplat_trainer`."""

from __future__ import annotations

import sys

from splat_gpu_kernels.train import gsplat_trainer as _gsplat_trainer
from splat_gpu_kernels.train.gsplat_trainer import prepare_training_frames, run_gsplat_training

__all__ = ["prepare_training_frames", "run_gsplat_training"]

sys.modules[__name__] = _gsplat_trainer
