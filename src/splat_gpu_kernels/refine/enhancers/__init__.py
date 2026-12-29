"""Pluggable CUDA refine enhancers registry."""

from __future__ import annotations

from .base import ENHANCER_REGISTRY, RefineEnhancer, create_enhancer, register_enhancer
from .difix import (
    DifixRefEnhancer,
    _build_builtin_difix_pipeline_class,
    _import_difix_runtime_components,
    get_difix_pipeline_class,
)
from .genfusion import GenFusionEnhancer

register_enhancer("difix_ref", DifixRefEnhancer)
register_enhancer("genfusion", GenFusionEnhancer)

__all__ = [
    "ENHANCER_REGISTRY",
    "DifixRefEnhancer",
    "GenFusionEnhancer",
    "RefineEnhancer",
    "_build_builtin_difix_pipeline_class",
    "_import_difix_runtime_components",
    "create_enhancer",
    "get_difix_pipeline_class",
    "register_enhancer",
]
