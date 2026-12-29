"""Refine model descriptors, env opt-in parsing, HF revision resolution, and runtime probes."""

from __future__ import annotations

import os
from typing import Any, Sequence

SH_C0 = 0.28209479177387814

VALID_REFINE_MODES = frozenset(
    {"repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"}
)
VALID_REFINE_STRENGTHS = frozenset({"conservative", "balanced", "aggressive"})
VALID_COORDINATE_SPACES = frozenset({"parent-ply-v1"})
VALID_SURFACE_KINDS = frozenset({"water", "glass"})

DEFAULT_MAX_SPLAT_FILE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DIFIX_REF_HF_REVISION = "d4830559772a5795c9d136302c5b197d6418d3fb"

# Canonical refine model descriptors. Workers only advertise models that are enabled/installed.
REFINE_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "difix_ref": {
        "id": "difix_ref",
        "modes": ["repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"],
        "license": "non-commercial",
        "requiresReferenceFrames": True,
        "requiresReconstruction": True,
    },
    "genfusion": {
        "id": "genfusion",
        "modes": ["repair_artifacts", "water_reflective", "fill_angles"],
        "license": "commercial",
        "requiresReferenceFrames": True,
        "requiresReconstruction": True,
    },
    "mock": {
        "id": "mock",
        "modes": ["repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"],
        "license": "commercial",
        "requiresReferenceFrames": False,
        "requiresReconstruction": False,
    },
}


def get_refine_model_descriptor(model_id: str) -> dict[str, Any] | None:
    desc = REFINE_MODEL_REGISTRY.get(model_id)
    if desc is None:
        return None
    return {
        "id": desc["id"],
        "modes": list(desc["modes"]),
        "license": desc["license"],
        "requiresReferenceFrames": bool(desc["requiresReferenceFrames"]),
        "requiresReconstruction": bool(desc["requiresReconstruction"]),
    }


def descriptors_for_models(model_ids: Sequence[str]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mid in model_ids:
        if mid in seen:
            continue
        desc = get_refine_model_descriptor(mid)
        if desc is not None:
            seen.add(mid)
            result.append(desc)
    return result


def parse_env_refine_models() -> list[str]:
    """Read operator opt-in refine models from environment variables."""
    models: list[str] = []
    raw = (os.environ.get("SPLAT_REFINE_MODELS") or "").strip()
    if raw:
        for item in raw.split(","):
            name = item.strip()
            if name in REFINE_MODEL_REGISTRY and name != "mock" and name not in models:
                models.append(name)
    if (os.environ.get("SPLAT_ENABLE_DIFIX_REF") or "").strip().lower() in ("1", "true", "yes"):
        if "difix_ref" not in models:
            models.append("difix_ref")
    if (os.environ.get("SPLAT_ENABLE_GENFUSION") or "").strip().lower() in ("1", "true", "yes"):
        if "genfusion" not in models:
            models.append("genfusion")
    return models


def resolve_difix_ref_revision(explicit: str | None = None) -> str:
    """Resolve pinned Hugging Face commit revision for `nvidia/difix_ref`."""
    raw = explicit if explicit is not None else os.environ.get("SPLAT_DIFIX_REF_REVISION")
    cleaned = (raw or "").strip()
    return cleaned or DIFIX_REF_HF_REVISION


def is_cuda_enhancer_installed(model_id: str) -> bool:
    """Return True if an implemented adapter and its full runtime CUDA dependencies are available."""
    from .enhancers import ENHANCER_REGISTRY
    from .enhancers.difix import _import_difix_runtime_components, get_difix_pipeline_class

    if model_id not in ENHANCER_REGISTRY:
        return False
    if model_id == "difix_ref":
        try:
            import gsplat
            import torch

            if not (hasattr(gsplat, "rasterization") and torch.cuda.is_available()):
                return False
            _import_difix_runtime_components()
            pipeline_cls = get_difix_pipeline_class()
            if not (
                isinstance(pipeline_cls, type)
                and pipeline_cls.__name__ == "DifixPipeline"
                and callable(getattr(pipeline_cls, "from_pretrained", None))
                and callable(getattr(pipeline_cls, "__call__", None))
            ):
                return False

            class _ProbeConfig:
                def __init__(self, **kw: Any) -> None:
                    self.__dict__.update(kw)

            class _ProbeComponent:
                __module__ = "splat_gpu_kernels.refine.enhancers.difix"

                def __init__(self, **cfg: Any) -> None:
                    self.config = _ProbeConfig(**cfg)

            dummy_vae = _ProbeComponent(block_out_channels=(128, 256, 512, 512))
            dummy_sched = _ProbeComponent(steps_offset=1, clip_sample=False)
            dummy_unet = _ProbeComponent(sample_size=64)
            probe = pipeline_cls(
                vae=dummy_vae,
                text_encoder=_ProbeComponent(),
                tokenizer=_ProbeComponent(),
                unet=dummy_unet,
                scheduler=dummy_sched,
                safety_checker=None,
                feature_extractor=None,
                image_encoder=None,
                requires_safety_checker=False,
            )
            return callable(probe)
        except Exception:
            return False
    if model_id == "genfusion":
        try:
            import genfusion  # noqa: F401
            import gsplat
            import torch

            return bool(
                hasattr(genfusion, "load_enhancer")
                and hasattr(gsplat, "rasterization")
                and torch.cuda.is_available()
            )
        except Exception:
            return False
    return False
