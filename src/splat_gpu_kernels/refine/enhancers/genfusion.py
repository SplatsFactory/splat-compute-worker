"""Commercial/MIT GenFusion enhancer adapter."""

from __future__ import annotations

import gc
from typing import Any

from .base import RefineEnhancer


class GenFusionEnhancer(RefineEnhancer):
    """Commercial/MIT enhancer registry seam (e.g. GenFusion)."""

    model_id = "genfusion"
    license = "commercial"

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, device: str = "cuda", dtype: str = "bfloat16") -> None:
        try:
            import genfusion  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Enhancer 'genfusion' is not installed on this worker. "
                "Install the MIT GenFusion weights/package or select an installed model."
            ) from exc
        self._model = genfusion.load_enhancer(device=device, dtype=dtype)

    def enhance_view(
        self,
        rendered_image: Any,
        reference_image: Any | None = None,
        alpha_map: Any | None = None,
        *,
        mode: str = "repair_artifacts",
        strength: str = "balanced",
        prompt: str | None = None,
    ) -> Any:
        if self._model is None:
            raise RuntimeError("GenFusionEnhancer.load() must be called before enhance_view()")
        return self._model.enhance(
            rendered_image,
            reference_image=reference_image,
            alpha_map=alpha_map,
            mode=mode,
            strength=strength,
        )

    def unload(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
