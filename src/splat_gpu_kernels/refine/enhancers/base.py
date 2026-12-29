"""Pluggable single-view/reference-conditioned refine enhancer interface and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class RefineEnhancer(ABC):
    """Pluggable single-view/reference-conditioned enhancer seam for CUDA refine."""

    model_id: str = ""
    license: str = "commercial"

    @abstractmethod
    def load(self, device: str = "cuda", dtype: str = "bfloat16") -> None:
        """Load enhancer weights onto GPU for Phase B."""

    @abstractmethod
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
        """Enhance one rendered candidate view (PIL Image -> PIL Image)."""

    @abstractmethod
    def unload(self) -> None:
        """Unload weights and free GPU VRAM before Phase C."""


ENHANCER_REGISTRY: dict[str, type[RefineEnhancer]] = {}


def register_enhancer(model_id: str, cls: type[RefineEnhancer]) -> None:
    ENHANCER_REGISTRY[model_id] = cls


def create_enhancer(model_id: str) -> RefineEnhancer:
    cls = ENHANCER_REGISTRY.get(model_id)
    if cls is None:
        raise ValueError(f"No CUDA refine enhancer registered for model {model_id!r}")
    return cls()
