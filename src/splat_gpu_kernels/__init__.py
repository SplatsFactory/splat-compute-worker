"""Stateless Python GPU compute kernels for 3D Gaussian Splatting reconstruction, training, and refinement.

Zero HTTP, authentication, or persistent job-store logic: designed to be invoked directly
by the Rust `splat-worker` daemon or packaged as a deterministic `.pyz` zipapp for Google Colab.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
