"""Sparse mapping with the requested solver, and the rule for which clusters are worth returning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

# Splats Factory hides smaller clusters whenever one of at least this size exists.
MIN_CLUSTER_IMAGES = 10


def require_solver(pycolmap: Any, solver: str) -> None:
    """Fail before any GPU work when the requested solver cannot run here. Never substitute another."""
    if solver not in ("glomap", "colmap"):
        raise ValueError(f"Unknown reconstruction solver: {solver!r}")
    if solver == "glomap" and not hasattr(pycolmap, "global_mapping"):
        version = getattr(pycolmap, "__version__", "unknown")
        raise RuntimeError(
            f"GLOMAP was requested, but this machine's pycolmap ({version}) has no global mapper"
        )


def run_mapping(
    pycolmap: Any,
    db_path: Path,
    images_dir: Path,
    sparse_root: Path,
    solver: str,
    *,
    on_warning: Callable[[str], Any],
) -> Mapping[int, Any]:
    """Map with `solver`. GLOMAP needs focal lengths, so the view graph is calibrated first."""
    require_solver(pycolmap, solver)
    if solver == "colmap":
        return pycolmap.incremental_mapping(str(db_path), str(images_dir), str(sparse_root))
    calibrate = getattr(pycolmap, "calibrate_view_graph", None)
    if calibrate is None or not calibrate(str(db_path)):
        on_warning("Could not calibrate focal lengths before GLOMAP, so the solve may be less accurate")
    return pycolmap.global_mapping(str(db_path), str(images_dir), str(sparse_root))


def clusters_to_keep(maps: Mapping[int, Any]) -> list[Any]:
    """Return clusters largest first, without those under `MIN_CLUSTER_IMAGES` when a bigger one exists."""
    ordered = sorted(maps.values(), key=lambda model: model.num_reg_images(), reverse=True)
    big = [model for model in ordered if model.num_reg_images() >= MIN_CLUSTER_IMAGES]
    return big or ordered


def cluster_stats(cluster_id: int, model: Any) -> dict[str, Any]:
    """Describe one returned cluster. `id` is its folder name under `sparse/` in the bundle."""
    return {
        "id": str(cluster_id),
        "registeredImages": int(model.num_reg_images()),
        "sparsePointCount": int(model.num_points3D()),
        "meanReprojectionError": float(model.compute_mean_reprojection_error()),
    }
