"""Sparse mapping with the requested solver, and the rule for which clusters are worth returning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

# Splats Factory hides smaller clusters whenever one of at least this size exists.
MIN_CLUSTER_IMAGES = 10

# COLMAP's incremental mapper places a photo only with this many matched points. GLOMAP has no such rule.
MIN_FRAME_POINTS = 30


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
    maps = pycolmap.global_mapping(str(db_path), str(images_dir), str(sparse_root))
    dropped = sum(drop_unplaced_frames(model) for model in maps.values())
    if dropped:
        on_warning(f"Left out {dropped} image{'' if dropped == 1 else 's'} that GLOMAP placed almost without matches")
    return {index: model for index, model in maps.items() if model.num_reg_images() > 0}


def drop_unplaced_frames(model: Any) -> int:
    """Remove photos whose position almost no points support, and return how many were removed.

    GLOMAP can keep such a photo hundreds of kilometres from the scene, which ruins its scale.
    Photos taken together by one camera rig share a frame, so their points count together.
    """
    points: dict[int, int] = {}
    images: dict[int, int] = {}
    for image in model.images.values():
        if image.has_pose:
            points[image.frame_id] = points.get(image.frame_id, 0) + image.num_points3D
            images[image.frame_id] = images.get(image.frame_id, 0) + 1
    weak = [frame_id for frame_id, count in points.items() if count < MIN_FRAME_POINTS]
    for frame_id in weak:
        model.deregister_frame(frame_id)
    return sum(images[frame_id] for frame_id in weak)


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
