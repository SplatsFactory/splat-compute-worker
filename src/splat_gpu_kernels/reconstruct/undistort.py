"""Strict pinhole camera undistortion, COLMAP sparse model lookup, and safe tar extraction."""

from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Any, Callable

from ..events import redact_secrets


def build_undistort_camera_options(pycolmap: Any, *, max_image_size: int = 0) -> Any | None:
    """Build pycolmap.UndistortCameraOptions with ultrawide-safe guards when supported."""
    opt_cls = getattr(pycolmap, "UndistortCameraOptions", None)
    if opt_cls is None:
        return None
    opts = opt_cls()
    if hasattr(opts, "blank_pixels"):
        opts.blank_pixels = 0.0
    if hasattr(opts, "min_scale"):
        opts.min_scale = 0.2
    if hasattr(opts, "max_scale"):
        opts.max_scale = 1.0
    if hasattr(opts, "max_image_size"):
        opts.max_image_size = int(max_image_size) if max_image_size and max_image_size > 0 else -1
    if hasattr(opts, "max_cam_point_norm"):
        opts.max_cam_point_norm = 2.0
    return opts


def safe_extract_tar(tar_path: Path, dest: Path) -> None:
    """Safely extract a reconstruction tar archive, rejecting traversal, symlinks, and oversized archives."""
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()
    with tarfile.open(tar_path, "r:*") as tar:
        members = tar.getmembers()
        if len(members) > 50_000:
            raise ValueError("Reconstruction archive exceeds maximum member count")
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported tar entry type: {member.name!r}")
            target = (dest_root / member.name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Unsafe tar path escapes destination: {member.name!r}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest_root, filter="data")
        else:
            tar.extractall(dest_root, members=members)


def safe_image_path(root: Path, rel_name: str) -> Path | None:
    """Resolve a COLMAP image name strictly under `root`, returning None if absent."""
    resolved_root = root.resolve()
    candidate = (resolved_root / rel_name).resolve()
    if candidate == resolved_root or resolved_root not in candidate.parents:
        raise ValueError(f"COLMAP image path escapes capture root: {rel_name!r}")
    return candidate if candidate.is_file() else None


def locate_sparse_model(recon_dir: Path) -> Path:
    """Locate a COLMAP sparse model under `recon_dir`, safely extracting any `.tar` bundles first.

    A bundle numbers its clusters largest first, so the first folder by name is the largest cluster.
    """
    for tar_path in recon_dir.rglob("*.tar"):
        safe_extract_tar(tar_path, recon_dir / "_extracted")
    for marker in ("cameras.bin", "cameras.txt"):
        found = min(recon_dir.rglob(marker), default=None)
        if found is not None:
            return found.parent
    raise FileNotFoundError(f"No COLMAP sparse model found under {recon_dir}")


def is_pinhole_camera(cam: Any) -> bool:
    """Return True iff `cam.model` is already a distortion-free PINHOLE or SIMPLE_PINHOLE model."""
    model_name = str(cam.model).split(".")[-1].upper()
    return model_name in ("PINHOLE", "SIMPLE_PINHOLE")


def undistort_colmap_to_pinhole(
    pycolmap: Any,
    sparse_dir: Path,
    images_dir: Path,
    undistort_dir: Path,
    *,
    max_image_size: int = 0,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[Any, Path]:
    """Load COLMAP sparse model and undistort radial/opencv cameras to PINHOLE, failing clearly if impossible."""
    model = pycolmap.Reconstruction(str(sparse_dir))
    for img in model.images.values():
        safe_image_path(images_dir, img.name)

    distorted = sorted({str(c.model) for c in model.cameras.values() if not is_pinhole_camera(c)})
    if not distorted:
        return model, images_dir

    if not hasattr(pycolmap, "undistort_images"):
        raise RuntimeError(
            f"PINHOLE cameras are required, but reconstruction uses distorted model(s) {distorted} "
            "and pycolmap.undistort_images is unavailable"
        )

    undistort_dir.mkdir(parents=True, exist_ok=True)
    undistort_kwargs: dict[str, Any] = {}
    undistort_opts = build_undistort_camera_options(pycolmap, max_image_size=max_image_size)
    if undistort_opts is not None:
        undistort_kwargs["undistort_options"] = undistort_opts
    try:
        pycolmap.undistort_images(str(undistort_dir), str(sparse_dir), str(images_dir), **undistort_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Camera undistortion failed for distorted model(s) {distorted}: {redact_secrets(str(exc))}"
        ) from exc

    und_cam = next(undistort_dir.rglob("cameras.bin"), None) or next(
        undistort_dir.rglob("cameras.txt"), None
    )
    und_images_dir = undistort_dir / "images"
    if und_cam is None or not und_images_dir.is_dir():
        raise RuntimeError(
            f"Camera undistortion for {distorted} did not produce a PINHOLE reconstruction and undistorted images"
        )
    und_model = pycolmap.Reconstruction(str(und_cam.parent))
    if und_model.num_reg_images() <= 0:
        raise RuntimeError(f"Camera undistortion for {distorted} produced 0 registered images")
    remaining = sorted(
        {str(c.model) for c in und_model.cameras.values() if not is_pinhole_camera(c)}
    )
    if remaining:
        raise RuntimeError(f"Camera undistortion left non-pinhole camera model(s): {remaining}")
    if callable(on_progress):
        on_progress(f"Undistorted cameras ({', '.join(distorted)}) to PINHOLE")
    return und_model, und_images_dir


def camera_intrinsics(
    cam: Any,
    width: int,
    height: int,
    *,
    strict_pinhole: bool = False,
) -> tuple[float, float, float, float]:
    """Extract `(fx, fy, cx, cy)` from a COLMAP camera, optionally enforcing PINHOLE-only."""
    p = list(cam.params)
    model_name = str(cam.model).split(".")[-1].upper()
    if strict_pinhole and model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(
            f"Distorted camera model {cam.model!r} must be undistorted to PINHOLE before rasterization"
        )
    if model_name == "SIMPLE_PINHOLE" or (
        not strict_pinhole and ("SIMPLE_RADIAL" in model_name or "RADIAL" in model_name)
    ):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    if len(p) >= 4:
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    return float(max(width, height)), float(max(width, height)), width / 2.0, height / 2.0
