"""Folder-based camera grouping, heterogeneous camera model extraction, and group registration stats."""

from __future__ import annotations

import posixpath
import re
import sqlite3
from pathlib import Path
from typing import Any, Sequence

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
_CAMERA_MODEL_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

# Standard COLMAP SQLite camera model enum IDs (fallback when pycolmap.CameraModelId is absent).
_COLMAP_CAMERA_MODEL_IDS: dict[str, int] = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
    "FULL_OPENCV": 6,
    "FOV": 7,
    "SIMPLE_RADIAL_FISHEYE": 8,
    "RADIAL_FISHEYE": 9,
    "THIN_PRISM_FISHEYE": 10,
    "RAD_TAN_THIN_PRISM_FISHEYE": 11,
}


def normalize_camera_model_name(raw: Any, field_name: str = "cameraModel") -> str:
    """Normalize a COLMAP camera model name (e.g. 'simple-radial' -> 'SIMPLE_RADIAL')."""
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    normalized = raw.strip().upper().replace("-", "_")
    if not normalized or not _CAMERA_MODEL_NAME_RE.match(normalized):
        raise ValueError(f"Invalid camera model name for {field_name}: {raw!r}")
    return normalized


def validate_relative_path(relative_path: str) -> str:
    """Validate and normalize a POSIX relative path against traversal attacks."""
    if not relative_path or "\x00" in relative_path:
        raise ValueError("Relative path must be a non-empty string without null bytes.")
    if relative_path.startswith("/") or relative_path.startswith("\\"):
        raise ValueError(f"Absolute path not allowed: {relative_path!r}")
    normalized = posixpath.normpath(relative_path.replace("\\", "/"))
    if normalized in (".", "..") or normalized.startswith("../") or "/../" in normalized:
        raise ValueError(f"Path traversal not allowed: {relative_path!r}")
    return normalized


def _reject_symlink_chain(base: Path, target: Path, label: str) -> None:
    if base.is_symlink():
        raise ValueError(f"Symlink path component not allowed: {label!r}")
    try:
        rel = target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path escapes trusted root directory: {label!r}") from exc
    cursor = base
    for segment in rel.parts:
        cursor = cursor / segment
        if cursor.is_symlink():
            raise ValueError(f"Symlink path component not allowed: {label!r}")


def safe_resolve_under(
    root: Path, relative_path: str, *, trusted_root: Path | None = None
) -> Path:
    """Resolve `relative_path` strictly inside `root` while rejecting any symlink component."""
    normalized = validate_relative_path(relative_path)
    if trusted_root is not None:
        _reject_symlink_chain(trusted_root, root, relative_path)
    elif root.is_symlink():
        raise ValueError(f"Symlink root directory not allowed: {root!r}")

    root_resolved = root.resolve()
    if trusted_root is not None:
        trusted_resolved = trusted_root.resolve()
        try:
            root_resolved.relative_to(trusted_resolved)
        except ValueError as exc:
            raise ValueError(f"Root directory escapes trusted root: {root!r}") from exc

    cursor = root_resolved
    for segment in normalized.split("/"):
        if not segment:
            continue
        cursor = cursor / segment
        if cursor.is_symlink():
            raise ValueError(f"Symlink path component not allowed: {relative_path!r}")
    target = cursor.resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes root directory: {relative_path!r}") from exc
    return target


def list_capture_images(images_dir: Path) -> list[str]:
    """List sorted POSIX relative image paths under `images_dir`, skipping symlinks."""
    if not images_dir.is_dir():
        return []
    root = images_dir.resolve()
    names: list[str] = []
    for p in images_dir.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        resolved = p.resolve()
        if resolved == root or root not in resolved.parents:
            continue
        names.append(resolved.relative_to(root).as_posix())
    return sorted(names)


def image_group_name(relative_path: str) -> str:
    """Return the top-level folder prefix for a capture image, or 'default' if flat."""
    normalized = relative_path.replace("\\", "/").lstrip("./")
    if "/" in normalized:
        return normalized.split("/", 1)[0]
    return "default"


def resolve_camera_grouping(cfg: dict[str, Any]) -> str:
    """Resolve effective cameraGrouping ('single' | 'auto' | 'per_folder') with legacy fallback."""
    explicit = cfg.get("cameraGrouping")
    if explicit is not None:
        return str(explicit).strip().lower()
    return "single" if bool(cfg.get("singleCamera", True)) else "auto"


def resolve_camera_models_by_group(
    cfg: dict[str, Any], image_names: Sequence[str]
) -> tuple[dict[str, str], bool]:
    """Map each image group to its normalized camera model and report whether models are heterogeneous."""
    default_model = normalize_camera_model_name(str(cfg.get("cameraModel", "SIMPLE_RADIAL")))
    raw_map = cfg.get("cameraModelsByGroup") or {}
    explicit_map = {
        str(k): normalize_camera_model_name(str(v), f"cameraModelsByGroup[{str(k)!r}]")
        for k, v in raw_map.items()
    }
    groups = sorted({image_group_name(name) for name in image_names})
    if not groups:
        group_to_model = dict(explicit_map)
    else:
        group_to_model = {g: explicit_map.get(g, default_model) for g in groups}
    is_heterogeneous = bool(explicit_map) and len(set(group_to_model.values())) > 1
    return group_to_model, is_heterogeneous


def extract_features_compat(
    pycolmap: Any,
    db_path: Any,
    image_path: Any,
    *,
    camera_mode: Any,
    camera_model: str,
    image_names: Sequence[str] | None = None,
    device: Any = None,
) -> Any:
    """Call pycolmap.extract_features across 4.x versions using `ImageReaderOptions`."""
    normalized_model = normalize_camera_model_name(str(camera_model or "OPENCV"))
    kwargs: dict[str, Any] = {}
    if image_names is not None:
        kwargs["image_names"] = list(image_names)
    if device is not None:
        kwargs["device"] = device
    return pycolmap.extract_features(
        str(db_path),
        str(image_path),
        camera_mode=camera_mode,
        reader_options=pycolmap.ImageReaderOptions(camera_model=normalized_model),
        **kwargs,
    )


def _camera_model_id_for_name(pycolmap: Any, model_name: str) -> int | None:
    enum_cls = getattr(pycolmap, "CameraModelId", None)
    if enum_cls is not None and hasattr(enum_cls, model_name):
        try:
            return int(getattr(enum_cls, model_name))
        except (TypeError, ValueError):
            pass
    return _COLMAP_CAMERA_MODEL_IDS.get(model_name)


def verify_database_camera_models(
    pycolmap: Any,
    db_path: Path,
    group_to_model: dict[str, str],
    image_names: Sequence[str],
) -> None:
    """Verify every extracted image in a COLMAP SQLite database got its group's camera ID and model."""
    if not db_path.is_file():
        return
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return
    try:
        tables = {
            row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not {"images", "cameras"} <= tables:
            return
        rows = con.execute(
            "SELECT i.name, i.camera_id, c.model FROM images i JOIN cameras c ON i.camera_id = c.camera_id"
        ).fetchall()
    finally:
        con.close()

    by_name = {str(name): (int(cam_id), int(model_id)) for name, cam_id, model_id in rows}
    group_cam_ids: dict[str, set[int]] = {}
    cam_id_to_group: dict[int, str] = {}

    for rel_name in image_names:
        group = image_group_name(rel_name)
        expected_model_name = group_to_model.get(group)
        if rel_name not in by_name:
            raise RuntimeError(
                f"Feature extraction database missing image {rel_name!r} (group {group!r})"
            )
        cam_id, actual_model_id = by_name[rel_name]
        if expected_model_name is not None:
            expected_model_id = _camera_model_id_for_name(pycolmap, expected_model_name)
            if expected_model_id is not None and actual_model_id != expected_model_id:
                raise RuntimeError(
                    f"Image {rel_name!r} (group {group!r}) got camera model ID {actual_model_id}, "
                    f"expected {expected_model_id} ({expected_model_name})"
                )
        group_cam_ids.setdefault(group, set()).add(cam_id)
        prev_group = cam_id_to_group.get(cam_id)
        if prev_group is not None and prev_group != group:
            raise RuntimeError(
                f"Camera ID {cam_id} was unexpectedly shared between groups {prev_group!r} and {group!r}"
            )
        cam_id_to_group[cam_id] = group

    for group, cam_ids in group_cam_ids.items():
        if len(cam_ids) > 1:
            raise RuntimeError(
                f"Camera group {group!r} received multiple camera IDs {sorted(cam_ids)}; expected 1"
            )


def extract_features_grouped(
    pycolmap: Any,
    db_path: Path,
    images_dir: Path,
    cfg: dict[str, Any],
    *,
    image_names: Sequence[str] | None = None,
    device: Any = None,
) -> dict[str, str]:
    """Run single, auto, homogeneous per_folder, or heterogeneous per-group feature extraction."""
    all_images = list(image_names) if image_names is not None else list_capture_images(images_dir)
    grouping = resolve_camera_grouping(cfg)
    group_to_model, is_heterogeneous = resolve_camera_models_by_group(cfg, all_images)
    default_model = normalize_camera_model_name(str(cfg.get("cameraModel", "SIMPLE_RADIAL")))

    if is_heterogeneous:
        grouped_files: dict[str, list[str]] = {}
        for rel_name in all_images:
            grouped_files.setdefault(image_group_name(rel_name), []).append(rel_name)
        for group_name in sorted(grouped_files):
            group_files = sorted(grouped_files[group_name])
            group_model = group_to_model[group_name]
            extract_features_compat(
                pycolmap,
                db_path,
                images_dir,
                camera_mode=pycolmap.CameraMode.SINGLE,
                camera_model=group_model,
                image_names=group_files,
                device=device,
            )
        verify_database_camera_models(pycolmap, db_path, group_to_model, all_images)
        return group_to_model

    if grouping == "per_folder":
        camera_mode = pycolmap.CameraMode.PER_FOLDER
    elif grouping == "single":
        camera_mode = pycolmap.CameraMode.SINGLE
    else:
        camera_mode = pycolmap.CameraMode.AUTO

    homog_model = (
        next(iter(set(group_to_model.values())))
        if cfg.get("cameraModelsByGroup") and group_to_model
        else default_model
    )
    extract_features_compat(
        pycolmap,
        db_path,
        images_dir,
        camera_mode=camera_mode,
        camera_model=homog_model,
        device=device,
    )
    return {g: homog_model for g in group_to_model}


def compute_camera_group_stats(
    model: Any,
    image_names: Sequence[str],
    group_models: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-group total and registered image counts so dropped lenses are never hidden."""
    totals: dict[str, int] = {}
    registered: dict[str, int] = {}
    observed_models: dict[str, str] = {}

    for rel_name in image_names:
        group = image_group_name(rel_name)
        totals[group] = totals.get(group, 0) + 1
        registered.setdefault(group, 0)

    images_map = getattr(model, "images", None)
    images_iter = images_map.values() if images_map is not None and hasattr(images_map, "values") else []
    cameras = getattr(model, "cameras", None)
    for img in images_iter:
        has_pose_attr = getattr(img, "has_pose", True)
        is_reg = bool(has_pose_attr()) if callable(has_pose_attr) else bool(has_pose_attr)
        if not is_reg:
            continue
        group = image_group_name(str(img.name))
        totals.setdefault(group, 0)
        registered[group] = registered.get(group, 0) + 1
        cam_id = getattr(img, "camera_id", None)
        cam = None
        if cameras is not None and cam_id is not None:
            if hasattr(cameras, "get"):
                cam = cameras.get(cam_id)
            else:
                try:
                    if cam_id in cameras:
                        cam = cameras[cam_id]
                except Exception:
                    cam = None
        if cam is not None and group not in observed_models:
            observed_models[group] = str(cam.model).split(".")[-1].upper()

    stats: list[dict[str, Any]] = []
    for group in sorted(totals):
        model_name = observed_models.get(group) or (group_models or {}).get(group)
        stats.append(
            {
                "group": group,
                "totalImages": totals[group],
                "registeredImages": registered.get(group, 0),
                "cameraModel": model_name,
            }
        )
    return stats
