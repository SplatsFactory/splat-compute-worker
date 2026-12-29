"""Two-stage CUDA SIFT exhaustive matching and custom match-pairs matching."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .camera_groups import safe_resolve_under, validate_relative_path
from .undistort import safe_image_path


def resolve_match_pairs_file(
    submission: dict[str, Any], inputs_root: Path, images_dir: Path
) -> tuple[Path, int]:
    """Validate and resolve a declared custom match-pairs file and verify all referenced images exist."""
    cfg = submission.get("reconstructionConfig") or {}
    raw_rel = cfg.get("matchPairsPath")
    if not raw_rel:
        raise ValueError("reconstructionConfig.matchPairsPath is required for custom pairs matching")
    rel_path = validate_relative_path(str(raw_rel))

    files = submission.get("files") or []
    role_match: str | None = None
    for preferred_role in ("reconstruction", "capture"):
        if any(
            f.get("role") == preferred_role and f.get("relativePath") == rel_path
            for f in files
        ):
            role_match = preferred_role
            break
    if role_match is None:
        raise ValueError(
            f"Declared matchPairsPath {rel_path!r} not found under role 'reconstruction' or 'capture'"
        )

    role_dir = safe_resolve_under(inputs_root, role_match, trusted_root=inputs_root)
    pairs_path = safe_resolve_under(role_dir, rel_path, trusted_root=inputs_root)
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Match-pairs file missing on disk: {role_match}/{rel_path}")

    pair_count = 0
    for line_no, raw_line in enumerate(pairs_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"Invalid match-pairs entry at line {line_no} of {rel_path!r}: expected 2 image paths"
            )
        for img_name in parts:
            norm_img = validate_relative_path(img_name)
            resolved_img = safe_image_path(images_dir, norm_img)
            if resolved_img is None:
                raise ValueError(
                    f"Match-pairs entry at line {line_no} references missing image: {img_name!r}"
                )
        pair_count += 1

    if pair_count == 0:
        raise ValueError(f"Match-pairs file {rel_path!r} contains 0 image pairs")
    return pairs_path, pair_count


def run_custom_pairs_matching(
    pycolmap: Any,
    db_path: Path,
    pairs_path: Path,
    *,
    use_gpu: bool = True,
    device: Any = None,
) -> None:
    """Run COLMAP custom pair matching across pycolmap 4.x (`match_image_pairs`) and legacy (`match_pairs`)."""
    has_cuda = bool(getattr(pycolmap, "has_cuda", False)) and use_gpu
    if device is None and has_cuda and hasattr(pycolmap, "Device"):
        device = pycolmap.Device.cuda

    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device

    if hasattr(pycolmap, "match_image_pairs") and hasattr(pycolmap, "ImportedPairingOptions"):
        pairing_opts = pycolmap.ImportedPairingOptions()
        pairing_opts.match_list_path = str(pairs_path)
        pycolmap.match_image_pairs(str(db_path), pairing_options=pairing_opts, **kwargs)
        return
    if hasattr(pycolmap, "match_pairs"):
        pycolmap.match_pairs(str(db_path), str(pairs_path), **kwargs)
        return
    raise RuntimeError(
        "Custom pairs matching requires pycolmap.match_image_pairs or pycolmap.match_pairs, "
        "neither of which is available"
    )


def run_two_stage_exhaustive_matching(
    pycolmap: Any,
    db_path: Path,
    *,
    use_gpu: bool = True,
    device: Any = None,
    min_raw_matches: int = 30,
    max_ransac_trials: int = 2000,
) -> None:
    """Split GPU SIFT matching from CPU RANSAC verification to prevent CPU starvation."""
    has_cuda = bool(getattr(pycolmap, "has_cuda", False)) and use_gpu
    if device is None and has_cuda and hasattr(pycolmap, "Device"):
        device = pycolmap.Device.cuda

    if has_cuda and hasattr(pycolmap, "verify_matches") and hasattr(pycolmap, "FeatureMatchingOptions"):
        match_opts = pycolmap.FeatureMatchingOptions()
        if hasattr(match_opts, "skip_geometric_verification"):
            match_opts.skip_geometric_verification = True
        kwargs: dict[str, Any] = {"matching_options": match_opts}
        if device is not None:
            kwargs["device"] = device
        pycolmap.match_exhaustive(str(db_path), **kwargs)

        pairs_path = db_path.parent / "verified_candidate_pairs.txt"
        con = sqlite3.connect(str(db_path))
        try:
            id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            rows = con.execute("SELECT pair_id FROM matches WHERE rows >= ?", (min_raw_matches,)).fetchall()
        finally:
            con.close()

        lines: list[str] = []
        for (pair_id,) in rows:
            img2 = pair_id % 2147483647
            img1 = (pair_id - img2) // 2147483647
            n1 = id_to_name.get(img1)
            n2 = id_to_name.get(img2)
            if n1 and n2:
                lines.append(f"{n1} {n2}\n")
        pairs_path.write_text("".join(lines), encoding="utf-8")

        ver_opts = pycolmap.TwoViewGeometryOptions()
        if hasattr(ver_opts, "ransac") and hasattr(ver_opts.ransac, "max_num_trials"):
            ver_opts.ransac.max_num_trials = max_ransac_trials
        pycolmap.verify_matches(str(db_path), str(pairs_path), options=ver_opts)
        return

    if device is not None:
        pycolmap.match_exhaustive(str(db_path), device=device)
    else:
        pycolmap.match_exhaustive(str(db_path))
