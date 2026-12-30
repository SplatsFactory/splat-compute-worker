"""Pure-math geometry: quaternions, SLERP, rigid OpenCV poses, trajectories, OBB constraints, and scheduling."""

from __future__ import annotations

import math
from typing import Any, Sequence


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat3_det(r: Sequence[Sequence[float]]) -> float:
    return (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )


def _mat3_transpose(r: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[r[j][i] for j in range(3)] for i in range(3)]


def _mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat3_vec(r: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(r[i][j] * v[j] for j in range(3)) for i in range(3)]


def normalize_quat_xyzw(q: Sequence[float]) -> tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if not math.isfinite(n) or n <= 1e-12:
        raise ValueError("Quaternion has zero or non-finite norm")
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_xyzw_to_matrix(q: Sequence[float]) -> list[list[float]]:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix."""
    x, y, z, w = normalize_quat_xyzw(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def matrix_to_quat_xyzw(r: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to unit quaternion (x, y, z, w) via Shepperd's method."""
    m00, m01, m02 = r[0][0], r[0][1], r[0][2]
    m10, m11, m12 = r[1][0], r[1][1], r[1][2]
    m20, m21, m22 = r[2][0], r[2][1], r[2][2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return normalize_quat_xyzw((x, y, z, w))


def quat_slerp_xyzw(
    q0: Sequence[float], q1: Sequence[float], t: float
) -> tuple[float, float, float, float]:
    """Shortest-arc spherical linear interpolation between two (x, y, z, w) quaternions."""
    a = normalize_quat_xyzw(q0)
    b = normalize_quat_xyzw(q1)
    dot = _dot(a, b)
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        res = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
        return normalize_quat_xyzw(res)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return normalize_quat_xyzw(tuple(s0 * a[i] + s1 * b[i] for i in range(4)))


def validate_rigid_w2c_matrix(
    raw: Any, *, ortho_tol: float = 1e-3, bottom_tol: float = 1e-5
) -> list[list[float]]:
    """Validate a row-major 4x4 rigid OpenCV worldToCamera matrix (nested 4x4 or flat 16)."""
    if not isinstance(raw, (list, tuple)):
        raise ValueError("worldToCamera must be a 4x4 list or 16-element flat list")
    if len(raw) == 16 and not isinstance(raw[0], (list, tuple)):
        rows_raw = [raw[i * 4 : (i + 1) * 4] for i in range(4)]
    elif len(raw) == 4 and all(isinstance(r, (list, tuple)) and len(r) == 4 for r in raw):
        rows_raw = list(raw)
    else:
        raise ValueError("worldToCamera must have shape 4x4 (or 16 flat floats)")

    mat: list[list[float]] = []
    for row in rows_raw:
        parsed_row: list[float] = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError("worldToCamera elements must be finite numbers")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError("worldToCamera elements must be finite numbers")
            parsed_row.append(fval)
        mat.append(parsed_row)

    expected_bottom = (0.0, 0.0, 0.0, 1.0)
    for j in range(4):
        if abs(mat[3][j] - expected_bottom[j]) > bottom_tol:
            raise ValueError(f"worldToCamera bottom row must be [0, 0, 0, 1], got {mat[3]}")

    r = [mat[i][:3] for i in range(3)]
    rtr = _mat3_mul(_mat3_transpose(r), r)
    for i in range(3):
        for j in range(3):
            target = 1.0 if i == j else 0.0
            if abs(rtr[i][j] - target) > ortho_tol:
                raise ValueError("worldToCamera upper-left 3x3 rotation is not orthonormal")

    det = _mat3_det(r)
    if abs(det - 1.0) > ortho_tol:
        raise ValueError(
            f"worldToCamera upper-left 3x3 must be a proper rotation (det=+1), got det={det:.6f}"
        )

    return mat


def camera_center_from_w2c(w2c: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Return camera world position C = -R^T t from OpenCV worldToCamera matrix."""
    r = [w2c[i][:3] for i in range(3)]
    t = [w2c[0][3], w2c[1][3], w2c[2][3]]
    rt = _mat3_transpose(r)
    neg_c = _mat3_vec(rt, t)
    return (-neg_c[0], -neg_c[1], -neg_c[2])


def w2c_from_rotation_and_center(
    r: Sequence[Sequence[float]], center: Sequence[float]
) -> list[list[float]]:
    """Build rigid 4x4 OpenCV worldToCamera matrix from rotation R and world center C."""
    rc = _mat3_vec(r, center)
    return [
        [r[0][0], r[0][1], r[0][2], -rc[0]],
        [r[1][0], r[1][1], r[1][2], -rc[1]],
        [r[2][0], r[2][1], r[2][2], -rc[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _vec_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def find_nearest_camera_index(
    target_w2c: Sequence[Sequence[float]],
    source_cameras: Sequence[dict[str, Any]],
) -> int:
    """Find index of nearest source camera by center distance with forward-direction tie-break."""
    if not source_cameras:
        raise ValueError("source_cameras must be non-empty")
    tc = camera_center_from_w2c(target_w2c)
    t_fwd = target_w2c[2][:3]

    best_idx = 0
    best_score = float("inf")
    for idx, cam in enumerate(source_cameras):
        sc = camera_center_from_w2c(cam["worldToCamera"])
        dist = _vec_dist(tc, sc)
        s_fwd = cam["worldToCamera"][2][:3]
        cos_ang = min(1.0, max(-1.0, _dot(t_fwd, s_fwd)))
        score = dist + 0.05 * (1.0 - cos_ang)
        if score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def build_repair_candidate_cameras(
    source_cameras: Sequence[dict[str, Any]],
    *,
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Build perturbed/interpolated candidate views for a repair of the whole splat."""
    if not source_cameras:
        return []

    candidates: list[dict[str, Any]] = []
    n = len(source_cameras)

    remaining = max(0, max_candidates - len(candidates))
    if remaining > 0 and n >= 2:
        stride = max(1, (n - 1) // remaining)
        for i in range(0, n - 1, stride):
            if len(candidates) >= max_candidates:
                break
            a = source_cameras[i]
            b = source_cameras[min(n - 1, i + 1)]
            ca = camera_center_from_w2c(a["worldToCamera"])
            cb = camera_center_from_w2c(b["worldToCamera"])
            c_mid = tuple(0.5 * (ca[j] + cb[j]) for j in range(3))
            qa = matrix_to_quat_xyzw([a["worldToCamera"][j][:3] for j in range(3)])
            qb = matrix_to_quat_xyzw([b["worldToCamera"][j][:3] for j in range(3)])
            r_mid = quat_xyzw_to_matrix(quat_slerp_xyzw(qa, qb, 0.5))
            w2c = w2c_from_rotation_and_center(r_mid, c_mid)
            candidates.append(
                {
                    "id": f"interp_{i:04d}",
                    "roundIndex": 0,
                    "fraction": 0.5,
                    "worldToCamera": w2c,
                    "width": int(a["width"]),
                    "height": int(a["height"]),
                    "fx": float(a["fx"]),
                    "fy": float(a["fy"]),
                    "cx": float(a["cx"]),
                    "cy": float(a["cy"]),
                    "nearestRefIndex": i,
                }
            )
    elif remaining > 0 and n == 1:
        a = source_cameras[0]
        candidates.append(
            {
                "id": "interp_0000",
                "roundIndex": 0,
                "fraction": 0.0,
                "worldToCamera": [list(row) for row in a["worldToCamera"]],
                "width": int(a["width"]),
                "height": int(a["height"]),
                "fx": float(a["fx"]),
                "fy": float(a["fy"]),
                "cx": float(a["cx"]),
                "cy": float(a["cy"]),
                "nearestRefIndex": 0,
            }
        )

    return candidates


def build_brush_cameras(
    brushed: Sequence[dict[str, Any]],
    region: Sequence[dict[str, Any]],
    source_cameras: Sequence[dict[str, Any]],
    *,
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Views of a brushed region: where it was brushed from, on the way to the nearest photo, and to its sides."""
    total = sum(ball["radius"] ** 3 for ball in region)
    middle = [sum(b["center"][i] * b["radius"] ** 3 for b in region) / total for i in range(3)]
    candidates: list[dict[str, Any]] = []

    def add(name: str, w2c: list[list[float]], lens: dict[str, Any], is_brushed: bool) -> None:
        candidates.append(
            {
                "id": name,
                "worldToCamera": w2c,
                "width": int(lens["width"]),
                "height": int(lens["height"]),
                **{k: float(lens[k]) for k in ("fx", "fy", "cx", "cy")},
                "nearestRefIndex": find_nearest_camera_index(w2c, source_cameras),
                "isBrushed": is_brushed,
            }
        )

    for lens in brushed:
        add(lens["id"], [list(row) for row in lens["worldToCamera"]], lens, True)
    # The person's own views come first, so each one gets some more around it while there is room.
    moves = [("near", 0.33), ("side", 8.0), ("side", -8.0), ("near", 0.66), ("up", 6.0), ("side", 16.0), ("side", -16.0)]
    for kind, amount in moves:
        for lens in brushed:
            if len(candidates) >= max_candidates:
                return candidates
            w2c = lens["worldToCamera"]
            if kind == "near":
                photo = source_cameras[find_nearest_camera_index(w2c, source_cameras)]["worldToCamera"]
                a, b = (camera_center_from_w2c(m) for m in (w2c, photo))
                qa, qb = (matrix_to_quat_xyzw([m[j][:3] for j in range(3)]) for m in (w2c, photo))
                turned = quat_xyzw_to_matrix(quat_slerp_xyzw(qa, qb, amount))
                moved = w2c_from_rotation_and_center(turned, tuple(a[j] + (b[j] - a[j]) * amount for j in range(3)))
            else:
                # Turn the camera around the middle of the region.
                axis = w2c[1][:3] if kind == "side" else w2c[0][:3]
                half = math.radians(amount) / 2
                turn = quat_xyzw_to_matrix([*(c * math.sin(half) for c in axis), math.cos(half)])
                eye = camera_center_from_w2c(w2c)
                around = _mat3_vec(turn, [eye[j] - middle[j] for j in range(3)])
                turned = _mat3_mul([w2c[j][:3] for j in range(3)], _mat3_transpose(turn))
                moved = w2c_from_rotation_and_center(turned, tuple(middle[j] + around[j] for j in range(3)))
            add(f"{lens['id']}_{kind}_{amount:g}", moved, lens, False)
    return candidates


def cameras_seeing_region(
    region: Sequence[dict[str, Any]], cameras: Sequence[dict[str, Any]], *, limit: int = 80
) -> list[dict[str, Any]]:
    """The cameras that have most of the region in view, the best first."""
    balls = region[:: max(1, len(region) // 200)]

    def share(cam: dict[str, Any]) -> int:
        count = 0
        for ball in balls:
            at = [*ball["center"], 1.0]
            x, y, z = (sum(row[i] * at[i] for i in range(4)) for row in cam["worldToCamera"][:3])
            if z > 0 and 0 <= cam["fx"] * x / z + cam["cx"] < cam["width"] and 0 <= cam["fy"] * y / z + cam["cy"] < cam["height"]:
                count += 1
        return count

    ranked = sorted(((share(cam), -i) for i, cam in enumerate(cameras)), reverse=True)
    return [cameras[-i] for n, i in ranked[:limit] if n > 0]


def compute_alpha_void_fraction(
    alpha_values: Sequence[float], *, alpha_threshold: float = 0.5
) -> float:
    """Detect missing geometry strictly from accumulated alpha < threshold (never black RGB)."""
    if not alpha_values:
        return 0.0
    void_count = sum(1 for a in alpha_values if float(a) < alpha_threshold)
    return void_count / len(alpha_values)


def split_holdout_indices(num_frames: int, holdout_stride: int = 8) -> tuple[list[int], list[int]]:
    """Deterministically split frame indices into (train_indices, holdout_indices)."""
    if num_frames <= 0:
        return [], []
    if num_frames < holdout_stride:
        return list(range(num_frames)), []
    holdout = [i for i in range(num_frames) if i % holdout_stride == 0]
    train = [i for i in range(num_frames) if i % holdout_stride != 0]
    if not train:
        return list(range(num_frames)), []
    return train, holdout
