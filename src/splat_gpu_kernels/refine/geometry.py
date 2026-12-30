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


def _look_at_opencv_w2c(
    eye: Sequence[float], target: Sequence[float], world_up: Sequence[float] = (0.0, -1.0, 0.0)
) -> list[list[float]]:
    """Build an OpenCV worldToCamera matrix (+Z forward, +X right, +Y down) looking from eye to target."""
    fwd = [target[i] - eye[i] for i in range(3)]
    fn = math.sqrt(sum(c * c for c in fwd))
    if fn <= 1e-8:
        return [
            [1.0, 0.0, 0.0, -eye[0]],
            [0.0, 1.0, 0.0, -eye[1]],
            [0.0, 0.0, 1.0, -eye[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    z_axis = [c / fn for c in fwd]

    def _cross(u: Sequence[float], v: Sequence[float]) -> list[float]:
        return [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]

    up_vec = list(world_up)
    x_axis = _cross(z_axis, up_vec)
    xn = math.sqrt(sum(c * c for c in x_axis))
    if xn <= 1e-6:
        fallback_up = [1.0, 0.0, 0.0] if abs(z_axis[0]) < 0.9 else [0.0, 0.0, 1.0]
        x_axis = _cross(z_axis, fallback_up)
        xn = math.sqrt(sum(c * c for c in x_axis))
    x_axis = [c / xn for c in x_axis]
    y_axis = _cross(z_axis, x_axis)
    yn = math.sqrt(sum(c * c for c in y_axis))
    y_axis = [c / yn for c in y_axis]
    r = [x_axis, y_axis, z_axis]
    if _mat3_det(r) < 0:
        y_axis = [-c for c in y_axis]
        r = [x_axis, y_axis, z_axis]
    return w2c_from_rotation_and_center(r, eye)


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


def build_fill_angles_trajectories(
    source_cameras: Sequence[dict[str, Any]],
    target_cameras: Sequence[dict[str, Any]],
    rounds: Sequence[float] = (1.0 / 3.0, 2.0 / 3.0, 1.0),
) -> list[list[dict[str, Any]]]:
    """Build progressive 2-3 round arcs (33% -> 66% -> 100%) via linear center interp + SLERP."""
    if not source_cameras:
        raise ValueError("fill_angles trajectories require at least one solved source camera")
    if not target_cameras:
        raise ValueError("fill_angles trajectories require targetCameras")

    pairs: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for tgt in target_cameras:
        ref_idx = find_nearest_camera_index(tgt["worldToCamera"], source_cameras)
        pairs.append((ref_idx, source_cameras[ref_idx], tgt))

    round_lists: list[list[dict[str, Any]]] = []
    for r_idx, frac in enumerate(rounds):
        frac_clamped = min(1.0, max(0.0, float(frac)))
        round_cams: list[dict[str, Any]] = []
        for ref_idx, src, tgt in pairs:
            c_src = camera_center_from_w2c(src["worldToCamera"])
            c_tgt = camera_center_from_w2c(tgt["worldToCamera"])
            c_interp = tuple(
                (1.0 - frac_clamped) * c_src[i] + frac_clamped * c_tgt[i] for i in range(3)
            )
            q_src = matrix_to_quat_xyzw([src["worldToCamera"][i][:3] for i in range(3)])
            q_tgt = matrix_to_quat_xyzw([tgt["worldToCamera"][i][:3] for i in range(3)])
            q_interp = quat_slerp_xyzw(q_src, q_tgt, frac_clamped)
            r_interp = quat_xyzw_to_matrix(q_interp)
            w2c = w2c_from_rotation_and_center(r_interp, c_interp)
            round_cams.append(
                {
                    "id": f"{tgt['id']}_r{r_idx + 1}",
                    "targetId": tgt["id"],
                    "roundIndex": r_idx,
                    "fraction": frac_clamped,
                    "worldToCamera": w2c,
                    "width": int(tgt["width"]),
                    "height": int(tgt["height"]),
                    "fx": float(tgt["fx"]),
                    "fy": float(tgt["fy"]),
                    "cx": float(tgt["cx"]),
                    "cy": float(tgt["cy"]),
                    "nearestRefIndex": ref_idx,
                }
            )
        round_lists.append(round_cams)
    return round_lists


def build_repair_candidate_cameras(
    source_cameras: Sequence[dict[str, Any]],
    *,
    surface_constraints: Sequence[dict[str, Any]] = (),
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Build perturbed/interpolated candidate views for repair_artifacts / water_reflective / sky_outpaint."""
    if not source_cameras:
        return []

    candidates: list[dict[str, Any]] = []
    n = len(source_cameras)

    for c_idx, constraint in enumerate(surface_constraints):
        if len(candidates) >= max_candidates:
            break
        center = constraint["center"]
        hx, hz = constraint["halfExtentsXZ"]
        radius = max(1.0, math.sqrt(hx * hx + hz * hz))
        r_obb = quat_xyzw_to_matrix(constraint["rotationXYZW"])
        normal = [r_obb[0][1], r_obb[1][1], r_obb[2][1]]
        u_axis = [r_obb[0][0], r_obb[1][0], r_obb[2][0]]

        best_ref = min(
            range(n),
            key=lambda i: _vec_dist(camera_center_from_w2c(source_cameras[i]["worldToCamera"]), center),
        )
        ref_cam = source_cameras[best_ref]
        ref_center = camera_center_from_w2c(ref_cam["worldToCamera"])
        to_ref = [ref_center[i] - center[i] for i in range(3)]
        side = 1.0 if _dot(to_ref, normal) >= 0.0 else -1.0
        n_dir = [side * c for c in normal]

        for k, (elev, horiz) in enumerate(((0.45, 1.15), (0.95, 0.65), (0.35, -1.15))):
            if len(candidates) >= max_candidates:
                break
            eye = [
                center[i] + n_dir[i] * (radius * elev) + u_axis[i] * (radius * horiz)
                for i in range(3)
            ]
            w2c = _look_at_opencv_w2c(eye, center, world_up=n_dir)
            nearest = find_nearest_camera_index(w2c, source_cameras)
            candidates.append(
                {
                    "id": f"surface_{c_idx}_{k}",
                    "roundIndex": 0,
                    "fraction": 1.0,
                    "worldToCamera": w2c,
                    "width": int(ref_cam["width"]),
                    "height": int(ref_cam["height"]),
                    "fx": float(ref_cam["fx"]),
                    "fy": float(ref_cam["fy"]),
                    "cx": float(ref_cam["cx"]),
                    "cy": float(ref_cam["cy"]),
                    "nearestRefIndex": nearest,
                }
            )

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


def point_in_surface_obb(
    point: Sequence[float],
    constraint: dict[str, Any],
    meters_per_source_unit: float,
) -> tuple[bool, float]:
    """Return (inside_obb_band, signed_local_y_distance_in_source_units) for a 3D point."""
    if meters_per_source_unit <= 0.0 or not math.isfinite(meters_per_source_unit):
        raise ValueError("metersPerSourceUnit must be a finite positive float")
    center = constraint["center"]
    r_obb = quat_xyzw_to_matrix(constraint["rotationXYZW"])
    rt = _mat3_transpose(r_obb)
    rel = [point[i] - center[i] for i in range(3)]
    local = _mat3_vec(rt, rel)
    hx, hz = float(constraint["halfExtentsXZ"][0]), float(constraint["halfExtentsXZ"][1])
    half_thick = float(constraint["thicknessMeters"]) / float(meters_per_source_unit)
    inside = (
        abs(local[0]) <= hx
        and abs(local[2]) <= hz
        and abs(local[1]) <= half_thick
    )
    return inside, local[1]


def mask_points_in_surface_obb(
    points: Sequence[Sequence[float]],
    constraint: dict[str, Any],
    meters_per_source_unit: float,
) -> tuple[list[bool], list[float]]:
    """Evaluate finite-footprint OBB membership and signed plane distance for a sequence of points."""
    mask: list[bool] = []
    signed_y: list[float] = []
    for pt in points:
        inside, dist_y = point_in_surface_obb(pt, constraint, meters_per_source_unit)
        mask.append(inside)
        signed_y.append(dist_y)
    return mask, signed_y


def compute_surface_obb_plane_loss(
    means: Any,
    opacities: Any,
    surface_constraints: Sequence[dict[str, Any]],
    meters_per_source_unit: float | None,
) -> Any:
    """Compute finite-footprint OBB planar regularization loss inside ±thicknessMeters band."""
    import torch

    if not surface_constraints or not meters_per_source_unit:
        return means.new_zeros(())

    total_loss = means.new_zeros(())
    matched_constraints = 0
    alpha = torch.sigmoid(opacities).detach()

    for constraint in surface_constraints:
        center = torch.tensor(constraint["center"], dtype=means.dtype, device=means.device)
        r_obb = torch.tensor(
            quat_xyzw_to_matrix(constraint["rotationXYZW"]),
            dtype=means.dtype,
            device=means.device,
        )
        hx = float(constraint["halfExtentsXZ"][0])
        hz = float(constraint["halfExtentsXZ"][1])
        half_thick = float(constraint["thicknessMeters"]) / float(meters_per_source_unit)

        local = (means - center[None, :]) @ r_obb
        in_obb = (
            (local[:, 0].abs() <= hx)
            & (local[:, 2].abs() <= hz)
            & (local[:, 1].abs() <= half_thick)
            & (alpha >= 0.05)
        )
        if torch.any(in_obb):
            dist_y = local[in_obb, 1]
            weights = alpha[in_obb]
            total_loss = total_loss + ((dist_y * dist_y) * weights).mean()
            matched_constraints += 1

    if matched_constraints == 0:
        return means.new_zeros(())
    return total_loss / float(matched_constraints)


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


def should_use_real_view(
    global_step_index: int,
    anchor_real_view_weight: float,
    *,
    has_enhanced_views: bool = True,
) -> bool:
    """Continuous deterministic Bresenham schedule across rounds."""
    if not has_enhanced_views:
        return True
    w = min(1.0, max(0.0, float(anchor_real_view_weight)))
    if w <= 0.0:
        return False
    if w >= 1.0:
        return True
    k = max(0, int(global_step_index))
    return math.floor((k + 1) * w + 1e-12) > math.floor(k * w + 1e-12)


def select_distill_view_step(
    global_step_index: int,
    real_step_idx: int,
    enhanced_step_idx: int,
    *,
    num_real_views: int,
    num_enhanced_views: int,
    anchor_real_view_weight: float,
) -> tuple[bool, int, int, int]:
    """Select (use_real, view_index, next_real_step_idx, next_enhanced_step_idx) with independent counters."""
    use_real = should_use_real_view(
        global_step_index,
        anchor_real_view_weight,
        has_enhanced_views=(num_enhanced_views > 0),
    )
    if use_real:
        view_idx = real_step_idx % max(1, int(num_real_views))
        return True, view_idx, real_step_idx + 1, enhanced_step_idx
    view_idx = enhanced_step_idx % max(1, int(num_enhanced_views))
    return False, view_idx, real_step_idx, enhanced_step_idx + 1
