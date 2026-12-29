"""Bounded binary little-endian 3DGS PLY validation, header tagging, and direct tensor I/O."""

from __future__ import annotations

import array
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

MAX_PLY_HEADER_BYTES = 64 * 1024  # 64 KiB
MAX_PLY_VERTICES = 50_000_000
PLY_VALIDATE_CHUNK_VERTICES = 65_536

_PLY_FLOAT32_TYPES: dict[str, tuple[str, int, bool]] = {
    "float": ("f", 4, True),
    "float32": ("f", 4, True),
}
_SH_REST_COUNT_TO_DEGREE: dict[int, int] = {0: 0, 9: 1, 24: 2, 45: 3}
_F_REST_NAME_RE = re.compile(r"^f_rest_(0|[1-9][0-9]*)$")

REQUIRED_3DGS_PROPERTIES = frozenset(
    {
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    }
)


@dataclass(frozen=True)
class PlyElementSpec:
    name: str
    count: int
    properties: tuple[tuple[str, str, int, bool], ...]  # (name, struct_char, size, is_float)
    stride: int


@dataclass(frozen=True)
class PlyHeaderInfo:
    header_bytes: int
    vertex_count: int
    vertex_stride: int
    vertex_properties: tuple[tuple[str, str, int, bool], ...]
    elements: tuple[PlyElementSpec, ...]
    sh_degree: int


def parse_ply_header(
    path: Path,
    *,
    max_header_bytes: int = MAX_PLY_HEADER_BYTES,
    max_vertices: int = MAX_PLY_VERTICES,
) -> PlyHeaderInfo:
    """Parse and validate a bounded binary little-endian 3DGS PLY header."""
    with path.open("rb") as handle:
        head = handle.read(max_header_bytes + 1)

    end_token = b"end_header\n"
    crlf_token = b"end_header\r\n"
    idx_lf = head.find(end_token)
    idx_crlf = head.find(crlf_token)
    if idx_lf != -1 and (idx_crlf == -1 or idx_lf < idx_crlf):
        header_end = idx_lf + len(end_token)
    elif idx_crlf != -1:
        header_end = idx_crlf + len(crlf_token)
    else:
        raise ValueError(
            f"PLY header missing 'end_header' within {max_header_bytes} bytes"
        )

    if header_end > max_header_bytes:
        raise ValueError(f"PLY header exceeds maximum size of {max_header_bytes} bytes")

    try:
        header_text = head[:header_end].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("PLY header must be valid ASCII") from exc

    lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]
    if not lines or lines[0] != "ply":
        raise ValueError("Invalid PLY header: missing 'ply' magic line")

    fmt_seen: str | None = None
    elements: list[PlyElementSpec] = []
    cur_name: str | None = None
    cur_count = 0
    cur_props: list[tuple[str, str, int, bool]] = []
    cur_prop_names: set[str] = set()

    def _flush_element() -> None:
        nonlocal cur_name, cur_count, cur_props, cur_prop_names
        if cur_name is not None:
            stride = sum(p[2] for p in cur_props)
            elements.append(PlyElementSpec(cur_name, cur_count, tuple(cur_props), stride))
            cur_name = None
            cur_count = 0
            cur_props = []
            cur_prop_names = set()

    for line in lines[1:]:
        if line == "end_header":
            break
        if line.startswith("comment ") or line == "comment" or line.startswith("obj_info "):
            continue
        tokens = line.split()
        if not tokens:
            continue
        kw = tokens[0]
        if kw == "format":
            if fmt_seen is not None:
                raise ValueError("Duplicate format line in PLY header")
            if len(tokens) != 3 or tokens[1] != "binary_little_endian" or tokens[2] != "1.0":
                raise ValueError(
                    f"Unsupported PLY format {line!r}; expected 'format binary_little_endian 1.0'"
                )
            fmt_seen = line
        elif kw == "element":
            _flush_element()
            if len(tokens) != 3:
                raise ValueError(f"Malformed PLY element line: {line!r}")
            ename = tokens[1]
            if ename != "vertex":
                raise ValueError(
                    f"Unsupported PLY element {ename!r}; only a single 'element vertex' is supported"
                )
            if elements:
                raise ValueError("Multiple PLY elements are not supported; expected single 'element vertex'")
            try:
                ecount = int(tokens[2])
            except ValueError as exc:
                raise ValueError(f"Invalid PLY element count in {line!r}") from exc
            if ecount < 0:
                raise ValueError(f"Negative PLY element count in {line!r}")
            cur_name = ename
            cur_count = ecount
            cur_props = []
            cur_prop_names = set()
        elif kw == "property":
            if cur_name is None:
                raise ValueError(f"PLY property declared before element: {line!r}")
            if len(tokens) >= 2 and tokens[1] == "list":
                raise ValueError(
                    f"List properties are not supported in binary 3DGS PLY ({line!r})"
                )
            if len(tokens) != 3:
                raise ValueError(f"Malformed PLY property line: {line!r}")
            ptype, pname = tokens[1], tokens[2]
            if pname in cur_prop_names:
                raise ValueError(f"Duplicate PLY property name {pname!r} in element {cur_name!r}")
            spec = _PLY_FLOAT32_TYPES.get(ptype)
            if spec is None:
                raise ValueError(
                    f"Unsupported PLY vertex property type {ptype!r} for {pname!r}; only float/float32 is supported"
                )
            cur_prop_names.add(pname)
            cur_props.append((pname, spec[0], spec[1], spec[2]))
        else:
            raise ValueError(f"Unsupported PLY header directive: {line!r}")

    _flush_element()

    if fmt_seen is None:
        raise ValueError("PLY header missing format declaration")

    if len(elements) != 1 or elements[0].name != "vertex":
        raise ValueError("PLY header must contain exactly one 'element vertex'")

    vertex_elem = elements[0]
    if vertex_elem.count <= 0:
        raise ValueError("PLY vertex count must be > 0")
    if vertex_elem.count > max_vertices:
        raise ValueError(f"PLY vertex count {vertex_elem.count} exceeds limit {max_vertices}")

    prop_map = {p[0]: p for p in vertex_elem.properties}
    missing = sorted(REQUIRED_3DGS_PROPERTIES - set(prop_map.keys()))
    if missing:
        raise ValueError(f"PLY missing required 3DGS vertex properties: {', '.join(missing)}")

    rest_names = [name for name in prop_map if name.startswith("f_rest_")]
    rest_indices: list[int] = []
    for name in rest_names:
        m = _F_REST_NAME_RE.match(name)
        if m is None:
            raise ValueError(f"Malformed SH rest property name {name!r}; expected canonical f_rest_<index>")
        rest_indices.append(int(m.group(1)))

    rest_count = len(rest_indices)
    if rest_count not in _SH_REST_COUNT_TO_DEGREE:
        raise ValueError(
            f"Unsupported f_rest_* count {rest_count}; expected one of {sorted(_SH_REST_COUNT_TO_DEGREE)}"
        )
    if rest_count > 0 and set(rest_indices) != set(range(rest_count)):
        raise ValueError(
            f"Non-contiguous f_rest_* indices; expected exact range 0..{rest_count - 1}"
        )
    sh_degree = _SH_REST_COUNT_TO_DEGREE[rest_count]

    return PlyHeaderInfo(
        header_bytes=header_end,
        vertex_count=vertex_elem.count,
        vertex_stride=vertex_elem.stride,
        vertex_properties=vertex_elem.properties,
        elements=tuple(elements),
        sh_degree=sh_degree,
    )


def _check_float32_buffer_finite(buf: bytes) -> bool:
    """Verify every little-endian float32 value in `buf` is finite (fast NumPy or stdlib array)."""
    try:
        import numpy as np

        return bool(np.isfinite(np.frombuffer(buf, dtype="<f4")).all())
    except ImportError:
        floats = array.array("f")
        floats.frombytes(buf)
        if sys.byteorder != "little":
            floats.byteswap()
        return all(map(math.isfinite, floats))


def validate_splat_ply_file(
    path: Path,
    *,
    max_header_bytes: int = MAX_PLY_HEADER_BYTES,
    max_vertices: int = MAX_PLY_VERTICES,
    chunk_vertices: int = PLY_VALIDATE_CHUNK_VERTICES,
) -> PlyHeaderInfo:
    """Validate binary little-endian float32 3DGS PLY header, exact size, and 100% of vertex floats."""
    info = parse_ply_header(
        path, max_header_bytes=max_header_bytes, max_vertices=max_vertices
    )
    actual_size = path.stat().st_size
    expected_size = info.header_bytes + info.vertex_count * info.vertex_stride
    if actual_size != expected_size:
        raise ValueError(
            f"PLY byte size mismatch: expected {expected_size} bytes from header, got {actual_size}"
        )

    n = info.vertex_count
    stride = info.vertex_stride
    batch_rows = max(1, int(chunk_vertices))

    with path.open("rb") as handle:
        handle.seek(info.header_bytes)
        remaining = n
        while remaining > 0:
            take = min(batch_rows, remaining)
            expected_chunk = take * stride
            buf = handle.read(expected_chunk)
            if len(buf) != expected_chunk:
                raise ValueError("Unexpected EOF while reading PLY vertex records")
            if not _check_float32_buffer_finite(buf):
                raise ValueError("PLY contains non-finite (NaN/Inf) splat attribute")
            remaining -= take

    return info


def tag_ply_copy(src_path: Path, dst_path: Path, comments: Sequence[str]) -> PlyHeaderInfo:
    """Copy a binary 3DGS PLY while inserting ASCII comment lines into the header."""
    info = parse_ply_header(src_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")

    with src_path.open("rb") as src:
        raw_header = src.read(info.header_bytes).decode("ascii")
        lines = raw_header.splitlines()
        out_lines: list[str] = []
        inserted = False
        for line in lines:
            out_lines.append(line)
            if not inserted and line.startswith("format "):
                for c in comments:
                    sanitized = " ".join(str(c).splitlines()).strip()
                    if sanitized:
                        out_lines.append(f"comment {sanitized}")
                inserted = True
        new_header = ("\n".join(out_lines) + "\n").encode("ascii")

        with tmp_path.open("wb") as dst:
            dst.write(new_header)
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)

    tmp_path.replace(dst_path)
    return parse_ply_header(dst_path)


def load_ply_to_gsplat_params(
    ply_path: Path, *, device: str = "cpu"
) -> tuple[dict[str, Any], int]:
    """Load binary little-endian 3DGS PLY directly into torch tensors without touching world space."""
    import numpy as np
    import torch

    info = validate_splat_ply_file(ply_path)
    dtype_fields: list[tuple[str, str]] = []
    np_map = {
        "b": "<i1",
        "B": "<u1",
        "h": "<i2",
        "H": "<u2",
        "i": "<i4",
        "I": "<u4",
        "f": "<f4",
        "d": "<f8",
    }
    for pname, schar, _, _ in info.vertex_properties:
        dtype_fields.append((pname, np_map[schar]))
    v_dtype = np.dtype(dtype_fields)

    vertex_offset = info.header_bytes
    for elem in info.elements:
        if elem.name == "vertex":
            break
        vertex_offset += elem.count * elem.stride

    with ply_path.open("rb") as handle:
        handle.seek(vertex_offset)
        raw = np.fromfile(handle, dtype=v_dtype, count=info.vertex_count)

    n = info.vertex_count
    means = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)
    scales = np.stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]], axis=1).astype(np.float32)
    quats = np.stack([raw["rot_0"], raw["rot_1"], raw["rot_2"], raw["rot_3"]], axis=1).astype(np.float32)
    opacities = raw["opacity"].astype(np.float32).reshape(n)
    sh0 = np.stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]], axis=1).astype(np.float32).reshape(n, 1, 3)

    sh_rest_cols = [name for name, _, _, _ in info.vertex_properties if name.startswith("f_rest_")]
    expected_rest = 3 * ((info.sh_degree + 1) ** 2 - 1)
    if expected_rest > 0 and len(sh_rest_cols) >= expected_rest:
        rest_sorted = sorted(sh_rest_cols, key=lambda s: int(s.split("_")[-1]))[:expected_rest]
        rest_flat = np.stack([raw[c] for c in rest_sorted], axis=1).astype(np.float32)
        k_rest = expected_rest // 3
        sh_n = rest_flat.reshape(n, 3, k_rest).transpose(0, 2, 1).copy()
    else:
        sh_n = np.zeros((n, 0, 3), dtype=np.float32)

    params = {
        "means": torch.tensor(means, dtype=torch.float32, device=device),
        "scales": torch.tensor(scales, dtype=torch.float32, device=device),
        "quats": torch.tensor(quats, dtype=torch.float32, device=device),
        "opacities": torch.tensor(opacities, dtype=torch.float32, device=device),
        "sh0": torch.tensor(sh0, dtype=torch.float32, device=device),
        "shN": torch.tensor(sh_n, dtype=torch.float32, device=device),
    }
    return params, info.sh_degree


def save_gsplat_params_to_ply(
    output_path: Path,
    params: dict[str, Any],
    sh_degree: int,
) -> int:
    """Write full-quality binary little-endian 3DGS PLY in exact parent world space & SH degree."""
    import numpy as np

    def _to_np(t: Any) -> np.ndarray:
        if hasattr(t, "detach"):
            t = t.detach().cpu().numpy()
        return np.asarray(t, dtype=np.float32)

    means = _to_np(params["means"])
    scales = _to_np(params["scales"])
    quats = _to_np(params["quats"])
    opacities = _to_np(params["opacities"]).reshape(-1)
    sh0 = _to_np(params["sh0"]).reshape(-1, 3)
    sh_n = _to_np(params["shN"])

    n = means.shape[0]
    q_norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / np.clip(q_norm, 1e-8, None)

    expected_k = (sh_degree + 1) ** 2 - 1
    if expected_k > 0 and sh_n.ndim == 3 and sh_n.shape[1] >= expected_k:
        rest_flat = sh_n[:, :expected_k, :].transpose(0, 2, 1).reshape(n, 3 * expected_k)
        rest_count = 3 * expected_k
    else:
        rest_flat = np.zeros((n, 0), dtype=np.float32)
        rest_count = 0

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    for i in range(rest_count):
        header_lines.append(f"property float f_rest_{i}")
    header_lines.extend(
        [
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header",
        ]
    )
    header_bytes = ("\n".join(header_lines) + "\n").encode("ascii")

    total_cols = 14 + rest_count
    packed = np.empty((n, total_cols), dtype="<f4")
    packed[:, 0:3] = means
    packed[:, 3:6] = sh0
    col = 6
    if rest_count > 0:
        packed[:, col : col + rest_count] = rest_flat
        col += rest_count
    packed[:, col] = opacities
    packed[:, col + 1 : col + 4] = scales
    packed[:, col + 4 : col + 8] = quats

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        handle.write(header_bytes)
        handle.write(packed.tobytes())
    tmp_path.replace(output_path)
    return int(n)
