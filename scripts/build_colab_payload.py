#!/usr/bin/env python3
"""Deterministically build a self-contained `.pyz` zipapp bundling ONLY `splat_gpu_kernels`.

Zero `splat_compute_worker`, `colab_bridge`, `server`, or `store` modules are ever included.
Writes `<out>` (executable zipapp with `#!/usr/bin/env python3` shebang) and `<out>.sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
import sys
import zipfile
from pathlib import Path
from typing import Sequence

FIXED_ZIP_DATETIME = (2025, 1, 1, 0, 0, 0)
SHEBANG = b"#!/usr/bin/env python3\n"
FORBIDDEN_PATH_TOKENS = (
    "splat_compute_worker",
    "colab_bridge",
    "server.py",
    "store.py",
    "runners.py",
    "protocol.py",
)

MAIN_PY_SOURCE = '''"""Zipapp entrypoint for splat-colab-payload.pyz."""

from __future__ import annotations

from splat_gpu_kernels.colab_bootstrap import main

if __name__ == "__main__":
    main()
'''


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _collect_kernel_entries(pkg_dir: Path, manifest_path: Path | None) -> list[tuple[str, bytes]]:
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Package directory not found: {pkg_dir}")

    entries: dict[str, bytes] = {"__main__.py": MAIN_PY_SOURCE.encode("utf-8")}
    for file_path in sorted(pkg_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(pkg_dir).parts
        if "__pycache__" in rel_parts or file_path.suffix in (".pyc", ".pyo"):
            continue
        if file_path.suffix not in (".py", ".json"):
            continue
        arcname = ("splat_gpu_kernels/" + "/".join(rel_parts))
        entries[arcname] = file_path.read_bytes()

    if manifest_path is not None and manifest_path.is_file():
        manifest_bytes = manifest_path.read_bytes()
        # Validate JSON structure before embedding.
        parsed = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("wheels"), list):
            raise ValueError(f"Invalid wheel manifest JSON at {manifest_path}")
        entries["splat_gpu_kernels/wheels_manifest.json"] = manifest_bytes

    for arcname in entries:
        lowered = arcname.lower()
        for forbidden in FORBIDDEN_PATH_TOKENS:
            if forbidden in lowered:
                raise RuntimeError(f"Forbidden module leaked into Colab payload: {arcname!r}")

    return sorted(entries.items(), key=lambda kv: kv[0])


def build_colab_payload(
    out_path: Path,
    *,
    src_root: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, object]:
    """Build deterministic `.pyz` zipapp + `.sha256` sidecar and return build metadata."""
    root = _repo_root()
    pkg_dir = (src_root / "splat_gpu_kernels") if src_root is not None else (root / "src" / "splat_gpu_kernels")
    manifest = manifest_path if manifest_path is not None else (root / "wheels" / "manifest.json")

    entries = _collect_kernel_entries(pkg_dir, manifest)

    buf = io.BytesIO()
    buf.write(SHEBANG)
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, content in entries:
            info = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATETIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix
            info.external_attr = (0o644 & 0xFFFF) << 16
            zf.writestr(info, content)

    payload_bytes = buf.getvalue()
    sha256_hex = hashlib.sha256(payload_bytes).hexdigest()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(payload_bytes)
    os.chmod(tmp_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    tmp_path.replace(out_path)

    sha_path = Path(f"{out_path}.sha256")
    sha_tmp = Path(f"{sha_path}.tmp")
    sha_tmp.write_text(f"{sha256_hex}  {out_path.name}\n", encoding="utf-8")
    sha_tmp.replace(sha_path)

    return {
        "outPath": str(out_path),
        "sha256Path": str(sha_path),
        "sha256": sha256_hex,
        "byteCount": len(payload_bytes),
        "entryCount": len(entries),
        "entries": [name for name, _ in entries],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic self-contained splat-colab-payload.pyz zipapp.",
    )
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=Path,
        default=Path("dist/splat-colab-payload.pyz"),
        help="Output .pyz path (default: dist/splat-colab-payload.pyz).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional override path to wheels/manifest.json.",
    )
    args = parser.parse_args(argv)
    meta = build_colab_payload(args.out, manifest_path=args.manifest)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
