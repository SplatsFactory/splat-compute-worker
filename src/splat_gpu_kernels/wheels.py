"""External SHA-256 verified prebuilt AOT CUDA gsplat wheel manifest & package installer."""

from __future__ import annotations

import hashlib
import importlib
import importlib.resources
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from .events import redact_secrets

_REQUIRED_WHEEL_FIELDS = ("pythonTag", "torchMajorMinor", "cudaVersion", "machine", "filename", "url", "sha256")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _parse_major_minor(version_str: str | None) -> str:
    if not version_str:
        return ""
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def _validate_wheel_entry(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("Wheel manifest entry must be a JSON object")
    entry: dict[str, str] = {}
    for key in _REQUIRED_WHEEL_FIELDS:
        val = str(raw.get(key, "")).strip()
        if not val:
            raise ValueError(f"Wheel manifest entry missing required field {key!r}")
        entry[key] = val
    if not entry["url"].startswith("https://"):
        raise ValueError(f"Wheel URL must use https://, got {entry['url']!r}")
    if not entry["filename"].endswith(".whl"):
        raise ValueError(f"Wheel filename must end with .whl, got {entry['filename']!r}")
    sha = entry["sha256"].lower()
    if not _SHA256_RE.match(sha):
        raise ValueError(f"Invalid wheel SHA-256 hex digest: {entry['sha256']!r}")
    entry["sha256"] = sha
    if "gsplatVersion" in raw and raw["gsplatVersion"] is not None:
        entry["gsplatVersion"] = str(raw["gsplatVersion"]).strip()
    else:
        entry["gsplatVersion"] = "unknown"
    if "arches" in raw and raw["arches"] is not None:
        entry["arches"] = str(raw["arches"]).strip()
    return entry


def parse_wheel_manifest_json(text: str) -> tuple[dict[str, str], ...]:
    """Parse and validate a wheel manifest JSON document."""
    data = json.loads(text)
    if isinstance(data, dict):
        raw_wheels = data.get("wheels")
    elif isinstance(data, list):
        raw_wheels = data
    else:
        raise ValueError("Wheel manifest must be a JSON object with 'wheels' list")
    if not isinstance(raw_wheels, list):
        raise ValueError("Wheel manifest 'wheels' field must be a list")
    return tuple(_validate_wheel_entry(item) for item in raw_wheels)


def load_bundled_wheel_manifest() -> tuple[dict[str, str], ...]:
    """Load the bundled `wheels_manifest.json` from inside `splat_gpu_kernels` (zipapp-safe)."""
    try:
        res = importlib.resources.files("splat_gpu_kernels").joinpath("wheels_manifest.json")
        return parse_wheel_manifest_json(res.read_text(encoding="utf-8"))
    except Exception:
        # Fallback for source checkouts where wheels/manifest.json sits at repo root.
        repo_manifest = Path(__file__).resolve().parents[2] / "wheels" / "manifest.json"
        if repo_manifest.is_file():
            return parse_wheel_manifest_json(repo_manifest.read_text(encoding="utf-8"))
        raise


def load_wheel_manifest(
    *,
    manifest_url: str | None = None,
    manifest_path: Path | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], ...]:
    """Load wheel manifest from explicit path/URL override, env `SPLAT_GSPLAT_WHEEL_MANIFEST_URL`, or bundled copy."""
    if manifest_path is not None:
        return parse_wheel_manifest_json(Path(manifest_path).read_text(encoding="utf-8"))

    effective_url = (
        manifest_url
        if manifest_url is not None
        else (os.environ.get("SPLAT_GSPLAT_WHEEL_MANIFEST_URL") or "").strip()
    )
    if effective_url:
        if effective_url.startswith("https://"):
            fetch = urlopen or urllib.request.urlopen
            req = urllib.request.Request(effective_url, headers={"User-Agent": "splat-gpu-kernels/1"})
            with fetch(req, timeout=30) as resp:
                raw_bytes = resp.read(1024 * 1024)
            return parse_wheel_manifest_json(raw_bytes.decode("utf-8"))
        local_cand = Path(effective_url)
        if local_cand.is_file():
            return parse_wheel_manifest_json(local_cand.read_text(encoding="utf-8"))
        raise ValueError(
            f"SPLAT_GSPLAT_WHEEL_MANIFEST_URL must be an https:// URL or existing file path, got {effective_url!r}"
        )

    return load_bundled_wheel_manifest()


PREBUILT_GSPLAT_WHEELS: tuple[dict[str, str], ...] = load_bundled_wheel_manifest()


def resolve_prebuilt_gsplat_wheel(
    *,
    python_tag: str | None = None,
    torch_version: str | None = None,
    cuda_version: str | None = None,
    machine: str | None = None,
    system_name: str | None = None,
    manifest_entries: Sequence[dict[str, str]] | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> dict[str, str] | None:
    """Match the current Linux/Python/PyTorch/CUDA ABI to a verified prebuilt AOT gsplat wheel."""
    if (os.environ.get("SPLAT_DISABLE_PREBUILT_GSPLAT") or "").strip().lower() in ("1", "true", "yes"):
        return None

    override_url = (os.environ.get("SPLAT_GSPLAT_WHEEL_URL") or "").strip()
    if override_url:
        if not override_url.startswith("https://"):
            return None
        override_name = Path(override_url.split("?", 1)[0]).name
        if not override_name.endswith(".whl"):
            return None
        return {
            "gsplatVersion": "custom",
            "filename": override_name,
            "url": override_url,
            "sha256": (os.environ.get("SPLAT_GSPLAT_WHEEL_SHA256") or "").strip().lower(),
        }

    sys_nm = (system_name if system_name is not None else platform.system()).lower()
    if sys_nm != "linux":
        return None
    mach = (machine if machine is not None else platform.machine()).lower()
    py_tag = python_tag if python_tag is not None else f"cp{sys.version_info.major}{sys.version_info.minor}"

    if torch_version is None or cuda_version is None:
        try:
            import torch

            if torch_version is None:
                torch_version = getattr(torch, "__version__", "")
            if cuda_version is None:
                cuda_version = getattr(getattr(torch, "version", None), "cuda", "") or ""
        except ImportError:
            return None

    if manifest_entries is None:
        if (os.environ.get("SPLAT_GSPLAT_WHEEL_MANIFEST_URL") or "").strip():
            try:
                manifest_entries = load_wheel_manifest(urlopen=urlopen)
            except Exception:
                manifest_entries = PREBUILT_GSPLAT_WHEELS
        else:
            manifest_entries = PREBUILT_GSPLAT_WHEELS

    torch_mm = _parse_major_minor(torch_version)
    cuda_mm = _parse_major_minor(cuda_version)
    for entry in manifest_entries:
        if (
            entry["pythonTag"] == py_tag
            and entry["torchMajorMinor"] == torch_mm
            and entry["cudaVersion"] == cuda_mm
            and entry["machine"].lower() == mach
        ):
            return dict(entry)
    return None


def purge_modules(mod_names: Sequence[str]) -> None:
    """Evict stale/failed imports from sys.modules so newly pip-installed packages load cleanly."""
    for mod in mod_names:
        prefix = f"{mod}."
        for loaded_name in [k for k in list(sys.modules) if k == mod or k.startswith(prefix)]:
            sys.modules.pop(loaded_name, None)
    importlib.invalidate_caches()


def try_install_prebuilt_gsplat(
    spec: dict[str, str],
    *,
    emit_fn: Callable[[dict[str, Any]], Any] | None = None,
    urlopen: Callable[..., Any] | None = None,
    check_call: Callable[..., Any] | None = None,
) -> bool:
    """Download, SHA-256 verify, and install a prebuilt AOT CUDA gsplat wheel; return False to fall back to JIT."""
    url = spec["url"]
    expected_sha = (spec.get("sha256") or "").strip().lower()
    filename = spec.get("filename") or Path(url.split("?", 1)[0]).name
    if not filename.endswith(".whl"):
        return False

    if emit_fn is not None:
        emit_fn(
            {
                "kind": "loading",
                "phase": "loading",
                "detail": f"Installing prebuilt AOT CUDA gsplat wheel ({filename})",
            }
        )

    fetch = urlopen or urllib.request.urlopen
    run_pip = check_call or subprocess.check_call

    try:
        with tempfile.TemporaryDirectory(prefix="gsplat-wheel-") as tmp:
            whl_path = Path(tmp) / filename
            digest = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "splat-compute-worker/1"})
            with fetch(req, timeout=120) as resp, whl_path.open("wb") as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    digest.update(chunk)
            actual_sha = digest.hexdigest().lower()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"Prebuilt gsplat wheel SHA-256 mismatch (got {actual_sha[:12]}, expected {expected_sha[:12]})"
                )
            run_pip([sys.executable, "-m", "pip", "install", "-q", str(whl_path)])
        purge_modules(["gsplat"])
        from gsplat.cuda._backend import _C

        if _C is None:
            raise ImportError("Prebuilt gsplat wheel loaded without compiled CUDA extension (_C is None)")
        return True
    except Exception as exc:
        if emit_fn is not None:
            emit_fn(
                {
                    "kind": "warning",
                    "phase": "loading",
                    "detail": redact_secrets(
                        f"Prebuilt gsplat wheel unavailable ({exc}); falling back to standard PyPI gsplat (JIT compile)"
                    ),
                }
            )
        return False


def ensure_packages(
    pkgs: Sequence[str],
    *,
    emit_fn: Callable[[dict[str, Any]], Any] | None = None,
    resolve_wheel_fn: Callable[[], dict[str, str] | None] | None = None,
    urlopen: Callable[..., Any] | None = None,
    check_call: Callable[..., Any] | None = None,
) -> None:
    """Install missing runtime packages via pip, preferring a verified AOT CUDA wheel for `gsplat`."""
    import_names = {"pycolmap-cuda12": "pycolmap", "pillow": "PIL", "pytorch-msssim": "pytorch_msssim"}
    missing: list[str] = []
    missing_mods: list[str] = []
    for pkg in pkgs:
        base = re.split(r"[=<>!~]", pkg, maxsplit=1)[0].strip()
        mod = import_names.get(base.lower(), base.replace("-", "_"))
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
            missing_mods.append(mod)
    if not missing:
        return

    run_pip = check_call or subprocess.check_call
    resolver = resolve_wheel_fn or resolve_prebuilt_gsplat_wheel
    used_prebuilt_gsplat = False
    gsplat_idx = next(
        (i for i, p in enumerate(missing) if re.split(r"[=<>!~]", p, maxsplit=1)[0].strip().lower() == "gsplat"),
        None,
    )
    if gsplat_idx is not None:
        wheel_spec = resolver()
        if wheel_spec is not None and try_install_prebuilt_gsplat(
            wheel_spec,
            emit_fn=emit_fn,
            urlopen=urlopen,
            check_call=run_pip,
        ):
            used_prebuilt_gsplat = True
            missing.pop(gsplat_idx)
            missing_mods.pop(gsplat_idx)

    if missing:
        if emit_fn is not None:
            emit_fn({"kind": "loading", "phase": "loading", "detail": f"Installing {', '.join(missing)}"})
        run_pip([sys.executable, "-m", "pip", "install", "-q", *missing])
        purge_modules(missing_mods)

    if emit_fn is not None:
        if used_prebuilt_gsplat:
            emit_fn(
                {
                    "kind": "loading",
                    "phase": "loading",
                    "detail": "Packages installed (prebuilt AOT CUDA gsplat wheel ready; zero JIT compile)",
                }
            )
        else:
            emit_fn(
                {
                    "kind": "loading",
                    "phase": "loading",
                    "detail": "Packages installed; gsplat CUDA kernels compile on first use",
                }
            )
