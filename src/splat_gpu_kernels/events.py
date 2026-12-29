"""Thread-safe NDJSON event writer, secret redaction, and NVIDIA GPU telemetry helpers."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TextIO

_RAW_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b"
)

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "token",
        "authorization",
        "proxy_authorization",
        "api_key",
        "apikey",
        "proxy_token",
        "proxytoken",
        "secret",
        "jwt",
        "password",
        "passwd",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "bearer_token",
        "client_secret",
        "private_key",
        "colab_runtime_proxy_token",
        "x_api_key",
        "x_auth_token",
        "x_colab_runtime_proxy_token",
    }
)
_SENSITIVE_KEY_SUFFIXES = (
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_api_key",
    "_apikey",
    "_jwt",
    "_authorization",
    "_private_key",
)
_SENSITIVE_KEY_PREFIXES = (
    "secret_",
    "api_key_",
    "proxy_token_",
    "auth_token_",
)

_SECRET_PATTERNS = (
    (
        re.compile(r"(colab-runtime-proxy-token=)(?!\[REDACTED\])[^\s&\"'}\]\\]+", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"((?:Bearer|Basic)\s+)(?!\[REDACTED\])[^\s\"'}\]\\,;]+", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'(["\'](?:access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|'
            r'bearer[_-]?token|proxy[_-]?token|colab[-_]runtime[-_]proxy[-_]token|'
            r'api[_-]?key|x[-_]api[-_]key|x[-_]auth[-_]token|authorization|'
            r'proxy[-_]authorization|client[_-]?secret|private[_-]?key|'
            r'secret|jwt|password|passwd|token)["\']\s*:\s*["\'])(?!\[REDACTED\])[^"\']+(["\'])',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])((?:authorization|proxy[-_]authorization|x[-_]api[-_]key|"
            r"x[-_]auth[-_]token|x[-_]proxy[-_]token|proxy[-_]token|"
            r"x[-_]colab[-_]runtime[-_]proxy[-_]token|colab[-_]runtime[-_]proxy[-_]token)\s*:\s*[\"']?)"
            r"(?!Bearer\s+|Basic\s+|\[REDACTED\])[^\s,;\"'}\]\\]+([\"']?)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])((?:access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|"
            r"bearer[_-]?token|proxy[_-]?token|colab[-_]runtime[-_]proxy[-_]token|"
            r"api[_-]?key|x[-_]api[-_]key|client[_-]?secret|"
            r"private[_-]?key|secret|jwt|password|passwd|token)\s*=\s*[\"']?)"
            r"(?!\[REDACTED\])[^&\s\"'}\]\\,;]+([\"']?)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
    (_RAW_JWT_RE, "[REDACTED]"),
)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with Z suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_sensitive_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key.strip())
    norm = re.sub(r"[^a-z0-9]+", "_", snake.lower()).strip("_")
    if not norm:
        return False
    if norm in _SENSITIVE_KEY_EXACT:
        return True
    if norm.endswith(_SENSITIVE_KEY_SUFFIXES):
        return True
    if norm.startswith(_SENSITIVE_KEY_PREFIXES):
        return True
    return False


def _redact_sensitive_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return "[REDACTED]" if value else ""
    if isinstance(value, (bytes, bytearray, int, float)):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: _redact_sensitive_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_sensitive_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_sensitive_value(v) for v in value)
    return "[REDACTED]"


def redact_secrets(text: str) -> str:
    """Strip proxy/auth/OAuth/JWT/API tokens from text before emitting events or logs."""
    result = str(text)
    for pat, repl in _SECRET_PATTERNS:
        result = pat.sub(repl, result)
    return result


def redact_secrets_in_obj(value: Any) -> Any:
    """Recursively redact secrets in structured dict keys and strings nested inside dicts/lists."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        redacted: dict[Any, Any] = {}
        for k, v in value.items():
            safe_k = redact_secrets(k) if isinstance(k, str) else k
            if _is_sensitive_key(k):
                redacted[safe_k] = _redact_sensitive_value(v)
            else:
                redacted[safe_k] = redact_secrets_in_obj(v)
        return redacted
    if isinstance(value, list):
        return [redact_secrets_in_obj(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets_in_obj(v) for v in value)
    return value


class EventWriter:
    """Thread-safe NDJSON event writer with automatic secret redaction and timestamps."""

    def __init__(
        self,
        events_path: Path | None = None,
        *,
        stream: TextIO | None = None,
        mirror_stdout: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.events_path = Path(events_path) if events_path is not None else None
        self._stream = stream
        self._mirror_stdout = mirror_stdout
        self._on_event = on_event
        self._lock = threading.Lock()

    def emit(self, event: dict[str, Any]) -> dict[str, Any]:
        safe_event = redact_secrets_in_obj(dict(event))
        safe_event.setdefault("occurredAt", utc_now_iso())
        line = json.dumps(safe_event, separators=(",", ":")) + "\n"
        with self._lock:
            if self.events_path is not None:
                self.events_path.parent.mkdir(parents=True, exist_ok=True)
                with self.events_path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
            if self._stream is not None:
                self._stream.write(line)
                self._stream.flush()
            elif self._mirror_stdout or self.events_path is None:
                sys.stdout.write(line)
                sys.stdout.flush()
        if self._on_event is not None:
            self._on_event(safe_event)
        return safe_event

    def __call__(self, event: dict[str, Any]) -> dict[str, Any]:
        return self.emit(event)


def emit(event: dict[str, Any], events_path: Path | None = None) -> dict[str, Any]:
    """Emit a single redacted NDJSON event to `events_path` (or stdout if None)."""
    return EventWriter(events_path=events_path).emit(event)


def query_nvidia_gpu(*, include_driver: bool = False) -> dict[str, Any]:
    """Query local NVIDIA GPU telemetry via nvidia-smi; returns `{}` if unavailable."""
    if not shutil.which("nvidia-smi"):
        return {}
    fields = (
        "name,driver_version,utilization.gpu,memory.used,memory.total"
        if include_driver
        else "name,utilization.gpu,memory.used,memory.total"
    )
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if include_driver and len(parts) >= 5:
            return {
                "deviceName": parts[0],
                "driverVersion": parts[1],
                "utilizationPercent": float(parts[2]),
                "vramUsedBytes": int(float(parts[3]) * 1024 * 1024),
                "vramTotalBytes": int(float(parts[4]) * 1024 * 1024),
            }
        if not include_driver and len(parts) >= 4:
            return {
                "deviceName": parts[0],
                "utilizationPercent": float(parts[1]),
                "vramUsedBytes": int(float(parts[2]) * 1024 * 1024),
                "vramTotalBytes": int(float(parts[3]) * 1024 * 1024),
            }
    except Exception:
        return {}
    return {}
