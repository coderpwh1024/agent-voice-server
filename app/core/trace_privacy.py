"""Minimize sensitive fields in Langfuse SDK payloads and exported instrumentation."""

import json
import re
from typing import Any

from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch
from pydantic import BaseModel

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,}"
        ),
        "<EMAIL>",
    ),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "<PHONE>"),
    (
        re.compile(r"data:(?:audio|image|video)/[^;]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE),
        "<BINARY>",
    ),
    (re.compile(r"Bearer\s+\S+", re.IGNORECASE), "Bearer <REDACTED>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "<API_KEY>"),
    (
        re.compile(r"(密码|密钥|验证码|password|token|secret)\s*[:：=是为]\s*\S+", re.IGNORECASE),
        r"\1=<REDACTED>",
    ),
)


def redact_sensitive_text(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            decoded = json.loads(text)
            masked = mask_trace_data(data=decoded)
            if masked != decoded:
                return json.dumps(masked, ensure_ascii=False)
        except (ValueError, RecursionError):
            if stripped.startswith("{") or re.match(r'^\[\s*[\{"\[]', stripped):
                return "<REDACTED>"
    cleaned = text
    for pattern, repl in _PII_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


_PRIVATE = re.compile(
    r"(?:^|[._-])(?:authorization|password|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|token|audio|pcm|cookie|base64|inline_?data|audio_path|artifact_paths?)$",
    re.I,
)


def mask_trace_data(*, data: Any) -> Any:
    """Return a sanitized copy without changing messages used by the agent."""
    if isinstance(data, str):
        return redact_sensitive_text(data)
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="python")
    if isinstance(data, dict):
        if data.get("type") in ("base64", "input_audio", "audio", "media"):
            return "<BINARY>"
        return {
            str(k): "<REDACTED>" if _PRIVATE.search(str(k)) else mask_trace_data(data=v)
            for k, v in data.items()
        }
    if isinstance(data, list | tuple):
        return [mask_trace_data(data=v) for v in data]
    if isinstance(data, bytes | bytearray | memoryview):
        return "<BINARY>"
    return data


def mask_exported_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
    # Third-party instrumentations can add attributes after the SDK mask runs.
    patches = {}
    for identifier, span in params.spans.items():
        changes: dict[str, Any] = {}
        for key, value in span.attributes.items():
            if _PRIVATE.search(key):
                changes[key] = "<REDACTED>"
            elif isinstance(value, str):
                cleaned = redact_sensitive_text(value)
                if cleaned != value:
                    changes[key] = cleaned
            elif isinstance(value, tuple | list) and all(isinstance(v, str) for v in value):
                changes[key] = tuple(redact_sensitive_text(str(v)) for v in value)
        if changes:
            patches[identifier] = OtelSpanPatch(set_attributes=changes)
    return MaskOtelSpansResult(span_patches=patches)
