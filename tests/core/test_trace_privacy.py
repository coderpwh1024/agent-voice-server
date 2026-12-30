import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from app.core import observability
from app.core.trace_privacy import mask_exported_spans, mask_trace_data


def test_nested_tool_results_and_otel_attributes_are_masked_without_mutating_inputs():
    raw = {
        "contact": "tester@example.org",
        "api_key": "marker",
        "object": {"token": "marker"},
        "input": [{"inlineData": {"data": "marker"}}, {"type": "base64", "data": "marker"}],
        "audio": "marker",
        "uri": "data:audio/wav;base64,bWFya2Vy",
        "metrics": {"input_tokens": 7},
    }
    source = json.dumps(raw)
    for copy in [mask_trace_data(data=raw), json.loads(mask_trace_data(data=source))]:
        assert copy["metrics"]["input_tokens"] == 7
        assert all(item not in str(copy) for item in ("marker", "@example.org", "bWFya2Vy"))
    attrs = {"gen_ai.tool.result": source, "service.api_key": "marker", "count": 12}
    params = SimpleNamespace(spans={"span": SimpleNamespace(attributes=attrs)})
    patch = mask_exported_spans(params=params).span_patches["span"]
    assert "marker" not in str(patch.set_attributes)
    assert "count" not in patch.set_attributes
    assert raw["audio"] == "marker" and attrs["service.api_key"] == "marker"


@pytest.mark.asyncio
async def test_media_extraction_disabled_before_init_and_feedback_masked(monkeypatch):
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "true")
    monkeypatch.setattr(observability.settings, "LANGFUSE_TRACING", True)
    monkeypatch.setattr(observability.settings, "LANGFUSE_PUBLIC_KEY", SecretStr("test-public"))
    monkeypatch.setattr(observability.settings, "LANGFUSE_SECRET_KEY", SecretStr("test-private"))
    client = Mock()
    seen = []

    def init(**kwargs):
        seen.append(os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"])
        return client

    monkeypatch.setattr(observability, "Langfuse", init)
    monkeypatch.setattr(observability, "get_client", lambda **kwargs: client)
    async with observability.langfuse_lifespan():
        assert seen == ["false"]
        assert os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"] == "true"
        assert observability.record_langfuse_feedback(
            run_id="run",
            trace_id="a" * 32,
            key="rating",
            score=0.2,
            comment="tester@example.org",
            metadata={"password": "marker"},
        )
    args = client.create_score.call_args.kwargs
    assert args["comment"] == "<EMAIL>" and args["metadata"]["password"] == "<REDACTED>"


def test_bracketed_non_json_notes_remain_readable_while_truncated_json_fails_closed():
    note = "[语音播放记录：上次回答已中断。联系 tester@example.org]"
    assert mask_trace_data(data=note) == "[语音播放记录：上次回答已中断。联系 <EMAIL>]"
    assert mask_trace_data(data='{"api_key": "secret') == "<REDACTED>"
    assert mask_trace_data(data='[{"token": "secret') == "<REDACTED>"
