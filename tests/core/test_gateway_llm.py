import json

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from openai import InternalServerError
from pydantic import SecretStr

from app.agents.chat import answer_chat
from app.core import llm, settings
from app.core.gateway_config import GatewayConfig, GatewayRoute
from app.services.skills.video_chat import VideoSkillSession

MODEL = "qwen3.8-flash"


def route(**overrides) -> GatewayRoute:
    return GatewayRoute.model_validate(
        {
            "model": MODEL,
            "alias": "chat-qwen",
            "api_key": SecretStr("test-chat"),
            "allow_sensitive": True,
            **overrides,
        }
    )


@pytest.fixture(autouse=True)
def gateway_settings(monkeypatch):
    monkeypatch.setattr(settings, "DASHSCOPE_MODELS", [MODEL])
    monkeypatch.setattr(settings, "DASHSCOPE_API_KEY", None)
    monkeypatch.setattr(settings, "DASHSCOPE_ENABLE_SEARCH", False)
    monkeypatch.setattr(settings, "DASHSCOPE_EXPLICIT_CACHE_ENABLED", False)
    monkeypatch.setattr(
        settings, "LLM_GATEWAY", GatewayConfig(enabled=True, routes={"chat": route()})
    )
    yield
    llm.clear_gateway_model_cache()


def test_gateway_does_not_intercept_unconfigured_or_disabled_purposes():
    direct = llm.get_model("fake", purpose="memory")
    assert isinstance(direct, llm.FakeToolModel)
    settings.LLM_GATEWAY = GatewayConfig(enabled=False, routes={"chat": route()})
    assert llm.get_model("fake") is direct
    assert isinstance(llm.get_model.__wrapped__("fake"), llm.FakeToolModel)


def test_gateway_cache_tracks_approval_origin_alias_and_key_rotation():
    original = llm.get_model(MODEL)
    assert isinstance(original, ChatOpenAI)
    assert llm.get_model(MODEL) is original
    assert original.model_name == "chat-qwen"
    assert original.openai_api_base == "http://127.0.0.1:4000/v1"
    assert original.openai_api_key == SecretStr("test-chat")
    assert original.streaming and original.stream_usage
    assert original.max_retries == 0
    assert original.use_responses_api is False

    rotated = route(api_key=SecretStr("test-rotated"))
    settings.LLM_GATEWAY = GatewayConfig(enabled=True, routes={"chat": rotated})
    changed = llm.get_model(MODEL)
    assert changed is not original
    assert changed.openai_api_key == rotated.api_key

    settings.LLM_GATEWAY = GatewayConfig(
        enabled=True, base_url="https://gateway.invalid/v1", routes={"chat": rotated}
    )
    assert llm.get_model(MODEL).openai_api_base == "https://gateway.invalid/v1"
    settings.LLM_GATEWAY = GatewayConfig(enabled=True, routes={"chat": route(alias="next")})
    assert llm.get_model(MODEL).model_name == "next"
    settings.LLM_GATEWAY = GatewayConfig(
        enabled=True, routes={"chat": route(allow_sensitive=False)}
    )
    with pytest.raises(ValueError, match="not approved"):
        llm.get_model(MODEL)


def test_gateway_isolates_keys_by_purpose_even_for_one_alias():
    settings.LLM_GATEWAY = GatewayConfig(
        enabled=True, routes={"ws_text": route(), "ws_asr": route(api_key=SecretStr("test-asr"))}
    )
    text = llm.get_model(MODEL, purpose="ws_text")
    speech = llm.get_model(MODEL, purpose="ws_asr")
    assert text.model_name == speech.model_name
    assert text.openai_api_key != speech.openai_api_key
    assert speech.metadata["gateway_purpose"] == "ws_asr"
    llm.clear_gateway_model_cache()
    assert llm.get_model(MODEL, purpose="ws_asr") is not speech


def test_gateway_does_not_reuse_an_alias_with_a_changed_public_name(monkeypatch):
    original = llm.get_model(MODEL)
    monkeypatch.setattr(settings, "DASHSCOPE_MODELS", [MODEL, "qwen-test"])
    settings.LLM_GATEWAY = GatewayConfig(enabled=True, routes={"chat": route(model="qwen-test")})
    assert llm.get_model("qwen-test") is not original


def test_gateway_rejects_unmapped_model_and_incompatible_provider():
    with pytest.raises(ValueError, match="not approved"):
        llm.get_model("fake")
    settings.LLM_GATEWAY = GatewayConfig(enabled=True, routes={"chat": route(model="gpt-5-nano")})
    with pytest.raises(ValueError, match="configured DashScope"):
        llm.get_model("gpt-5-nano")


def test_uncached_factory_cannot_bypass_the_policy():
    uncached = llm.get_model.__wrapped__(MODEL)
    assert uncached.model_name == "chat-qwen"
    assert uncached is not llm.get_model(MODEL)
    with pytest.raises(ValueError, match="not approved"):
        llm.get_model.__wrapped__("fake")


def test_gateway_resolves_approved_alternatives_without_sharing_provider_features(monkeypatch):
    monkeypatch.setattr(settings, "DASHSCOPE_ENABLE_SEARCH", True)
    policy = route(
        alternatives={
            "other-provider": {
                "alias": "second-chat",
                "provider": "openai-compatible",
                "allow_sensitive": True,
            },
            "pending": {"alias": "pending-chat", "provider": "openai-compatible"},
        }
    )
    settings.LLM_GATEWAY = GatewayConfig(enabled=True, routes={"chat": policy})
    primary = llm.get_model(MODEL, enable_thinking=True)
    alternative = llm.get_model("other-provider", enable_thinking=False)
    assert primary.extra_body == {"enable_thinking": True}
    assert alternative.extra_body is None
    assert alternative.model_name == "second-chat"
    assert alternative.openai_api_key == primary.openai_api_key
    with pytest.raises(ValueError, match="not approved"):
        llm.get_model("pending")


def test_compatible_gateway_omits_optional_and_rejects_required_extensions(monkeypatch):
    settings.LLM_GATEWAY = GatewayConfig(
        enabled=True, routes={"chat": route(provider="openai-compatible")}
    )
    assert llm.get_model(MODEL, enable_thinking=False).extra_body is None
    with pytest.raises(ValueError, match="features"):
        llm.get_model(MODEL, enable_thinking=True)
    for flag in ("DASHSCOPE_ENABLE_SEARCH", "DASHSCOPE_EXPLICIT_CACHE_ENABLED"):
        with monkeypatch.context() as patch:
            patch.setattr(settings, flag, True)
            with pytest.raises(ValueError, match="features"):
                llm.get_model(MODEL)


def test_gateway_construction_error_is_redacted(monkeypatch):
    def fail(**kwargs):
        raise ValueError("synthetic upstream diagnostic")

    monkeypatch.setattr(llm, "ChatOpenAI", fail)
    with pytest.raises(
        ValueError, match="^Could not initialize the model gateway client$"
    ) as error:
        llm.get_model(MODEL)
    assert error.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_alias", [None, "backup-qwen"])
async def test_gateway_failure_only_uses_explicit_fallback(monkeypatch, fallback_alias):
    attempts = []

    async def unavailable(self, request):
        attempts.append((request.url, json.loads(request.content)["model"]))
        return httpx.Response(503, json={"error": {"message": "synthetic diagnostic"}})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unavailable)
    settings.LLM_GATEWAY = GatewayConfig(
        enabled=True, routes={"chat": route(fallback_alias=fallback_alias)}
    )
    model = llm.get_model(MODEL)
    with pytest.raises(InternalServerError, match="Model gateway request failed") as error:
        await model.ainvoke([HumanMessage(content="测试")])
    assert "synthetic diagnostic" not in str(error.value)
    url = httpx.URL("http://127.0.0.1:4000/v1/chat/completions")
    assert attempts == [(url, "chat-qwen")] + ([(url, fallback_alias)] if fallback_alias else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_alias", [None, "backup-qwen"])
async def test_gateway_preserves_bailian_chat_payload_and_streamed_usage(
    monkeypatch, fallback_alias
):
    requests = []

    async def respond(self, request):
        assert request.url.path == "/v1/chat/completions"
        read = settings.CHAT_MODEL_TIMEOUT_SECONDS * 0.6 if fallback_alias else 120
        assert request.extensions["timeout"] == {"connect": 5, "read": read, "write": 15, "pool": 5}
        requests.append(json.loads(request.content))
        if fallback_alias and len(requests) == 1:
            return httpx.Response(503)
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "model": fallback_alias or "chat-qwen",
            "created": 1,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "回答"}}],
        }
        stop = {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        last = {**chunk, "choices": [], "usage": usage}
        events = "".join(f"data: {json.dumps(event)}\n\n" for event in (chunk, stop, last))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=events + "data: [DONE]\n\n",
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    monkeypatch.setattr(settings, "DASHSCOPE_ENABLE_SEARCH", True)
    monkeypatch.setattr(settings, "DASHSCOPE_EXPLICIT_CACHE_ENABLED", True)
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", True)
    monkeypatch.setattr(settings, "AMAP_MCP_ENABLED", False)
    settings.LLM_GATEWAY = GatewayConfig(
        enabled=True, routes={"chat": route(fallback_alias=fallback_alias)}
    )
    model = llm.get_model(MODEL, enable_thinking=False)
    human = HumanMessage(content="测试")
    result = await answer_chat(
        model,
        [human],
        {"configurable": {"model": MODEL}},
        video=VideoSkillSession(human, None, []),
    )
    assert result.content == "回答"
    assert result.response_metadata["model_name"] == MODEL
    assert result.response_metadata["finish_reason"] == "stop"
    assert result.usage_metadata["total_tokens"] == 12
    assert len(requests) == (2 if fallback_alias else 1)
    body = requests[0]
    if fallback_alias:
        assert requests[1] == {**body, "model": fallback_alias}
    assert body["model"] == "chat-qwen"
    assert body["enable_search"] is True
    assert body["enable_thinking"] is False
    assert body["stream_options"] == {"include_usage": True}
    assert body["tools"][0]["function"]["name"] == "load_video_skill"
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert model.extra_body == {"enable_thinking": False}


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["chat", "ws_text", "ws_asr"])
async def test_direct_bailian_only_falls_back_to_configured_chat_model(monkeypatch, purpose):
    calls = []

    async def send(self, request):
        calls.append((request.url, json.loads(request.content)))
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(503)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(settings, "DASHSCOPE_MODELS", [MODEL, "backup"])
    monkeypatch.setattr(settings, "DASHSCOPE_FALLBACK_MODEL", "backup")
    monkeypatch.setattr(settings, "DASHSCOPE_BASE_URL", "https://bailian.invalid/v1")
    monkeypatch.setattr(settings, "DASHSCOPE_API_KEY", SecretStr("test-key"))
    # An approved gateway policy always takes precedence over direct fallback.
    assert llm.get_model(MODEL).model_name == "chat-qwen"
    settings.LLM_GATEWAY = GatewayConfig()
    model = llm.get_model(MODEL, purpose=purpose, enable_thinking=False)
    assert model.max_retries == 0
    assert model.metadata is None or "gateway_purpose" not in model.metadata
    with pytest.raises(InternalServerError):
        await model.ainvoke([HumanMessage(content="测试")])
    url = httpx.URL("https://bailian.invalid/v1/chat/completions")
    body = calls[0][1]
    assert body["model"] == MODEL and body["enable_thinking"] is False
    assert calls == [(url, body), (url, {**body, "model": "backup"})]
