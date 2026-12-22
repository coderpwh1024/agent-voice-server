import pytest

from app.api.chats import info
from app.core import settings
from app.core.exceptions import ServiceError
from app.core.gateway_config import GatewayConfig
from app.services.messages import ensure_model_available, model_catalog


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setattr(settings, "AVAILABLE_MODELS", {"legacy"})
    monkeypatch.setattr(settings, "DEFAULT_MODEL", "legacy")
    monkeypatch.setattr(settings, "DASHSCOPE_MODELS", ["qwen3.8-flash"])
    gateway = GatewayConfig.model_validate(
        {
            "enabled": True,
            "routes": {
                "chat": {
                    "model": "qwen3.8-flash",
                    "alias": "private-primary",
                    "fallback_alias": "private-backup",
                    "allow_sensitive": True,
                    "api_key": "test-chat",
                    "alternatives": {
                        "alternative": {
                            "alias": "private-other",
                            "provider": "openai-compatible",
                            "allow_sensitive": True,
                        },
                        "unapproved": {"alias": "not-public", "provider": "openai-compatible"},
                    },
                },
                "memory": {
                    "model": "memory-only",
                    "alias": "memory-backend",
                    "provider": "openai-compatible",
                    "api_key": "test-memory",
                    "allow_sensitive": True,
                },
            },
        }
    )
    monkeypatch.setattr(settings, "LLM_GATEWAY", gateway)
    return gateway


@pytest.mark.asyncio
async def test_gateway_catalog_tracks_switch_without_exposing_deployments(policy):
    output = (await info()).data
    assert output.default_model == "qwen3.8-flash"
    assert output.models == ["alternative", "qwen3.8-flash"]
    settings.LLM_GATEWAY = policy.model_copy(update={"enabled": False})
    direct = (await info()).data
    assert direct.default_model == "legacy"
    assert direct.models == ["legacy"]


def test_gateway_approval_is_per_purpose_and_rejects_aliases(policy):
    ensure_model_available("alternative")
    assert model_catalog(settings, "ws_text") == ("legacy", {"legacy"})
    with pytest.raises(ServiceError):
        ensure_model_available("alternative", purpose="ws_asr")
    for name in ("private-backup", "legacy", "unapproved", "memory-only", "private-primary", {}):
        with pytest.raises(ServiceError):
            ensure_model_available(name)
