import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from app.core import nacos
from app.core.gateway_config import GatewayConfig, parse_gateway_config
from app.core.settings import Settings

_DATA_ID = "agent-voice-gateway.yaml"
_SCOPE = ("tenant", "APP", _DATA_ID)
_VALID = """enabled: true
routes:
  chat:
    model: qwen3.8-flash
    alias: chat-qwen
    api_key: synthetic-test-secret
    allow_sensitive: true
"""
_MULTI = (
    _VALID
    + """    fallback_alias: qwen-backup
    alternatives:
      other-model:
        provider: openai-compatible
        alias: chat-other
"""
)


@pytest.fixture
def integration(mock_env):
    config = Settings(
        _env_file=None,
        USE_FAKE_MODEL=True,
        NACOS_ENABLED=True,
        NACOS_NAMESPACE_ID="tenant",
        NACOS_GROUP_NAME="APP",
        NACOS_CONFIG_DATA_ID="agent-voice.yaml",
    )
    service = nacos.NacosIntegration(config)
    service.config_client = AsyncMock()
    return service


def test_resolve_approved_public_models_only() -> None:
    config = parse_gateway_config(_MULTI)
    assert "synthetic-test-secret" not in repr(config) + config.model_dump_json()
    policy = config.routes["chat"]
    primary = policy.resolve("qwen3.8-flash")
    other = policy.resolve("other-model")
    assert primary and primary.allow_sensitive and primary.provider == "dashscope"
    assert primary.fallback_alias == "qwen-backup"
    assert other and other.provider == "openai-compatible" and other.alias == "chat-other"
    assert not other.allow_sensitive and other.fallback_alias is None
    assert other.api_key == primary.api_key
    assert not other.alternatives and not primary.alternatives
    assert len({other, primary}) == 2
    assert policy.resolve("chat-other") is None
    assert policy.resolve("qwen-backup") is None


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{}",
        "enabled: true",
        "enabled: no",
        "enabled: 'false'",
        "enabled: false\nother: value",
        _VALID + "enabled: false",
        _VALID + "    fallback_alias: chat-qwen",
        _VALID + "    api_key: duplicate",
        _VALID.replace("chat:", "unsupported:"),
        _VALID.replace("synthetic-test-secret", "' '"),
        _VALID.replace("synthetic-test-secret", "[synthetic-test-secret"),
        _VALID + _VALID[_VALID.index("  chat:") :].replace("chat:", "memory:"),
        _MULTI.replace("other-model", "qwen3.8-flash"),
        _MULTI.replace("chat-other", "chat-qwen"),
        _MULTI.replace("chat-other", "qwen-backup"),
        _MULTI.replace("        provider: openai-compatible\n", ""),
        _MULTI + "        api_key: forbidden",
    ],
)
def test_reject_malformed_or_ambiguous_policy_without_leaks(content: str) -> None:
    with pytest.raises(ValueError, match="^Invalid model gateway configuration$") as error:
        parse_gateway_config(content)
    assert error.value.__context__ is None


@pytest.mark.parametrize(
    "url",
    [
        "http://public.example/v1",
        "http://localhost.attacker.example/v1",
        "http://127.0.0.1@attacker.example/v1",
        "https://user:password@example/v1",
        "https://example/v1?key=invalid",
        "https://example/v1#fragment",
        "https://example:99999/v1",
        "https://example/../v1",
        "https://example\\@attacker.example/v1",
        "https://[:::]/v1",
        "https://[1::2::3]/v1",
    ],
)
def test_reject_unsafe_urls(url: str) -> None:
    with pytest.raises(ValueError):
        GatewayConfig(base_url=url)


def test_only_separate_data_id_can_supply_gateway(monkeypatch, mock_env) -> None:
    monkeypatch.setenv("LLM_GATEWAY", _VALID)
    config = Settings(_env_file=None, USE_FAKE_MODEL=True)
    assert not config.LLM_GATEWAY.enabled
    assert config.LLM_GATEWAY.base_url == "http://127.0.0.1:4000/v1"
    for url in ("http://localhost:4000/v1", "http://[::1]/v1", "https://gateway.example/v1"):
        assert GatewayConfig(base_url=url + "/").base_url == url
    with pytest.raises(ValueError, match="LLM_GATEWAY"):
        nacos.apply_remote_settings(config, "LLM_GATEWAY: {enabled: false}")
    with pytest.raises(ValueError, match="bootstrap"):
        nacos.apply_remote_settings(config, "NACOS_GATEWAY_DATA_ID: alternate.yaml")
    config.LLM_GATEWAY = parse_gateway_config(_VALID)
    nacos.apply_remote_settings(config, "USE_FAKE_MODEL: true")
    assert config.LLM_GATEWAY.enabled
    assert "LLM_GATEWAY" not in config.model_dump()


@pytest.mark.asyncio
async def test_watch_and_stop(integration, monkeypatch, caplog) -> None:
    clear = Mock()
    monkeypatch.setattr(nacos, "clear_gateway_model_cache", clear)
    client = integration.config_client
    client.get_config.return_value = ""
    await integration.load_gateway_config()
    await integration.load_gateway_config()
    param = client.get_config.await_args.args[0]
    assert (param.group, param.data_id) == ("APP", _DATA_ID)
    callback = client.add_listener.await_args.args[2]
    client.add_listener.assert_awaited_once_with(_DATA_ID, "APP", callback)
    await callback("wrong", "APP", _DATA_ID, _VALID)
    assert not integration.config.LLM_GATEWAY.enabled
    await callback(*_SCOPE, _VALID)
    last = integration.config.LLM_GATEWAY
    assert last.enabled
    for rejected in ("", "{}", _VALID + "enabled: false", "enabled: synthetic-test-secret"):
        await callback(*_SCOPE, rejected)
        assert integration.config.LLM_GATEWAY is last
    clear.assert_called_once()
    await callback(*_SCOPE, "enabled: false")
    assert clear.call_count == 2
    client.remove_listener.side_effect = RuntimeError("synthetic-test-secret")
    await integration.shutdown()
    await integration.shutdown()
    await callback(*_SCOPE, _VALID)
    assert not integration.config.LLM_GATEWAY.enabled
    assert "synthetic-test-secret" not in caplog.text
    client.remove_listener.assert_awaited_once_with(_DATA_ID, "APP", callback)
    client.shutdown.assert_awaited_once()


@pytest.mark.asyncio
async def test_initial_fetch_cannot_overwrite_newer_notification(integration) -> None:
    client = integration.config_client

    async def read(_):
        await client.add_listener.await_args.args[2](*_SCOPE, _MULTI)
        return "enabled: false"

    client.get_config.side_effect = read
    await integration.load_gateway_config()
    assert integration.config.LLM_GATEWAY == parse_gateway_config(_MULTI)


@pytest.mark.asyncio
async def test_rotation_and_shutdown_during_update(integration, monkeypatch) -> None:
    client = integration.config_client
    client.get_config.return_value = _VALID
    integration.config.NACOS_NAMESPACE_ID = ""
    integration.config.NACOS_GROUP_NAME = ""
    await integration.load_gateway_config()
    callback = client.add_listener.await_args.args[2]
    scope = ("", "DEFAULT_GROUP", _DATA_ID)
    initial = integration.config.LLM_GATEWAY
    await callback(*scope, _VALID.replace("synthetic-test-secret", "rotated-test-secret"))
    rotated = integration.config.LLM_GATEWAY
    assert initial.routes["chat"].api_key != rotated.routes["chat"].api_key

    started, resume = asyncio.Event(), asyncio.Event()

    async def pause_parse(func, content):
        started.set()
        await resume.wait()
        return func(content)

    monkeypatch.setattr(nacos.asyncio, "to_thread", pause_parse)
    async with asyncio.TaskGroup() as group:
        group.create_task(callback(*scope, "enabled: false"))
        await asyncio.wait_for(started.wait(), timeout=2)
        await integration.shutdown()
        resume.set()
    assert integration.config.LLM_GATEWAY is rotated


@pytest.mark.asyncio
async def test_gateway_must_not_reuse_main_or_legacy_data_id(integration) -> None:
    for data_id in ("agent-voice.yaml", "agent-service-toolkit.yaml"):
        integration.config.NACOS_GATEWAY_DATA_ID = data_id
        with pytest.raises(ValueError, match="separate"):
            await integration.load_gateway_config()
    integration.config_client.add_listener.assert_not_called()


@pytest.mark.asyncio
async def test_optional_one_shot_and_disabled(integration) -> None:
    client = integration.config_client
    integration.config.NACOS_ENABLED = False
    await integration.load_gateway_config()
    client.get_config.assert_not_called()
    integration.config.NACOS_ENABLED = True
    client.get_config.return_value = _VALID
    await integration.load_gateway_config(watch=False)
    assert integration.config.LLM_GATEWAY.enabled
    client.add_listener.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invalid", "fetch", "subscribe", "cancelled"])
async def test_startup_failure_unsubscribes_without_leaking(integration, failure, caplog) -> None:
    client = integration.config_client
    client.get_config.return_value = "enabled: synthetic-test-secret"
    if failure == "fetch":
        client.get_config.side_effect = RuntimeError("synthetic-test-secret")
    if failure == "subscribe":
        client.add_listener.side_effect = RuntimeError("synthetic-test-secret")
    if failure == "cancelled":
        client.get_config.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError if failure == "cancelled" else RuntimeError) as error:
        await integration.load_gateway_config()
    assert "synthetic-test-secret" not in str(error.value) + caplog.text
    client.remove_listener.assert_awaited_once()
