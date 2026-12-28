"""Exercise judge settings in the shared main YAML using only a synthetic Nacos client."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from app.core import nacos
from app.core.judge_config import ONLINE_JUDGE_MODELS, parse_online_judge_config
from app.core.settings import Settings

_DATA_ID = "agent-voice.yaml"
_SCOPE = ("test", "APP", _DATA_ID)
_ENABLED = """evaluations:
  enabled: true
  judge_model: deepseek-v4-pro
"""
_MAIN = (
    "rag:\n  top_k: 7\n"
    + _ENABLED
    + """  dataset_prefix: voice-eval
  vlm_judge_model: qwen-vl-max
  upload_to_langfuse: false
  allow_live_media_generation: false
  pass_k: 3
  max_concurrency: 2
  daily_max_calls: 100
observability:
  langfuse:
    trace_voice: true
"""
)


@pytest.fixture
def integration(mock_env):
    config = Settings(
        _env_file=None,
        USE_FAKE_MODEL=True,
        NACOS_ENABLED=True,
        NACOS_CONFIG_DATA_ID=_DATA_ID,
        NACOS_STORAGE_CONFIG_REQUIRED=False,
        NACOS_NAMESPACE_ID="test",
        NACOS_GROUP_NAME="APP",
        EVAL_ENABLED=True,
        EVAL_JUDGE_MODEL="offline-model",
        EVAL_MAX_CONCURRENCY=2,
    )
    service = nacos.NacosIntegration(config)
    service.config_client = AsyncMock()
    return service


@pytest.mark.parametrize("model", sorted(ONLINE_JUDGE_MODELS))
def test_approved_models_and_frozen_limits(model):
    policy = parse_online_judge_config(
        _ENABLED.replace("deepseek-v4-pro", model)
        + "  max_concurrency: 7\n  daily_max_calls: 100\n"
    )
    assert policy.model == model and policy.max_concurrency == 7
    assert policy.daily_max_calls == 100
    with pytest.raises(ValidationError):
        policy.model = "unapproved"


def test_large_main_yaml_and_existing_evaluation_fields_are_accepted():
    policy = parse_online_judge_config("# " + "x" * 9000 + "\n" + _MAIN)
    assert policy.model == "deepseek-v4-pro"
    assert policy.max_concurrency == 2
    assert policy.daily_max_calls == 100


@pytest.mark.parametrize(
    "invalid",
    [
        "evaluations: [synthetic-secret",
        "evaluations: []",
        _ENABLED + "evaluations: {enabled: false}",
        _ENABLED + "  enabled: false",
        _ENABLED + "  judge_model: deepseek-v4-flash",
        _ENABLED + "  api_key: synthetic-secret",
        _ENABLED + "  fallback_alias: some-alias",
        _ENABLED + "  base_url: https://example.invalid",
        _ENABLED + "  max_concurrency: true",
        _ENABLED + "  max_concurrency: 0",
        _ENABLED + "  max_concurrency: 33",
        _ENABLED + "  daily_max_calls: 1.5",
        _ENABLED + "  daily_max_calls: -1",
        _ENABLED + "  daily_max_calls: 0",
        _ENABLED + "  daily_max_calls: '3'",
        _ENABLED + "  daily_max_calls: true",
        _ENABLED.replace("true", "yes"),
        _ENABLED.replace("true", "'true'"),
        _ENABLED.replace("deepseek-v4-pro", "qwen-test"),
        _ENABLED.replace("deepseek-v4-pro", "vendor/deepseek-v4-pro"),
    ],
)
def test_invalid_publication_does_not_leak_details(invalid):
    with pytest.raises(ValueError, match="^Invalid online judge configuration$") as error:
        parse_online_judge_config(invalid)
    assert error.value.__context__ is None


@pytest.mark.asyncio
async def test_only_the_main_data_id_controls_online_model(integration, caplog):
    client, config = integration.config_client, integration.config
    assert config.ONLINE_JUDGE_MODEL is None
    client.get_config.return_value = ""
    await integration.watch_online_judge()
    await integration.watch_online_judge()
    param = client.get_config.await_args.args[0]
    assert (param.data_id, param.group) == (_DATA_ID, "APP")
    callback = client.add_listener.await_args.args[2]
    client.add_listener.assert_awaited_once_with(_DATA_ID, "APP", callback)
    await callback("wrong", "APP", _DATA_ID, _ENABLED)
    await callback("test", "APP", "agent-voice-judge.yaml", _ENABLED)
    await callback("test", "APP", config.NACOS_GATEWAY_DATA_ID, _ENABLED)
    await callback("test", "other", _DATA_ID, _ENABLED)
    assert config.ONLINE_JUDGE_MODEL is None
    await callback(*_SCOPE, _ENABLED)
    old = config.ONLINE_JUDGE_POLICY
    assert config.ONLINE_JUDGE_MODEL == "deepseek-v4-pro"
    assert config.ONLINE_JUDGE_MAX_CONCURRENCY == 2
    await callback(*_SCOPE, _ENABLED + "  api_key: synthetic-secret")
    assert config.ONLINE_JUDGE_POLICY is old
    await callback(
        *_SCOPE,
        _ENABLED.replace("deepseek-v4-pro", "deepseek-v4.1-flash")
        + "  max_concurrency: 3\n  daily_max_calls: 5",
    )
    assert old.model == "deepseek-v4-pro"
    assert config.ONLINE_JUDGE_MODEL == "deepseek-v4.1-flash"
    assert config.ONLINE_JUDGE_MAX_CONCURRENCY == 3
    assert config.ONLINE_JUDGE_DAILY_MAX_CALLS == 5
    assert config.EVAL_MAX_CONCURRENCY == 2 and config.EVAL_JUDGE_MODEL == "offline-model"
    assert "ONLINE_JUDGE_POLICY" not in config.model_dump()
    for disabled in ("", "{}", "evaluations: {enabled: true}", "evaluations: {enabled: false}"):
        await callback(*_SCOPE, _ENABLED)
        await callback(*_SCOPE, disabled)
        assert config.ONLINE_JUDGE_MODEL is None
    await callback(*_SCOPE, _ENABLED)
    client.remove_listener.side_effect = RuntimeError("synthetic-secret")
    await integration.shutdown()
    await integration.shutdown()
    await callback(*_SCOPE, _ENABLED)
    assert config.ONLINE_JUDGE_MODEL is None
    client.remove_listener.assert_awaited_once_with(_DATA_ID, "APP", callback)
    assert "synthetic-secret" not in caplog.text


def test_main_yaml_authorizes_online_calls_but_environment_alone_does_not(integration, monkeypatch):
    config = integration.config
    monkeypatch.setenv("ONLINE_JUDGE_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("EVAL_ENABLED", "true")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "deepseek-v4-pro")
    assert Settings(_env_file=None, USE_FAKE_MODEL=True).ONLINE_JUDGE_MODEL is None
    nacos.apply_remote_settings(config, _MAIN)
    assert config.EVAL_ENABLED and config.EVAL_JUDGE_MODEL == "deepseek-v4-pro"
    assert config.EVAL_DAILY_MAX_CALLS == 100
    assert config.ONLINE_JUDGE_POLICY == parse_online_judge_config(_MAIN)
    assert config.EVAL_DATASET_PREFIX == "voice-eval"
    assert config.EVAL_PASS_K == 3
    assert config.EVAL_VLM_JUDGE_MODEL == "qwen-vl-max"
    assert config.RAG_TOP_K == 7
    with pytest.raises(ValueError, match="Unknown"):
        nacos.apply_remote_settings(config, "ONLINE_JUDGE_MODEL: deepseek-v4-pro")
    with pytest.raises(ValueError, match="Unknown"):
        nacos.apply_remote_settings(config, "ONLINE_JUDGE_POLICY: {model: deepseek-v4-pro}")


@pytest.mark.asyncio
async def test_one_shot_reads_main_once_without_subscribing(integration):
    client, config = integration.config_client, integration.config
    client.get_config.return_value = _ENABLED
    await integration.watch_online_judge(watch=False)
    client.get_config.assert_awaited_once()
    assert client.get_config.await_args.args[0].data_id == _DATA_ID
    assert config.ONLINE_JUDGE_MODEL == "deepseek-v4-pro"
    snapshot = config.ONLINE_JUDGE_POLICY
    await integration.shutdown()
    assert config.ONLINE_JUDGE_POLICY is snapshot
    client.add_listener.assert_not_called()
    client.remove_listener.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ids",
    [(_DATA_ID,), (_DATA_ID, "agent-service-toolkit.yaml"), ("custom.yaml",)],
)
@pytest.mark.parametrize("watch", [False, True])
async def test_bootstrap_reuses_resolved_main_and_only_hot_swaps_the_judge(
    integration, monkeypatch, ids, watch
):
    client, config = integration.config_client, integration.config
    config.NACOS_CONFIG_DATA_ID = ids[0]
    client.get_config.side_effect = [""] * (len(ids) - 1) + [_MAIN]
    monkeypatch.setattr(integration, "_client_config", Mock())
    monkeypatch.setattr(
        nacos.NacosConfigService, "create_config_service", AsyncMock(return_value=client)
    )
    monkeypatch.setattr(integration, "load_remote_prompts", AsyncMock())
    monkeypatch.setattr(integration, "load_remote_skills", AsyncMock())
    await integration.load_remote_config()
    assert config.ONLINE_JUDGE_POLICY == parse_online_judge_config(_MAIN)
    if watch:
        await integration.watch_online_judge()
        callback = client.add_listener.await_args.args[2]
        client.add_listener.assert_awaited_once_with(ids[-1], "APP", callback)
        changed = (
            _MAIN.replace("deepseek-v4-pro", "deepseek-v4.1-flash")
            .replace("daily_max_calls: 100", "daily_max_calls: 5")
            .replace("top_k: 7", "top_k: 9")
            .replace("pass_k: 3", "pass_k: 1")
        )
        await callback("test", "APP", ids[-1], changed)
        assert config.ONLINE_JUDGE_MODEL == "deepseek-v4.1-flash"
        assert config.ONLINE_JUDGE_DAILY_MAX_CALLS == 5
        assert config.RAG_TOP_K == 7 and config.EVAL_PASS_K == 3
    else:
        client.add_listener.assert_not_called()
    assert tuple(call.args[0].data_id for call in client.get_config.await_args_list) == ids
    await integration.shutdown()
    if watch:
        client.remove_listener.assert_awaited_once_with(ids[-1], "APP", callback)
        assert config.ONLINE_JUDGE_MODEL is None
    else:
        assert config.ONLINE_JUDGE_MODEL == "deepseek-v4-pro"


@pytest.mark.asyncio
async def test_initial_read_primes_sdk_cache_and_newer_disable_wins(integration):
    client = integration.config_client

    async def subscribe(data_id, group, callback):
        client.get_config.assert_awaited_once()
        await callback(*_SCOPE, "")

    client.get_config.return_value = _ENABLED
    client.add_listener.side_effect = subscribe
    await integration.watch_online_judge()
    assert integration.config.ONLINE_JUDGE_MODEL is None
    await integration.shutdown()


@pytest.mark.asyncio
async def test_failed_subscribe_can_be_retried_without_enabling_unwatched_model(
    integration, caplog
):
    client = integration.config_client
    client.get_config.return_value = _ENABLED
    client.add_listener.side_effect = [RuntimeError("synthetic-secret"), None]
    await integration.watch_online_judge()
    stale = client.add_listener.await_args.args[2]
    assert integration.config.ONLINE_JUDGE_MODEL is None
    await integration.watch_online_judge()
    await stale(*_SCOPE, "")
    assert integration.config.ONLINE_JUDGE_MODEL == "deepseek-v4-pro"
    assert "synthetic-secret" not in caplog.text
    await integration.shutdown()


@pytest.mark.asyncio
async def test_offline_or_malformed_judge_does_not_block_voice_startup(integration, caplog):
    client = integration.config_client
    client.get_config.side_effect = RuntimeError("synthetic-secret")
    await integration.watch_online_judge()
    assert integration.config.ONLINE_JUDGE_MODEL is None
    callback = client.add_listener.await_args.args[2]
    await callback(*_SCOPE, _ENABLED)
    assert integration.config.ONLINE_JUDGE_MODEL == "deepseek-v4-pro"
    assert "synthetic-secret" not in caplog.text
    await integration.shutdown()


@pytest.mark.asyncio
async def test_shutdown_during_parse_cannot_reactivate_judging(integration, monkeypatch):
    client = integration.config_client
    client.get_config.return_value = ""
    await integration.watch_online_judge()
    callback = client.add_listener.await_args.args[2]
    started, resume = asyncio.Event(), asyncio.Event()

    async def pause_parse(func, *args):
        started.set()
        await resume.wait()
        return func(*args)

    monkeypatch.setattr(nacos.asyncio, "to_thread", pause_parse)
    async with asyncio.TaskGroup() as group:
        group.create_task(callback(*_SCOPE, _ENABLED))
        await asyncio.wait_for(started.wait(), timeout=2)
        await integration.shutdown()
        resume.set()
    assert integration.config.ONLINE_JUDGE_MODEL is None
