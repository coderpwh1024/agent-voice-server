import os
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

import pytest
from pydantic import SecretStr
from v2.nacos.ai.model.prompt.prompt import Prompt

import app.core.nacos as nacos
from app.core.settings import Settings
from app.core.speech import voice_options


def test_file_upload_settings_map_from_nacos() -> None:
    config = nacos.Settings(_env_file=None, USE_FAKE_MODEL=True)
    nacos.apply_remote_settings(
        config, "storage:\n  files:\n    enabled: true\n    max_bytes: 1048576\n"
    )
    assert config.FILE_UPLOAD_ENABLED is True
    assert config.FILE_UPLOAD_MAX_BYTES == 1048576


def test_langfuse_settings_prefer_nacos_observability_group(monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://environment.example")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "environment-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "environment-secret")
    config = Settings(_env_file=None, USE_FAKE_MODEL=True)
    assert config.LANGFUSE_HOST == "https://environment.example/"

    nacos.apply_remote_settings(
        config,
        """observability:
  langfuse:
    enabled: true
    base_url: http://127.0.0.1:3000
    public_key: example-public
    secret_key: example-secret
""",
    )

    assert config.LANGFUSE_TRACING is True
    assert config.LANGFUSE_HOST == "http://127.0.0.1:3000/"
    assert config.LANGFUSE_PUBLIC_KEY == SecretStr("example-public")
    assert config.LANGFUSE_SECRET_KEY == SecretStr("example-secret")


def test_langfuse_extended_and_evaluations_nacos_settings() -> None:
    config = Settings(_env_file=None, USE_FAKE_MODEL=True)
    nacos.apply_remote_settings(
        config,
        """observability:
  langfuse:
    enabled: true
    base_url: http://127.0.0.1:3000
    public_key: example-public
    secret_key: example-secret
    environment: staging
    trace_voice: false
    trace_memory: true
    trace_async_jobs: false
    prompt_metadata_enabled: false
    online_scoring: false
evaluations:
  enabled: true
  dataset_prefix: voice-eval
  judge_model: qwen3.8-flash
  vlm_judge_model: qwen-vl-max
  max_concurrency: 6
  upload_to_langfuse: false
  allow_live_media_generation: false
  pass_k: 3
""",
    )

    assert config.LANGFUSE_ENVIRONMENT == "staging"
    assert config.LANGFUSE_TRACE_VOICE is False
    assert config.LANGFUSE_TRACE_MEMORY is True
    assert config.LANGFUSE_TRACE_ASYNC_JOBS is False
    assert config.LANGFUSE_PROMPT_METADATA_ENABLED is False
    assert config.LANGFUSE_ONLINE_SCORING is False
    assert config.EVAL_ENABLED is True
    assert config.EVAL_DATASET_PREFIX == "voice-eval"
    assert config.EVAL_JUDGE_MODEL == "qwen3.8-flash"
    assert config.EVAL_VLM_JUDGE_MODEL == "qwen-vl-max"
    assert config.EVAL_MAX_CONCURRENCY == 6
    assert config.EVAL_UPLOAD_TO_LANGFUSE is False
    assert config.EVAL_ALLOW_LIVE_MEDIA_GENERATION is False
    assert config.EVAL_PASS_K == 3


def test_image_settings_follow_nacos_provider_and_feature_sections() -> None:
    config = nacos.Settings(_env_file=None, USE_FAKE_MODEL=True)
    nacos.apply_remote_settings(
        config,
        """image:
  enabled: true
  max_active_tasks: 3
  max_active_tasks_per_user: 1
  loop:
    max_edits: 4
models:
  dashscope:
    image:
      api_base_url: https://workspace-example.cn-beijing.maas.aliyuncs.com/api/v1
      api_key: example-image-key
      model: qwen-image-3.0-pro
""",
    )
    assert config.IMAGE_ENABLED is True
    assert config.IMAGE_MAX_ACTIVE_TASKS == 3
    assert config.IMAGE_MAX_ACTIVE_TASKS_PER_USER == 1
    assert config.IMAGE_LOOP_MAX_EDITS == 4
    assert config.IMAGE_MODEL == "qwen-image-3.0-pro"
    assert config.IMAGE_API_BASE_URL.endswith("cn-beijing.maas.aliyuncs.com/api/v1")
    assert config.IMAGE_API_KEY == SecretStr("example-image-key")


@pytest.mark.parametrize("max_edits", [0, 6])
def test_given_loop_limit_must_be_in_supported_range(max_edits: int) -> None:
    config = Settings(_env_file=None, USE_FAKE_MODEL=True)
    with pytest.raises(ValueError, match="IMAGE_LOOP_MAX_EDITS"):
        nacos.apply_remote_settings(config, f"image:\n  loop:\n    max_edits: {max_edits}\n")
    assert config.IMAGE_LOOP_MAX_EDITS == 5


def test_nacos_rejects_removed_local_memory_section_and_maps_layered_memory() -> None:
    config = nacos.Settings(_env_file=None, USE_FAKE_MODEL=True)
    with pytest.raises(ValueError, match="Unknown Nacos memory settings: local"):
        nacos.apply_remote_settings(
            config,
            """memory:
  local:
    enabled: false
""",
        )
    nacos.apply_remote_settings(
        config,
        """memory:
  layered:
    enabled: false
    search_timeout_seconds: 1.2
""",
    )
    assert config.LAYERED_MEMORY_ENABLED is False
    assert config.LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS == 1.2


def test_voice_location_timeout_is_loaded_from_nacos() -> None:
    config = nacos.Settings(_env_file=None, USE_FAKE_MODEL=True)
    nacos.apply_remote_settings(config, "voice:\n  session:\n    location_timeout_seconds: 40\n")
    assert config.VOICE_LOCATION_TIMEOUT_SECONDS == 40


@pytest.fixture(autouse=True)
def ai_client(monkeypatch, chat_prompts):
    client = AsyncMock()
    templates = chat_prompts.model_dump()
    keys = nacos.Settings(_env_file=None, USE_FAKE_MODEL=True).CHAT_PROMPT_KEYS.model_dump()
    by_key = {key: templates[name] for name, key in keys.items()}
    client.get_prompt.side_effect = lambda param: Prompt(
        promptKey=param.prompt_key, version="1.0.0", template=by_key[param.prompt_key]
    )
    monkeypatch.setattr(nacos.NacosAIService, "create_ai_service", AsyncMock(return_value=client))
    return client


def make_settings(**overrides) -> Settings:
    return Settings(USE_FAKE_MODEL=True, _env_file=None, **overrides)


@pytest.mark.asyncio
async def test_email_skill_downloads_published_version_and_rejects_bad_archive(ai_client):
    config = make_settings(
        NACOS_ENABLED=True, EMAIL_SKILL_ENABLED=True, EMAIL_SKILL_VERSION="1.0.0"
    )
    integration = nacos.NacosIntegration(config)
    integration.ai_client = ai_client
    buffer = BytesIO()
    with ZipFile(buffer, "w") as package:
        package.writestr("SKILL.md", Path("skills/send-current-user-email/SKILL.md").read_text())
    ai_client.download_skill_zip.return_value = buffer.getvalue()
    await integration.load_remote_skills()
    assert config.email_skill.name == "send-current-user-email"
    param = ai_client.download_skill_zip.await_args.args[0]
    assert param.version == "1.0.0" and param.label is None
    ai_client.download_skill_zip.return_value = b"invalid"
    with pytest.raises(ValueError):
        await integration.load_remote_skills()
    assert config.email_skill is None


def test_email_skill_settings_map_from_nacos():
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        "skills:\n  email:\n    enabled: true\n    version: '1.0.0'\n    label: stable\n    timeout_seconds: 15\n    timezone: Asia/Shanghai\n",
    )
    assert config.EMAIL_SKILL_ENABLED
    assert config.EMAIL_SKILL_VERSION == "1.0.0"
    assert config.EMAIL_SKILL_LABEL == "stable"
    assert config.EMAIL_SKILL_TIMEOUT_SECONDS == 15
    assert config.EMAIL_SKILL_TIMEZONE == "Asia/Shanghai"


@pytest.mark.asyncio
async def test_video_skill_downloads_pinned_version_and_fails_closed(ai_client):
    config = make_settings(
        NACOS_ENABLED=True,
        VIDEO_ENABLED=True,
        VIDEO_SKILL_ENABLED=True,
        VIDEO_SKILL_VERSION="1.0.0",
    )
    integration = nacos.NacosIntegration(config)
    integration.ai_client = ai_client
    buffer = BytesIO()
    with ZipFile(buffer, "w") as package:
        package.writestr("SKILL.md", Path("skills/manage-user-videos/SKILL.md").read_text())
    ai_client.download_skill_zip.return_value = buffer.getvalue()
    await integration.load_remote_skills()
    assert config.video_skill.name == "manage-user-videos"
    param = ai_client.download_skill_zip.await_args.args[0]
    assert param.version == "1.0.0" and param.label is None
    ai_client.download_skill_zip.return_value = b"invalid"
    with pytest.raises(ValueError):
        await integration.load_remote_skills()
    assert config.video_skill is None


def test_video_skill_settings_map_from_nacos():
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        "skills:\n  video:\n    enabled: true\n    version: '1.0.0'\n    label: stable\n    timeout_seconds: 15\n",
    )
    assert config.VIDEO_SKILL_ENABLED and config.VIDEO_SKILL_VERSION == "1.0.0"
    assert config.VIDEO_SKILL_LABEL == "stable" and config.VIDEO_SKILL_TIMEOUT_SECONDS == 15


@pytest.mark.asyncio
async def test_video_skill_requires_nacos_and_video_service():
    config = make_settings(VIDEO_SKILL_ENABLED=True, VIDEO_ENABLED=True, NACOS_ENABLED=False)
    with pytest.raises(ValueError, match="Nacos"):
        await nacos.NacosIntegration(config).load_remote_config()
    config.NACOS_ENABLED = True
    config.VIDEO_ENABLED = False
    with pytest.raises(ValueError, match="视频服务"):
        await nacos.NacosIntegration(config).load_remote_skills()


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "label"), [("1.0.0", None), (None, "stable")])
async def test_image_skill_loads_published_selector_and_rejects_bad_archive(
    ai_client, version, label
) -> None:
    config = make_settings(NACOS_ENABLED=True, IMAGE_ENABLED=True)
    nacos.apply_remote_settings(
        config,
        "skills:\n  image:\n    enabled: true\n    label: stable\n    timeout_seconds: 15\n"
        + (f"    version: '{version}'\n" if version else ""),
    )
    assert config.IMAGE_SKILL_TIMEOUT_SECONDS == 15
    integration = nacos.NacosIntegration(config)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as package:
        package.write(Path("skills/manage-user-images/SKILL.md"), "manage-user-images/SKILL.md")
    ai_client.download_skill_zip.return_value = buffer.getvalue()
    await integration.load_remote_skills()
    assert config.image_skill is not None
    assert "image_voice_operation" in config.image_skill.instructions
    param = ai_client.download_skill_zip.await_args.args[0]
    assert (param.skill_name, param.version, param.label) == ("manage-user-images", version, label)
    ai_client.download_skill_zip.return_value = b"invalid"
    with pytest.raises(ValueError):
        await integration.load_remote_skills()
    assert config.image_skill is None


@pytest.mark.asyncio
async def test_image_skill_requires_nacos_and_image_service(ai_client) -> None:
    config = make_settings(IMAGE_SKILL_ENABLED=True, IMAGE_ENABLED=True, NACOS_ENABLED=False)
    with pytest.raises(ValueError, match="Nacos"):
        await nacos.NacosIntegration(config).load_remote_config()
    config.NACOS_ENABLED = True
    config.IMAGE_ENABLED = False
    with pytest.raises(ValueError, match="图像服务"):
        await nacos.NacosIntegration(config).load_remote_skills()
    ai_client.download_skill_zip.assert_not_awaited()


@pytest.mark.asyncio
async def test_prompt_sdk_loads_all_published_templates(ai_client, chat_prompts, tmp_path) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    integration = nacos.NacosIntegration(config)
    try:
        await integration.load_remote_prompts()
        assert config.chat_prompts == chat_prompts
        requests = [call.args[0] for call in ai_client.get_prompt.await_args_list]
        assert [request.prompt_key for request in requests] == list(
            config.CHAT_PROMPT_KEYS.model_dump().values()
        )
        assert all(request.label == "latest" for request in requests)
    finally:
        await integration.shutdown()
    ai_client.shutdown.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        Prompt(),
        Prompt(promptKey="wrong", version="1.0.0", template="rules"),
        Prompt(promptKey="chat-memory-status", template="rules {status}"),
        Prompt(promptKey="chat-memory-status", version="1.0.0", template=""),
        Prompt(promptKey="chat-memory-status", version="1.0.0", template=" \n "),
    ],
)
async def test_invalid_prompt_never_installs_partial_templates(
    ai_client, chat_prompts, tmp_path, invalid
) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    config.chat_prompts = chat_prompts
    original = ai_client.get_prompt.side_effect
    ai_client.get_prompt.side_effect = lambda param: (
        invalid if param.prompt_key == "chat-memory-status" else original(param)
    )
    integration = nacos.NacosIntegration(config)
    try:
        with pytest.raises((RuntimeError, ValueError)):
            await integration.load_remote_prompts()
        assert config.chat_prompts is chat_prompts
    finally:
        await integration.shutdown()


@pytest.mark.asyncio
async def test_prompt_provider_failure_does_not_fall_back(ai_client, tmp_path) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    ai_client.get_prompt.side_effect = ConnectionError("unavailable")
    integration = nacos.NacosIntegration(config)
    try:
        with pytest.raises(ConnectionError):
            await integration.load_remote_prompts()
        with pytest.raises(RuntimeError, match="Nacos Prompt"):
            _ = config.chat_prompts
    finally:
        await integration.shutdown()


@pytest.mark.asyncio
async def test_disabled_nacos_does_not_load_prompts(ai_client) -> None:
    config = make_settings(NACOS_ENABLED=False)
    integration = nacos.NacosIntegration(config)
    await integration.load_remote_prompts()
    ai_client.get_prompt.assert_not_awaited()
    with pytest.raises(RuntimeError, match="Nacos Prompt"):
        _ = config.chat_prompts


def test_prompt_references_are_configured_without_yaml_templates() -> None:
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        "prompts:\n  label: stable\n  keys:\n    chat_system: custom-chat-system\n",
    )
    assert config.CHAT_PROMPT_LABEL == "stable"
    assert config.CHAT_PROMPT_KEYS.chat_system == "custom-chat-system"
    assert config.CHAT_PROMPT_KEYS.memory_status_template == "chat-memory-status"


def test_prompt_templates_cannot_be_supplied_as_main_yaml() -> None:
    with pytest.raises(ValueError, match="Unknown Nacos settings: prompt"):
        nacos.apply_remote_settings(make_settings(), "prompt:\n  chat_system: rules\n")


def test_apply_remote_settings_validates_and_updates_shared_settings() -> None:
    config = make_settings(RAG_TOP_K=5)

    updated = nacos.apply_remote_settings(
        config,
        "RAG_TOP_K: 9\nRAG_COLLECTION_NAME: nacos-collection\n",
    )

    assert updated == ["RAG_COLLECTION_NAME", "RAG_TOP_K"]
    assert config.RAG_TOP_K == 9
    assert config.RAG_COLLECTION_NAME == "nacos-collection"


def test_nacos_bootstrap_loads_model_provider_from_remote_config() -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = Settings(
            _env_file=None,
            NACOS_ENABLED=True,
            NACOS_CONFIG_DATA_ID="agent-service-toolkit.yaml",
        )

    nacos.apply_remote_settings(
        config,
        "models:\n  dashscope:\n    default_model: qwen3.8-flash\n    api_key: remote-key\n",
    )

    assert config.DASHSCOPE_API_KEY == SecretStr("remote-key")
    assert config.DEFAULT_MODEL == "qwen3.8-flash"
    assert config.AVAILABLE_MODELS == {"qwen3.8-flash"}


def test_nacos_dashscope_requires_configured_model_without_hardcoded_fallback() -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = Settings(
            _env_file=None,
            NACOS_ENABLED=True,
            NACOS_CONFIG_DATA_ID="agent-service-toolkit.yaml",
        )

    with pytest.raises(ValueError, match="models.dashscope.default_model"):
        nacos.apply_remote_settings(config, "DASHSCOPE_API_KEY: remote-key\n")


def test_nacos_loads_dynamic_dashscope_chat_models() -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = Settings(
            _env_file=None,
            NACOS_ENABLED=True,
            NACOS_CONFIG_DATA_ID="agent-service-toolkit.yaml",
        )
    nacos.apply_remote_settings(
        config,
        """models:
  chat:
    timeout_seconds: 35
  dashscope:
    default_model: qwen3.8-flash
    fallback_model: qwen-custom-next
    models:
      - qwen3.8-flash
      - qwen-custom-next
    api_key: test-key
""",
    )
    assert config.DEFAULT_MODEL == "qwen3.8-flash"
    assert config.AVAILABLE_MODELS == {"qwen3.8-flash", "qwen-custom-next"}
    assert config.DASHSCOPE_FALLBACK_MODEL == "qwen-custom-next"
    assert config.CHAT_MODEL_TIMEOUT_SECONDS == 35
    with pytest.raises(ValueError, match="DASHSCOPE_FALLBACK_MODEL"):
        nacos.apply_remote_settings(config, "DASHSCOPE_MODELS: [qwen3.8-flash]")
    assert config.DASHSCOPE_MODELS == ["qwen3.8-flash", "qwen-custom-next"]


def test_dashscope_group_overrides_local_models_and_preserves_business_settings() -> None:
    with patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "local-key",
            "DEFAULT_MODEL": "qwen3.8-max",
        },
        clear=True,
    ):
        config = Settings(_env_file=None, NACOS_ENABLED=True)
    nacos.apply_remote_settings(
        config,
        """models:
  dashscope:
    default_model: qwen3.8-flash
    api_key: remote-key
    base_url: https://models.example.com/compatible-mode/v1
    embedding_model: shared-embedding
    realtime:
      url: wss://models.example.com/realtime
      proxy: null
      stt_model: qwen-audio-3.1-asr-flash-streaming
      tts_model: custom-tts
      tts_protocol: inference
      stt_url: wss://models.example.com/asr
      tts_url: wss://models.example.com/tts
      voices_model: custom-tts
      voices:
        - id: custom-voice
          name: Custom voice
          languages: [zh]
      upstream_timeout: 15
    video:
      api_base_url: https://models.example.com/api/v1
memory:
  layered:
    enabled: true
    max_context_chars: 4000
voice:
  enabled: true
  session:
    max_sessions: 12
""",
    )
    assert config.DEFAULT_MODEL == "qwen3.8-flash"
    assert config.AVAILABLE_MODELS == {"qwen3.8-flash"}
    assert config.DASHSCOPE_API_KEY == SecretStr("remote-key")
    assert config.DASHSCOPE_BASE_URL == "https://models.example.com/compatible-mode/v1"
    assert config.DASHSCOPE_EMBEDDING_MODEL == "shared-embedding"
    assert config.VOICE_REALTIME_URL == "wss://models.example.com/realtime"
    assert config.VOICE_REALTIME_PROXY is None
    assert config.VOICE_REALTIME_TTS_MODEL == "custom-tts"
    assert config.VOICE_REALTIME_TTS_PROTOCOL == "inference"
    assert config.VOICE_REALTIME_STT_URL == "wss://models.example.com/asr"
    assert config.VOICE_REALTIME_TTS_URL == "wss://models.example.com/tts"
    assert voice_options(config)[0].id == "custom-voice"
    assert config.VOICE_UPSTREAM_TIMEOUT == 15
    assert config.VIDEO_API_BASE_URL == "https://models.example.com/api/v1"
    assert config.LAYERED_MEMORY_ENABLED is True
    assert config.LAYERED_MEMORY_MAX_CONTEXT_CHARS == 4000
    assert config.VOICE_MAX_SESSIONS == 12


@pytest.mark.parametrize(
    ("grouped", "legacy", "field"),
    [
        (
            "default_model: qwen4-max",
            "DEFAULT_MODEL: qwen3.8-max",
            "DEFAULT_MODEL",
        ),
        (
            "realtime:\n      tts_model: new-tts",
            "voice:\n  realtime:\n    tts_model: old-tts",
            "VOICE_REALTIME_TTS_MODEL",
        ),
        (
            "video:\n      api_base_url: https://new.example.com",
            "video:\n  api_base_url: https://old.example.com",
            "VIDEO_API_BASE_URL",
        ),
    ],
)
@pytest.mark.parametrize("legacy_first", [False, True])
def test_dashscope_group_rejects_conflicting_aliases_without_partial_updates(
    grouped: str, legacy: str, field: str, legacy_first: bool
) -> None:
    config = make_settings()
    before = config.model_dump()
    sections = [f"models:\n  dashscope:\n    {grouped}\n", legacy + "\n"]
    if legacy_first:
        sections.reverse()
    with pytest.raises(ValueError, match=f"conflicts with {field}"):
        nacos.apply_remote_settings(config, "".join(sections))
    assert config.model_dump() == before


def test_dashscope_group_accepts_matching_legacy_aliases() -> None:
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        """models:
  dashscope:
    default_model: qwen4-max
    realtime:
      tts_model: qwen-audio-3.1-tts-flash
DEFAULT_MODEL: qwen4-max
voice:
  realtime:
    tts_model: qwen-audio-3.1-tts-flash
""",
    )
    assert config.DEFAULT_MODEL == "qwen4-max"
    assert config.VOICE_REALTIME_TTS_MODEL == "qwen-audio-3.1-tts-flash"


def test_wake_configuration_supports_greeting_and_confirmation_timeout() -> None:
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        """voice:
  wake:
    word: 小美，小美
    greeting: 我在，请讲。
    pre_roll_ms: 2200
    confirm_seconds: 8
""",
    )
    assert config.VOICE_WAKE_WORD == "小美小美"
    assert config.VOICE_WAKE_GREETING == "我在，请讲。"
    assert config.VOICE_WAKE_PRE_ROLL_MS == 2200
    assert config.VOICE_WAKE_CONFIRM_SECONDS == 8


def test_nacos_remote_config_must_resolve_model_provider() -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = Settings(
            _env_file=None,
            NACOS_ENABLED=True,
            NACOS_CONFIG_DATA_ID="agent-service-toolkit.yaml",
        )

    with pytest.raises(ValueError, match="At least one LLM API key must be provided"):
        nacos.apply_remote_settings(config, "RAG_TOP_K: 7\n")


def test_nacos_voice_catalog_and_protocol_overrides_are_applied() -> None:
    config = make_settings()
    updated = nacos.apply_remote_settings(
        config,
        "voice:\n  enabled: true\n  realtime:\n    stt_model: qwen-audio-3.1-asr-flash-message\n    tts_model: custom-tts\n    tts_protocol: inference\n    stt_url: wss://speech.example.com/asr\n    tts_url: wss://speech.example.com/tts\n    voices_model: old-model\n    voice_catalog:\n      custom-tts:\n        - id: custom-voice\n          name: 自定义音色\n          languages: [zh]\n",
    )
    assert config.VOICE_REALTIME_TTS_PROTOCOL == "inference"
    assert config.VOICE_REALTIME_STT_URL == "wss://speech.example.com/asr"
    assert config.VOICE_REALTIME_TTS_URL == "wss://speech.example.com/tts"
    assert "VOICE_REALTIME_VOICE_CATALOG" in updated
    assert voice_options(config)[0].id == "custom-voice"
    assert voice_options(config)[0].languages == ["zh"]


def test_nacos_voice_noise_and_input_filter_settings_are_validated() -> None:
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        "voice:\n  vad:\n    threshold: 0.35\n    model: far_field_meeting_16k\n"
        "  input_filter:\n    min_speech_ms: 100\n    min_active_ms: 60\n    rms_dbfs: -60\n",
    )
    assert config.VOICE_VAD_THRESHOLD == 0.35
    assert config.VOICE_ASR_VAD_MODEL == "far_field_meeting_16k"
    assert config.VOICE_INPUT_MIN_SPEECH_MS == 100
    assert config.VOICE_INPUT_MIN_ACTIVE_MS == 60
    assert config.VOICE_INPUT_RMS_DBFS == -60


def test_nested_nacos_config_maps_sections_to_settings() -> None:
    config = make_settings()

    updated = nacos.apply_remote_settings(
        config,
        """models:
  dashscope:
    api_key: remote-key
authentication:
  email:
    enabled: true
storage:
  redis:
    url: redis://remote:6379/0
voice:
  enabled: true
  llm:
    enable_thinking: true
  realtime:
    voices:
      - Cherry
  session:
    max_sessions: 12
  vad:
    silence_ms: 750
rag:
  top_k: 9
""",
    )

    assert updated == [
        "DASHSCOPE_API_KEY",
        "EMAIL_AUTH_ENABLED",
        "RAG_TOP_K",
        "REDIS_URL",
        "VOICE_ENABLED",
        "VOICE_LLM_ENABLE_THINKING",
        "VOICE_MAX_SESSIONS",
        "VOICE_REALTIME_VOICES",
        "VOICE_VAD_SILENCE_MS",
    ]
    assert config.DASHSCOPE_API_KEY == SecretStr("remote-key")
    assert config.EMAIL_AUTH_ENABLED is True
    assert config.REDIS_URL == SecretStr("redis://remote:6379/0")
    assert config.VOICE_ENABLED is True
    assert config.VOICE_LLM_ENABLE_THINKING is True
    assert [voice.id for voice in config.VOICE_REALTIME_VOICES] == ["Cherry"]
    assert config.VOICE_REALTIME_VOICES[0].name == "Cherry"
    assert config.VOICE_MAX_SESSIONS == 12
    assert config.VOICE_VAD_SILENCE_MS == 750
    assert config.RAG_TOP_K == 9


def test_complete_nested_nacos_yaml_is_accepted() -> None:
    config = make_settings()

    updated = nacos.apply_remote_settings(
        config,
        """models:
  dashscope:
    api_key: remote-key
    base_url: https://dashscope.example.com/v1
    embedding_model: embedding-model
authentication:
  admin_secret: remote-admin-secret
  service_account_id: 0
  app_token:
    secret: remote-app-token-secret-at-least-32-characters
    ttl_seconds: 1296000
  email:
    enabled: true
    smtp:
      host: smtp.example.com
      port: 465
      username: mailer@example.com
      password: remote-password
      from_email: mailer@example.com
      use_tls: false
      use_ssl: true
storage:
  database_type: postgres
  redis:
    url: redis://remote:6379/0
  postgres:
    user: remote-user
    password: remote-password
    host: remote-postgres
    port: 5432
    database: agent_service
    application_name: agent-service-toolkit
    pool:
      min_connections: 1
      max_connections: 1
  qiniu:
    ak: qiniu-access-key
    sk: qiniu-secret-key
    bucket_name: agent-service-toolkit-avatars
    public_base_url: https://cdn.example.com
    upload_token_ttl_seconds: 3600
    avatar_max_bytes: 5242880
rag:
  collection_name: remote-collection
  top_k: 5
voice:
  enabled: true
  realtime:
    url: wss://dashscope.example.com/realtime
    proxy: null
    stt_model: realtime-stt
    tts_model: realtime-tts
    stt_protocol: realtime
    tts_protocol: realtime
    voices_model: realtime-tts
    voices:
      - id: Cherry
        name: 芊悦
        description: 阳光积极、亲切自然
      - id: Serena
        name: 苏瑶
        description: 温柔自然
    upstream_timeout: 30
  session:
    max_sessions: 8
    duration_seconds: 1800
    idle_seconds: 120
    queue_size: 64
  vad:
    silence_ms: 500
    threshold: 0.2
""",
        required_fields=nacos._REMOTE_STORAGE_FIELDS,
    )

    assert "VOICE_ENABLED" in updated
    assert config.VOICE_ENABLED is True
    assert [voice.id for voice in config.VOICE_REALTIME_VOICES] == ["Cherry", "Serena"]
    assert config.VOICE_REALTIME_VOICES[0].name == "芊悦"
    assert config.VOICE_REALTIME_VOICES[1].description == "温柔自然"
    assert config.POSTGRES_DB == "agent_service"
    assert config.QINIU_ACCESS_KEY == SecretStr("qiniu-access-key")
    assert config.QINIU_SECRET_KEY == SecretStr("qiniu-secret-key")
    assert config.QINIU_BUCKET_NAME == "agent-service-toolkit-avatars"
    assert config.APP_TOKEN_TTL_SECONDS == 1_296_000


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("voice:\n  unknown: true\n", "Unknown Nacos voice settings"),
        (
            "models:\n  dashscope:\n    realtime:\n      unknown: true\n",
            "Unknown Nacos models.dashscope.realtime settings",
        ),
        (
            "models:\n  dashscope:\n    realtime: invalid\n",
            "Nacos models.dashscope.realtime must be a YAML mapping",
        ),
        (
            "voice:\n  enabled: true\nVOICE_ENABLED: false\n",
            "conflicts with VOICE_ENABLED",
        ),
    ],
)
def test_nested_nacos_config_rejects_invalid_sections(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        nacos.apply_remote_settings(make_settings(), content)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("- item", "YAML mapping"),
        ("UNKNOWN_SETTING: true", "Unknown Nacos settings"),
        ("APP_ENV: test", "bootstrap settings"),
        ("PORT: 9000", "bootstrap settings"),
        ("NACOS_SERVICE_NAME: other", "bootstrap settings"),
        ("1: value", "keys must be strings"),
    ],
)
def test_apply_remote_settings_rejects_invalid_payloads(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        nacos.apply_remote_settings(make_settings(), content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data_ids",
    [
        ("agent-voice.yaml",),
        ("agent-service-toolkit.yaml",),
        ("custom.yaml",),
        ("agent-voice.yaml", "agent-service-toolkit.yaml"),
        ("agent-service-toolkit.yaml", "agent-voice.yaml"),
    ],
)
async def test_load_remote_config(
    monkeypatch, tmp_path, ai_client, data_ids: tuple[str, ...]
) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_CONFIG_DATA_ID=data_ids[0],
        NACOS_GROUP_NAME="APP_GROUP",
        NACOS_STORAGE_CONFIG_REQUIRED=False,
        NACOS_USERNAME="nacos",
        NACOS_PASSWORD=SecretStr("secret"),
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    config_client = AsyncMock()
    config_client.get_config.side_effect = [""] * (len(data_ids) - 1) + ["RAG_TOP_K: 7\n"]
    create_config_service = AsyncMock(return_value=config_client)
    monkeypatch.setattr(
        nacos.NacosConfigService,
        "create_config_service",
        create_config_service,
    )

    integration = nacos.NacosIntegration(config)
    await integration.load_remote_config()

    assert config.RAG_TOP_K == 7
    requests = [call.args[0] for call in config_client.get_config.await_args_list]
    assert [(request.data_id, request.group) for request in requests] == [
        (data_id, "APP_GROUP") for data_id in data_ids
    ]
    assert ai_client.get_prompt.await_count == len(config.CHAT_PROMPT_KEYS.model_dump())
    client_config = create_config_service.await_args.args[0]
    assert client_config.server_list == ["127.0.0.1:8848"]
    assert client_config.username == "nacos"
    assert client_config.password == "secret"
    await integration.shutdown()
    config_client.shutdown.assert_awaited_once()


@pytest.mark.asyncio
async def test_nacos_bootstrap_loads_grouped_models_without_local_provider(
    monkeypatch, tmp_path
) -> None:
    with patch.dict(os.environ, {}, clear=True):
        config = Settings(
            _env_file=None,
            NACOS_ENABLED=True,
            NACOS_CONFIG_DATA_ID="agent-service-toolkit.yaml",
            NACOS_STORAGE_CONFIG_REQUIRED=False,
            NACOS_CACHE_DIR=str(tmp_path / "cache"),
            NACOS_LOG_DIR=str(tmp_path / "logs"),
        )
    assert config.DEFAULT_MODEL is None
    client = AsyncMock()
    client.get_config.return_value = (
        "models:\n  dashscope:\n    default_model: qwen3.8-flash\n    api_key: remote-key\n"
    )
    monkeypatch.setattr(
        nacos.NacosConfigService, "create_config_service", AsyncMock(return_value=client)
    )
    integration = nacos.NacosIntegration(config)
    try:
        await integration.load_remote_config()
        assert config.DEFAULT_MODEL == "qwen3.8-flash"
        assert config.AVAILABLE_MODELS == {"qwen3.8-flash"}
    finally:
        await integration.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data_id", "content", "error", "attempts"),
    [
        ("agent-voice.yaml", "", "unavailable", 2),
        ("agent-voice.yaml", "{", "valid YAML", 1),
        ("agent-voice.yaml", RuntimeError("unavailable"), "unavailable", 1),
        ("custom.yaml", "", "unavailable", 1),
    ],
)
async def test_nacos_config_failure_does_not_fall_back_to_local_provider(
    monkeypatch, tmp_path, data_id: str, content: str | RuntimeError, error: str, attempts: int
) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_CONFIG_DATA_ID=data_id,
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    client = AsyncMock()
    if isinstance(content, RuntimeError):
        client.get_config.side_effect = content
    else:
        client.get_config.return_value = content
    monkeypatch.setattr(
        nacos.NacosConfigService, "create_config_service", AsyncMock(return_value=client)
    )
    integration = nacos.NacosIntegration(config)
    try:
        exception_type = ValueError if error == "valid YAML" else RuntimeError
        with pytest.raises(exception_type, match=error):
            await integration.load_remote_config()
        assert client.get_config.await_count == attempts
    finally:
        await integration.shutdown()


@pytest.mark.asyncio
async def test_register_discover_and_deregister_service(monkeypatch, tmp_path) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_STORAGE_CONFIG_REQUIRED=False,
        NACOS_SERVICE_IP="10.0.0.7",
        NACOS_SERVICE_PORT=9000,
        NACOS_METADATA={"protocol": "http"},
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    naming_client = AsyncMock()
    naming_client.server_health.return_value = True
    naming_client.register_instance.return_value = True
    naming_client.deregister_instance.return_value = True
    naming_client.list_instances.return_value = []
    create_naming_service = AsyncMock(return_value=naming_client)
    monkeypatch.setattr(
        nacos.NacosNamingService,
        "create_naming_service",
        create_naming_service,
    )

    integration = nacos.NacosIntegration(config)
    await integration.register_service()
    assert await integration.list_instances("dependency") == []
    await integration.shutdown()

    registration = naming_client.register_instance.await_args.args[0]
    assert registration.service_name == "agent-service-toolkit"
    assert registration.ip == "10.0.0.7"
    assert registration.port == 9000
    assert registration.metadata == {"protocol": "http"}
    deregistration = naming_client.deregister_instance.await_args.args[0]
    assert deregistration.service_name == registration.service_name
    assert deregistration.ip == registration.ip
    assert deregistration.port == registration.port
    naming_client.shutdown.assert_awaited_once()


@pytest.mark.asyncio
async def test_register_fails_when_nacos_is_unavailable(monkeypatch, tmp_path) -> None:
    config = make_settings(
        NACOS_ENABLED=True,
        NACOS_STORAGE_CONFIG_REQUIRED=False,
        NACOS_CACHE_DIR=str(tmp_path / "cache"),
        NACOS_LOG_DIR=str(tmp_path / "logs"),
    )
    naming_client = AsyncMock()
    naming_client.server_health.return_value = False
    create_naming_service = AsyncMock(return_value=naming_client)
    monkeypatch.setattr(
        nacos.NacosNamingService,
        "create_naming_service",
        create_naming_service,
    )

    integration = nacos.NacosIntegration(config)
    with pytest.raises(RuntimeError, match="naming service is unavailable"):
        await integration.register_service()
    await integration.shutdown()
    naming_client.shutdown.assert_awaited_once()


def test_remote_storage_config_must_be_complete() -> None:
    config = make_settings()

    with pytest.raises(ValueError, match="POSTGRES_DB"):
        nacos.apply_remote_settings(
            config,
            "REDIS_URL: redis://remote:6379/0\n",
            required_fields=nacos._REMOTE_STORAGE_FIELDS,
        )


def test_apply_remote_settings_rejects_malformed_yaml() -> None:
    with pytest.raises(ValueError, match="valid YAML"):
        nacos.apply_remote_settings(make_settings(), "REDIS_URL: [")


def test_remote_email_settings_override_local_values() -> None:
    config = make_settings(
        APP_TOKEN_SECRET="local-token-secret-that-is-long-enough",
        SMTP_HOST="local-smtp",
        SMTP_PORT=587,
        SMTP_USERNAME="local@example.com",
        SMTP_PASSWORD="local-password",
        SMTP_FROM_EMAIL="local@example.com",
        SMTP_USE_TLS=True,
        SMTP_USE_SSL=False,
    )

    nacos.apply_remote_settings(
        config,
        """APP_TOKEN_SECRET: remote-token-secret-that-is-long-enough
SMTP_HOST: smtp.example.com
SMTP_PORT: 465
SMTP_USERNAME: mailer@example.com
SMTP_PASSWORD: remote-password
SMTP_FROM_EMAIL: mailer@example.com
SMTP_USE_TLS: false
SMTP_USE_SSL: true
""",
    )

    assert config.APP_TOKEN_SECRET == SecretStr("remote-token-secret-that-is-long-enough")
    assert config.SMTP_HOST == "smtp.example.com"
    assert config.SMTP_PORT == 465
    assert config.SMTP_USERNAME == "mailer@example.com"
    assert config.SMTP_PASSWORD == SecretStr("remote-password")
    assert str(config.SMTP_FROM_EMAIL) == "mailer@example.com"
    assert config.SMTP_USE_TLS is False
    assert config.SMTP_USE_SSL is True


def test_spring_style_mail_settings_are_mapped_to_smtp_settings() -> None:
    config = make_settings()

    updated = nacos.apply_remote_settings(
        config,
        """mail:
  host: smtp.example.com
  port: 465
  username: mailer@example.com
  password: remote-password
  default-encoding: UTF-8
  properties:
    mail:
      smtp:
        ssl:
          enable: true
        socketFactory:
          fallback: false
          class: com.example.MailSocketFactory
""",
    )

    assert updated == [
        "SMTP_FROM_EMAIL",
        "SMTP_HOST",
        "SMTP_PASSWORD",
        "SMTP_PORT",
        "SMTP_USERNAME",
        "SMTP_USE_SSL",
        "SMTP_USE_TLS",
    ]
    assert config.SMTP_HOST == "smtp.example.com"
    assert config.SMTP_PORT == 465
    assert config.SMTP_USERNAME == "mailer@example.com"
    assert config.SMTP_PASSWORD == SecretStr("remote-password")
    assert str(config.SMTP_FROM_EMAIL) == "mailer@example.com"
    assert config.SMTP_USE_TLS is False
    assert config.SMTP_USE_SSL is True


def test_spring_mail_wrapper_and_starttls_are_supported() -> None:
    config = make_settings()

    nacos.apply_remote_settings(
        config,
        """spring:
  mail:
    host: smtp.example.com
    port: 587
    username: mailer@example.com
    password: remote-password
    properties:
      mail:
        smtp:
          starttls:
            required: true
""",
    )

    assert config.SMTP_USE_TLS is True
    assert config.SMTP_USE_SSL is False


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("mail:\n  unknown: value\n", "Unknown Nacos mail settings"),
        (
            "mail:\n  default-encoding: GBK\n",
            "mail.default-encoding must be UTF-8",
        ),
        (
            "mail:\n  host: nested\nSMTP_HOST: flat\n",
            "conflicts with SMTP_HOST",
        ),
        (
            """mail:
  properties:
    mail:
      smtp:
        ssl:
          enable: true
        starttls:
          enable: true
""",
            "SSL and STARTTLS cannot both be enabled",
        ),
    ],
)
def test_spring_style_mail_settings_reject_invalid_payloads(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        nacos.apply_remote_settings(make_settings(), content)


def test_remote_storage_config_overrides_local_values() -> None:
    config = make_settings(
        REDIS_URL="redis://local:6379/0",
        POSTGRES_USER="local-user",
        POSTGRES_PASSWORD="local-password",
        POSTGRES_HOST="local-postgres",
        POSTGRES_PORT=5432,
        POSTGRES_DB="local-db",
    )

    nacos.apply_remote_settings(
        config,
        """REDIS_URL: redis://remote:6379/0
POSTGRES_USER: remote-user
POSTGRES_PASSWORD: remote-password
POSTGRES_HOST: remote-postgres
POSTGRES_PORT: 6432
POSTGRES_DB: remote-db
""",
        required_fields=nacos._REMOTE_STORAGE_FIELDS,
    )

    assert config.REDIS_URL == SecretStr("redis://remote:6379/0")
    assert config.POSTGRES_USER == "remote-user"
    assert config.POSTGRES_PASSWORD == SecretStr("remote-password")
    assert config.POSTGRES_HOST == "remote-postgres"
    assert config.POSTGRES_PORT == 6432
    assert config.POSTGRES_DB == "remote-db"


def test_layered_memory_nested_configuration():
    config = make_settings()
    nacos.apply_remote_settings(
        config,
        """memory:
  layered:
    enabled: true
    search_timeout_seconds: 1.5
    max_context_chars: 4500
    hot_cache_ttl_seconds: 120.0
    vector_enabled: true
    embedding_dims: 768
    archive_recall_enabled: false
    archive_timeout_seconds: 5.0
    reflection_enabled: false
    reflection_debounce_seconds: 15.0
    reflection_timeout_seconds: 30.0
""",
    )
    assert config.LAYERED_MEMORY_ENABLED is True
    assert config.LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS == 1.5
    assert config.LAYERED_MEMORY_MAX_CONTEXT_CHARS == 4500
    assert config.LAYERED_MEMORY_HOT_CACHE_TTL_SECONDS == 120.0
    assert config.LAYERED_MEMORY_VECTOR_ENABLED is True
    assert config.LAYERED_MEMORY_EMBEDDING_DIMS == 768
    assert config.LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED is False
    assert config.LAYERED_MEMORY_ARCHIVE_TIMEOUT_SECONDS == 5.0
    assert config.LAYERED_MEMORY_REFLECTION_ENABLED is False
    assert config.LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS == 15.0
    assert config.LAYERED_MEMORY_REFLECTION_TIMEOUT_SECONDS == 30.0


def test_explicit_cache_setting_maps_from_nacos_and_defaults_off():
    config = make_settings()
    assert config.DASHSCOPE_EXPLICIT_CACHE_ENABLED is False
    nacos.apply_remote_settings(config, "models:\n  dashscope:\n    explicit_cache_enabled: true\n")
    assert config.DASHSCOPE_EXPLICIT_CACHE_ENABLED is True


def test_bailian_search_defaults_on_and_maps_from_nacos():
    config = make_settings()
    assert config.DASHSCOPE_ENABLE_SEARCH is True
    updated = nacos.apply_remote_settings(
        config, "models:\n  dashscope:\n    enable_search: false\n"
    )
    assert updated == ["DASHSCOPE_ENABLE_SEARCH"]
    assert config.DASHSCOPE_ENABLE_SEARCH is False


def test_http_chat_thinking_default_maps_from_nacos():
    config = make_settings()
    assert config.CHAT_LLM_ENABLE_THINKING is False
    nacos.apply_remote_settings(config, "models:\n  chat:\n    enable_thinking: true\n")
    assert config.CHAT_LLM_ENABLE_THINKING is True


def test_amap_mcp_uses_only_url_and_key_from_nacos():
    config = make_settings(NACOS_ENABLED=True, DASHSCOPE_API_KEY=None)
    updated = nacos.apply_remote_settings(
        config,
        """mcp:
  amap_maps:
    url: https://mcp.amap.com/mcp
    key: XXXXXXX
""",
    )
    assert updated == ["AMAP_MAPS_API_KEY", "AMAP_MCP_ENABLED", "AMAP_MCP_URL"]
    assert config.AMAP_MCP_ENABLED is True
    assert config.AMAP_MCP_URL == "https://mcp.amap.com/mcp"
    assert config.AMAP_MAPS_API_KEY == SecretStr("XXXXXXX")
    assert config.AMAP_MCP_TIMEOUT_SECONDS == 20
    assert "XXXXXXX" not in repr(config)


@pytest.mark.parametrize("enabled", [True, False])
def test_amap_mcp_accepts_previous_official_settings(enabled):
    config = make_settings(NACOS_ENABLED=True)
    nacos.apply_remote_settings(
        config,
        f"""mcp:
  amap_maps:
    enabled: {str(enabled).lower()}
    url: https://mcp.amap.com/mcp
    provider_api_key: amap-provider-test-key
    timeout_seconds: 12
""",
    )
    assert config.AMAP_MCP_ENABLED is enabled
    assert config.AMAP_MAPS_API_KEY == SecretStr("amap-provider-test-key")
    assert config.AMAP_MCP_TIMEOUT_SECONDS == 12


def test_amap_mcp_rejects_conflicting_key_aliases_without_leaking_values():
    config = make_settings(NACOS_ENABLED=True)
    with pytest.raises(ValueError, match="amap_maps.*AMAP_MAPS_API_KEY") as error:
        nacos.apply_remote_settings(
            config,
            "mcp:\n  amap_maps:\n    url: https://mcp.amap.com/mcp\n"
            "    key: current-test-secret\n    provider_api_key: prior-test-secret\n",
        )
    assert "test-secret" not in str(error.value)
    assert config.AMAP_MAPS_API_KEY is None


@pytest.mark.parametrize(
    "invalid_url",
    [
        "http://mcp.amap.com/mcp",
        "https://mcp.amap.com/sse",
        "https://mcp.amap.com.example.com/mcp",
        "https://dashscope.aliyuncs.com/api/v1/mcps/amap-maps/mcp",
        "https://mcp.amap.com/mcp?key=secret-not-for-logs",
    ],
)
def test_amap_mcp_rejects_other_endpoints_without_leaking_values(invalid_url):
    config = make_settings(NACOS_ENABLED=True)
    with pytest.raises(ValueError, match="AMAP_MCP_URL") as error:
        nacos.apply_remote_settings(config, f"mcp:\n  amap_maps:\n    url: {invalid_url}\n")
    assert invalid_url not in str(error.value)
    assert config.AMAP_MCP_URL is None


def test_amap_mcp_requires_nacos_when_enabled():
    with pytest.raises(ValueError, match="through Nacos"):
        nacos.apply_remote_settings(
            make_settings(NACOS_ENABLED=False),
            "mcp:\n  amap_maps:\n    url: https://mcp.amap.com/mcp\n    key: XXXXXXX\n",
        )


@pytest.mark.parametrize("provider_key", ["", "    key: ' '\n"])
def test_amap_mcp_requires_its_own_key_when_enabled(provider_key):
    config = make_settings(NACOS_ENABLED=True, DASHSCOPE_API_KEY=SecretStr("chat-test-key"))
    with pytest.raises(ValueError, match="AMAP_MAPS_API_KEY"):
        nacos.apply_remote_settings(
            config,
            "mcp:\n  amap_maps:\n    url: https://mcp.amap.com/mcp\n" + provider_key,
        )
    assert config.AMAP_MCP_ENABLED is False


def test_amap_mcp_rejects_the_retired_bailian_key_field():
    config = make_settings(NACOS_ENABLED=True)
    with pytest.raises(ValueError, match="amap_maps.*api_key"):
        nacos.apply_remote_settings(config, "mcp:\n  amap_maps:\n    api_key: bailian-test-key\n")
