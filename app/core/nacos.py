import asyncio
import logging
import socket
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import yaml
from v2.nacos import (
    ClientConfig,
    ClientConfigBuilder,
    ConfigParam,
    DeregisterInstanceParam,
    GRPCConfig,
    Instance,
    ListInstanceParam,
    NacosConfigService,
    NacosNamingService,
    RegisterInstanceParam,
)
from v2.nacos.ai.model.ai_param import DownloadSkillParam, GetPromptParam
from v2.nacos.ai.nacos_ai_service import NacosAIService

from app.core.gateway_config import parse_gateway_config
from app.core.judge_config import EVALUATION_FIELDS, parse_online_judge_config
from app.core.llm import clear_gateway_model_cache
from app.core.settings import Settings
from app.core.skills import (
    EMAIL_SKILL_NAME,
    IMAGE_SKILL_NAME,
    VIDEO_SKILL_NAME,
    SkillDefinition,
    read_email_skill,
    read_skill,
)
from app.schemas.prompts import ChatPrompts

logger = logging.getLogger(__name__)

type _ConfigListener = Callable[[str, str, str, str], Awaitable[None]]


_CONFIG_DATA_ID_FALLBACKS = {
    "agent-voice.yaml": "agent-service-toolkit.yaml",
    "agent-service-toolkit.yaml": "agent-voice.yaml",
}


_NACOS_BOOTSTRAP_FIELDS = {
    "APP_ENV",
    "GRACEFUL_SHUTDOWN_TIMEOUT",
    "HOST",
    "LOG_LEVEL",
    "LOG_FORMAT",
    "MODE",
    "PORT",
}


_REMOTE_STORAGE_FIELDS = {
    "POSTGRES_DB",
    "POSTGRES_HOST",
    "POSTGRES_PASSWORD",
    "POSTGRES_PORT",
    "POSTGRES_USER",
    "REDIS_URL",
}


_MAIL_FIELDS = {
    "host": "SMTP_HOST",
    "password": "SMTP_PASSWORD",
    "port": "SMTP_PORT",
    "username": "SMTP_USERNAME",
}


_REALTIME_MODEL_SETTINGS = {
    "url": "VOICE_REALTIME_URL",
    "proxy": "VOICE_REALTIME_PROXY",
    "stt_model": "VOICE_REALTIME_STT_MODEL",
    "tts_model": "VOICE_REALTIME_TTS_MODEL",
    "stt_protocol": "VOICE_REALTIME_STT_PROTOCOL",
    "tts_protocol": "VOICE_REALTIME_TTS_PROTOCOL",
    "stt_url": "VOICE_REALTIME_STT_URL",
    "tts_url": "VOICE_REALTIME_TTS_URL",
    "voices_model": "VOICE_REALTIME_VOICES_MODEL",
    "voice_catalog": "VOICE_REALTIME_VOICE_CATALOG",
    "voices": "VOICE_REALTIME_VOICES",
    "upstream_timeout": "VOICE_UPSTREAM_TIMEOUT",
}


_NESTED_SETTINGS: dict[str, Any] = {
    "observability": {
        "langfuse": {
            "enabled": "LANGFUSE_TRACING",
            "base_url": "LANGFUSE_HOST",
            "public_key": "LANGFUSE_PUBLIC_KEY",
            "secret_key": "LANGFUSE_SECRET_KEY",
            "environment": "LANGFUSE_ENVIRONMENT",
            "trace_voice": "LANGFUSE_TRACE_VOICE",
            "trace_memory": "LANGFUSE_TRACE_MEMORY",
            "trace_async_jobs": "LANGFUSE_TRACE_ASYNC_JOBS",
            "prompt_metadata_enabled": "LANGFUSE_PROMPT_METADATA_ENABLED",
            "online_scoring": "LANGFUSE_ONLINE_SCORING",
        },
    },
    "evaluations": EVALUATION_FIELDS,
    "image": {
        "enabled": "IMAGE_ENABLED",
        "max_active_tasks": "IMAGE_MAX_ACTIVE_TASKS",
        "max_active_tasks_per_user": "IMAGE_MAX_ACTIVE_TASKS_PER_USER",
        "loop": {"max_edits": "IMAGE_LOOP_MAX_EDITS"},
    },
    "video": {
        "enabled": "VIDEO_ENABLED",
        "api_base_url": "VIDEO_API_BASE_URL",
    },
    "skills": {
        "image": {
            "enabled": "IMAGE_SKILL_ENABLED",
            "version": "IMAGE_SKILL_VERSION",
            "label": "IMAGE_SKILL_LABEL",
            "timeout_seconds": "IMAGE_SKILL_TIMEOUT_SECONDS",
        },
        "video": {
            "enabled": "VIDEO_SKILL_ENABLED",
            "version": "VIDEO_SKILL_VERSION",
            "label": "VIDEO_SKILL_LABEL",
            "timeout_seconds": "VIDEO_SKILL_TIMEOUT_SECONDS",
        },
        "email": {
            "enabled": "EMAIL_SKILL_ENABLED",
            "version": "EMAIL_SKILL_VERSION",
            "label": "EMAIL_SKILL_LABEL",
            "timeout_seconds": "EMAIL_SKILL_TIMEOUT_SECONDS",
            "timezone": "EMAIL_SKILL_TIMEZONE",
        },
    },
    "memory": {
        "layered": {
            "enabled": "LAYERED_MEMORY_ENABLED",
            "search_timeout_seconds": "LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS",
            "max_context_chars": "LAYERED_MEMORY_MAX_CONTEXT_CHARS",
            "hot_cache_ttl_seconds": "LAYERED_MEMORY_HOT_CACHE_TTL_SECONDS",
            "vector_enabled": "LAYERED_MEMORY_VECTOR_ENABLED",
            "embedding_dims": "LAYERED_MEMORY_EMBEDDING_DIMS",
            "archive_recall_enabled": "LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED",
            "archive_timeout_seconds": "LAYERED_MEMORY_ARCHIVE_TIMEOUT_SECONDS",
            "reflection_enabled": "LAYERED_MEMORY_REFLECTION_ENABLED",
            "reflection_debounce_seconds": "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS",
            "reflection_timeout_seconds": "LAYERED_MEMORY_REFLECTION_TIMEOUT_SECONDS",
        },
    },
    "prompts": {
        "keys": "CHAT_PROMPT_KEYS",
        "label": "CHAT_PROMPT_LABEL",
    },
    "models": {
        "chat": {
            "enable_thinking": "CHAT_LLM_ENABLE_THINKING",
            "timeout_seconds": "CHAT_MODEL_TIMEOUT_SECONDS",
        },
        "dashscope": {
            "default_model": "DEFAULT_MODEL",
            "fallback_model": "DASHSCOPE_FALLBACK_MODEL",
            "models": "DASHSCOPE_MODELS",
            "api_key": "DASHSCOPE_API_KEY",
            "base_url": "DASHSCOPE_BASE_URL",
            "enable_search": "DASHSCOPE_ENABLE_SEARCH",
            "embedding_model": "DASHSCOPE_EMBEDDING_MODEL",
            "explicit_cache_enabled": "DASHSCOPE_EXPLICIT_CACHE_ENABLED",
            "realtime": _REALTIME_MODEL_SETTINGS,
            "video": {"api_base_url": "VIDEO_API_BASE_URL"},
            "image": {
                "api_base_url": "IMAGE_API_BASE_URL",
                "api_key": "IMAGE_API_KEY",
                "model": "IMAGE_MODEL",
            },
        },
    },
    "mcp": {
        "amap_maps": {
            "enabled": "AMAP_MCP_ENABLED",
            "url": "AMAP_MCP_URL",
            "key": "AMAP_MAPS_API_KEY",
            "provider_api_key": "AMAP_MAPS_API_KEY",
            "timeout_seconds": "AMAP_MCP_TIMEOUT_SECONDS",
        },
    },
    "authentication": {
        "admin_secret": "AUTH_SECRET",
        "service_account_id": "AUTH_SERVICE_ACCOUNT_ID",
        "app_token": {
            "secret": "APP_TOKEN_SECRET",
            "ttl_seconds": "APP_TOKEN_TTL_SECONDS",
        },
        "email": {
            "enabled": "EMAIL_AUTH_ENABLED",
            "smtp": {
                "host": "SMTP_HOST",
                "port": "SMTP_PORT",
                "username": "SMTP_USERNAME",
                "password": "SMTP_PASSWORD",
                "from_email": "SMTP_FROM_EMAIL",
                "use_tls": "SMTP_USE_TLS",
                "use_ssl": "SMTP_USE_SSL",
            },
        },
    },
    "storage": {
        "database_type": "DATABASE_TYPE",
        "redis": {
            "url": "REDIS_URL",
        },
        "postgres": {
            "user": "POSTGRES_USER",
            "password": "POSTGRES_PASSWORD",
            "host": "POSTGRES_HOST",
            "port": "POSTGRES_PORT",
            "database": "POSTGRES_DB",
            "application_name": "POSTGRES_APPLICATION_NAME",
            "pool": {
                "min_connections": "POSTGRES_MIN_CONNECTIONS_PER_POOL",
                "max_connections": "POSTGRES_MAX_CONNECTIONS_PER_POOL",
            },
        },
        "qiniu": {
            "ak": "QINIU_ACCESS_KEY",
            "sk": "QINIU_SECRET_KEY",
            "bucket_name": "QINIU_BUCKET_NAME",
            "public_base_url": "QINIU_PUBLIC_BASE_URL",
            "upload_token_ttl_seconds": "QINIU_UPLOAD_TOKEN_TTL_SECONDS",
            "avatar_max_bytes": "QINIU_AVATAR_MAX_BYTES",
        },
        "files": {
            "enabled": "FILE_UPLOAD_ENABLED",
            "max_bytes": "FILE_UPLOAD_MAX_BYTES",
        },
    },
    "rag": {
        "collection_name": "RAG_COLLECTION_NAME",
        "top_k": "RAG_TOP_K",
    },
    "voice": {
        "enabled": "VOICE_ENABLED",
        "llm": {
            "enable_thinking": "VOICE_LLM_ENABLE_THINKING",
        },
        "realtime": _REALTIME_MODEL_SETTINGS,
        "session": {
            "max_sessions": "VOICE_MAX_SESSIONS",
            "duration_seconds": "VOICE_SESSION_SECONDS",
            "idle_seconds": "VOICE_IDLE_SECONDS",
            "location_timeout_seconds": "VOICE_LOCATION_TIMEOUT_SECONDS",
            "queue_size": "VOICE_QUEUE_SIZE",
        },
        "vad": {
            "silence_ms": "VOICE_VAD_SILENCE_MS",
            "threshold": "VOICE_VAD_THRESHOLD",
            "model": "VOICE_ASR_VAD_MODEL",
            "client_rms_dbfs": "VOICE_CLIENT_VAD_RMS_DBFS",
            "client_frames": "VOICE_CLIENT_VAD_FRAMES",
        },
        "input_filter": {
            "min_speech_ms": "VOICE_INPUT_MIN_SPEECH_MS",
            "min_active_ms": "VOICE_INPUT_MIN_ACTIVE_MS",
            "rms_dbfs": "VOICE_INPUT_RMS_DBFS",
        },
        "wake": {
            "enabled": "VOICE_WAKE_ENABLED",
            "word": "VOICE_WAKE_WORD",
            "confirm_with_asr": "VOICE_WAKE_CONFIRM_WITH_ASR",
            "pre_roll_ms": "VOICE_WAKE_PRE_ROLL_MS",
            "confirm_seconds": "VOICE_WAKE_CONFIRM_SECONDS",
            "greeting": "VOICE_WAKE_GREETING",
            "kws_score": "VOICE_WAKE_KWS_SCORE",
            "kws_threshold": "VOICE_WAKE_KWS_THRESHOLD",
        },
        "audio_metrics_seconds": "VOICE_AUDIO_METRICS_SECONDS",
    },
}


_MISSING = object()


def _settings_values(config: Settings) -> dict[str, Any]:
    return {name: getattr(config, name) for name in type(config).model_fields}


def _require_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(name, str) for name in value):
        raise ValueError(f"Nacos {path} must be a YAML mapping with string keys")
    return value


def _require_boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Nacos {path} must be a boolean")
    return value


def _reject_unknown_fields(value: dict[str, Any], allowed: set[str], path: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown Nacos {path} settings: {', '.join(sorted(unknown))}")


def _flatten_nested_settings(
    value: Any,
    schema: dict[str, Any],
    path: str,
) -> dict[str, Any]:
    section = _require_mapping(value, path)
    _reject_unknown_fields(section, set(schema), path)
    flattened: dict[str, Any] = {}
    for name, item in section.items():
        target = schema[name]
        if isinstance(target, str):
            if target in flattened and flattened[target] != item:
                raise ValueError(f"Nacos {path} configuration conflicts for {target}")
            flattened[target] = item
            continue
        flattened.update(_flatten_nested_settings(item, target, f"{path}.{name}"))
    return flattened


def _normalize_nested_settings(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    for section_name, schema in _NESTED_SETTINGS.items():
        if section_name not in normalized:
            continue
        mapped = _flatten_nested_settings(
            normalized.pop(section_name),
            schema,
            section_name,
        )
        for setting_name, value in mapped.items():
            if setting_name in normalized and normalized[setting_name] != value:
                raise ValueError(
                    f"Nacos {section_name} configuration conflicts with {setting_name}"
                )
            normalized[setting_name] = value
    return normalized


def _mail_transport_settings(mail: dict[str, Any]) -> dict[str, Any]:
    properties = _require_mapping(mail.get("properties", {}), "mail.properties")
    _reject_unknown_fields(properties, {"mail"}, "mail.properties")
    mail_properties = _require_mapping(properties.get("mail", {}), "mail.properties.mail")
    _reject_unknown_fields(mail_properties, {"smtp"}, "mail.properties.mail")
    smtp = _require_mapping(mail_properties.get("smtp", {}), "mail.properties.mail.smtp")
    _reject_unknown_fields(
        smtp,
        {"auth", "socketFactory", "ssl", "starttls"},
        "mail.properties.mail.smtp",
    )

    if "auth" in smtp:
        _require_boolean(smtp["auth"], "mail.properties.mail.smtp.auth")

    ssl_settings = _require_mapping(smtp.get("ssl", {}), "mail.properties.mail.smtp.ssl")
    _reject_unknown_fields(ssl_settings, {"enable"}, "mail.properties.mail.smtp.ssl")
    starttls_settings = _require_mapping(
        smtp.get("starttls", {}), "mail.properties.mail.smtp.starttls"
    )
    _reject_unknown_fields(
        starttls_settings,
        {"enable", "required"},
        "mail.properties.mail.smtp.starttls",
    )
    socket_factory = _require_mapping(
        smtp.get("socketFactory", {}), "mail.properties.mail.smtp.socketFactory"
    )
    _reject_unknown_fields(
        socket_factory,
        {"class", "fallback", "port"},
        "mail.properties.mail.smtp.socketFactory",
    )
    if "fallback" in socket_factory:
        _require_boolean(
            socket_factory["fallback"],
            "mail.properties.mail.smtp.socketFactory.fallback",
        )

    ssl_enabled = None
    if "enable" in ssl_settings:
        ssl_enabled = _require_boolean(
            ssl_settings["enable"], "mail.properties.mail.smtp.ssl.enable"
        )
    starttls_enabled = None
    if "enable" in starttls_settings:
        starttls_enabled = _require_boolean(
            starttls_settings["enable"], "mail.properties.mail.smtp.starttls.enable"
        )
    if "required" in starttls_settings:
        required = _require_boolean(
            starttls_settings["required"], "mail.properties.mail.smtp.starttls.required"
        )
        if required and starttls_enabled is False:
            raise ValueError("Nacos mail STARTTLS cannot be required when it is disabled")
        if required and starttls_enabled is None:
            starttls_enabled = True

    if ssl_enabled and starttls_enabled:
        raise ValueError("Nacos mail SSL and STARTTLS cannot both be enabled")
    if ssl_enabled is None and starttls_enabled is None:
        return {}
    return {
        "SMTP_USE_SSL": ssl_enabled or False,
        "SMTP_USE_TLS": starttls_enabled or False,
    }


def _normalize_mail_settings(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    mail_value = normalized.pop("mail", _MISSING)
    if "spring" in normalized:
        spring = _require_mapping(normalized.pop("spring"), "spring")
        _reject_unknown_fields(spring, {"mail"}, "spring")
        if mail_value is not _MISSING:
            raise ValueError("Nacos configuration cannot contain both mail and spring.mail")
        if "mail" not in spring:
            raise ValueError("Nacos spring configuration must contain mail")
        mail_value = spring["mail"]
    if mail_value is _MISSING:
        return normalized

    mail = _require_mapping(mail_value, "mail")
    _reject_unknown_fields(mail, set(_MAIL_FIELDS) | {"default-encoding", "properties"}, "mail")
    encoding = mail.get("default-encoding")
    if encoding is not None and (
        not isinstance(encoding, str) or encoding.lower().replace("-", "") != "utf8"
    ):
        raise ValueError("Nacos mail.default-encoding must be UTF-8")

    mapped = {setting: mail[name] for name, setting in _MAIL_FIELDS.items() if name in mail}
    mapped.update(_mail_transport_settings(mail))
    for name, value in mapped.items():
        if name in normalized and normalized[name] != value:
            raise ValueError(f"Nacos mail configuration conflicts with {name}")
        normalized[name] = value
    if "SMTP_FROM_EMAIL" not in normalized and "username" in mail:
        normalized["SMTP_FROM_EMAIL"] = mail["username"]
    return normalized


def apply_remote_settings(
    config: Settings,
    content: str,
    *,
    required_fields: set[str] | None = None,
) -> list[str]:
    """Validate and apply a Nacos YAML mapping to the shared Settings instance."""
    try:
        payload = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ValueError("Nacos configuration must be valid YAML") from exc

    if not isinstance(payload, dict):
        raise ValueError("Nacos configuration must be a YAML mapping")
    if any(not isinstance(name, str) for name in payload):
        raise ValueError("Nacos configuration keys must be strings")
    payload = _normalize_nested_settings(payload)
    payload = _normalize_mail_settings(payload)
    if payload.get("AMAP_MCP_URL") is not None or payload.get("AMAP_MAPS_API_KEY") is not None:
        payload.setdefault("AMAP_MCP_ENABLED", True)

    missing = (required_fields or set()) - set(payload)
    if missing:
        raise ValueError(
            "Nacos configuration is missing required settings: " + ", ".join(sorted(missing))
        )

    setting_names = set(type(config).model_fields)
    unknown = set(payload) - setting_names
    if unknown:
        raise ValueError(f"Unknown Nacos settings: {', '.join(sorted(unknown))}")

    bootstrap_fields = _NACOS_BOOTSTRAP_FIELDS | {
        name for name in setting_names if name.startswith("NACOS_")
    }
    forbidden = set(payload) & bootstrap_fields
    if forbidden:
        raise ValueError(
            "Nacos cannot override bootstrap settings: " + ", ".join(sorted(forbidden))
        )

    values = _settings_values(config)
    values.update(payload)
    values["AVAILABLE_MODELS"] = set()
    if "DEFAULT_MODEL" not in payload and (
        "DASHSCOPE_MODELS" in payload or "DEFAULT_MODEL" not in config.model_fields_set
    ):
        values["DEFAULT_MODEL"] = None

    validated = type(config)(_env_file=None, **values)
    validated.require_model_provider()
    validated.require_voice_configuration()
    validated.require_amap_mcp_configuration()
    for name in type(config).model_fields:
        setattr(config, name, getattr(validated, name))
    if config.NACOS_ENABLED:
        try:
            config._online_judge_policy = parse_online_judge_config(
                content, config.EVAL_MAX_CONCURRENCY
            )
        except ValueError:
            config._online_judge_policy = None
            logger.warning("Invalid initial judge policy; online judging is disabled")
    return sorted(payload)


class NacosIntegration:
    """Own the Nacos clients and the service instance lifecycle."""

    def __init__(self, config: Settings) -> None:
        self.config = config
        self.config_client: NacosConfigService | None = None
        self.naming_client: NacosNamingService | None = None
        self.ai_client: NacosAIService | None = None
        self._registration: RegisterInstanceParam | None = None
        self._loaded_config_id: str | None = None
        self._gateway_watch: tuple[str, str, _ConfigListener] | None = None
        self._judge_watch: tuple[str, str, _ConfigListener | None] | None = None

    def _client_config(self) -> ClientConfig:
        _prepare_runtime_directory(self.config.NACOS_CACHE_DIR)
        _prepare_runtime_directory(self.config.NACOS_LOG_DIR)
        builder = (
            ClientConfigBuilder()
            .server_address(self.config.NACOS_SERVER_ADDR)
            .namespace_id(self.config.NACOS_NAMESPACE_ID)
            .context_path(self.config.NACOS_CONTEXT_PATH)
            .cache_dir(self.config.NACOS_CACHE_DIR)
            .log_dir(self.config.NACOS_LOG_DIR)
            .log_level(logging.WARNING)
            .grpc_config(GRPCConfig(port_offset=self.config.NACOS_GRPC_PORT_OFFSET))
        )
        if self.config.NACOS_USERNAME and self.config.NACOS_PASSWORD:
            builder.username(self.config.NACOS_USERNAME).password(
                self.config.NACOS_PASSWORD.get_secret_value()
            )
        return builder.build()

    async def load_remote_config(self) -> None:
        if not self.config.NACOS_ENABLED:
            if self.config.VIDEO_SKILL_ENABLED:
                raise ValueError("视频技能需要启用 Nacos Skill 管理")
            if self.config.IMAGE_SKILL_ENABLED:
                raise ValueError("图像技能需要启用 Nacos Skill 管理")
            return
        data_id = self.config.NACOS_CONFIG_DATA_ID
        if not data_id:
            if self.config.NACOS_STORAGE_CONFIG_REQUIRED:
                raise RuntimeError(
                    "NACOS_CONFIG_DATA_ID is required when Nacos storage configuration is mandatory"
                )
            await self.load_remote_prompts()
            await self.load_remote_skills()
            return

        self.config_client = await NacosConfigService.create_config_service(self._client_config())
        group = self.config.NACOS_GROUP_NAME
        content = await self.config_client.get_config(ConfigParam(data_id=data_id, group=group))
        fallback_id = _CONFIG_DATA_ID_FALLBACKS.get(data_id)
        if not content and fallback_id:
            logger.warning(
                "Nacos configuration %s/%s was not returned, trying %s",
                group,
                data_id,
                fallback_id,
            )
            data_id = fallback_id
            content = await self.config_client.get_config(ConfigParam(data_id=data_id, group=group))
        if not content:
            raise RuntimeError(f"Nacos configuration {group}/{data_id} is empty or unavailable")
        required_fields = (
            _REMOTE_STORAGE_FIELDS if self.config.NACOS_STORAGE_CONFIG_REQUIRED else None
        )
        updated = apply_remote_settings(
            self.config,
            content,
            required_fields=required_fields,
        )
        self._loaded_config_id = data_id
        logger.info(
            "Applied Nacos startup configuration %s/%s fields: %s",
            group,
            data_id,
            ", ".join(updated),
        )
        await self.load_remote_prompts()
        await self.load_remote_skills()

    async def watch_online_judge(self, *, watch: bool = True) -> None:
        """Follow the actual startup Data ID, applying only its judge fields while running."""
        if not self.config.NACOS_ENABLED or (
            self._judge_watch is not None and self._judge_watch[2] is not None
        ):
            return
        data_id = self._loaded_config_id or self.config.NACOS_CONFIG_DATA_ID
        if not data_id or data_id == self.config.NACOS_GATEWAY_DATA_ID:
            return
        group = self.config.NACOS_GROUP_NAME or "DEFAULT_GROUP"
        namespace = self.config.NACOS_NAMESPACE_ID
        lock = asyncio.Lock()
        previous = self.config._online_judge_policy

        async def update(content: str, *, initial: bool = False) -> None:
            async with lock:
                if self._judge_watch is not subscription:
                    return
                # A newer publication can arrive as the SDK installs its listener.
                if initial and self.config._online_judge_policy is not previous:
                    return
                try:
                    candidate = await asyncio.to_thread(
                        parse_online_judge_config, content, self.config.EVAL_MAX_CONCURRENCY
                    )
                except ValueError:
                    logger.warning("Rejected online judge update; retaining prior policy")
                    return
                if self._judge_watch is subscription:
                    self.config._online_judge_policy = candidate
                    logger.info(
                        "Applied online judge policy enabled=%s", candidate.model is not None
                    )

        async def on_change(tenant: str, event_group: str, event_id: str, content: str) -> None:
            if (tenant, event_group, event_id) == (namespace, group, data_id):
                await update(content)

        subscription = (data_id, group, on_change if watch else None)
        self._judge_watch = subscription
        try:
            if self.config_client is None:
                self.config_client = await NacosConfigService.create_config_service(
                    self._client_config()
                )
            # The SDK seeds a new listener's comparison hash from the on-disk cache.
            # Prime it first so an immediate delete after startup is also observable.
            content = None
            if not self._loaded_config_id:
                try:
                    content = await self.config_client.get_config(
                        ConfigParam(data_id=data_id, group=group)
                    )
                except Exception:
                    logger.warning("Online judge policy unavailable; continuing voice service")
            if self._judge_watch is not subscription:
                return
            if watch:
                await self.config_client.add_listener(data_id, group, on_change)
            if content is not None:
                await update(content, initial=True)
        except asyncio.CancelledError:
            await self._stop_judge_listener()
            raise
        except Exception:
            await self._stop_judge_listener()
            self._loaded_config_id = None
            logger.warning("Online judge subscription unavailable; continuing voice service")

    async def _stop_judge_listener(self) -> None:
        watch, self._judge_watch = self._judge_watch, None
        if watch is None:
            return
        data_id, group, listener = watch
        if listener is None:
            # A one-shot CLI still needs the immutable snapshot after closing Nacos.
            return
        self.config._online_judge_policy = None
        if self.config_client is not None:
            try:
                await self.config_client.remove_listener(data_id, group, listener)
            except Exception:
                logger.warning("Failed to remove online judge listener")

    async def load_gateway_config(self, *, watch: bool = True) -> None:
        """Load the independent gateway policy, optionally following future publications."""
        if not self.config.NACOS_ENABLED or self._gateway_watch is not None:
            return
        data_id = self.config.NACOS_GATEWAY_DATA_ID
        group = self.config.NACOS_GROUP_NAME or "DEFAULT_GROUP"
        namespace = self.config.NACOS_NAMESPACE_ID
        if data_id == self.config.NACOS_CONFIG_DATA_ID or data_id in _CONFIG_DATA_ID_FALLBACKS:
            raise ValueError("The model gateway needs a separate Nacos Data ID")

        lock = asyncio.Lock()

        async def on_change(tenant: str, event_group: str, event_id: str, content: str) -> None:
            if (tenant, event_group, event_id) != (namespace, group, data_id):
                return
            async with lock:
                if self._gateway_watch is None or self._gateway_watch[2] is not on_change:
                    return
                try:
                    candidate = await asyncio.to_thread(parse_gateway_config, content)
                except ValueError:
                    logger.warning("Rejected gateway update; retaining the last valid policy")
                    return
                if self._gateway_watch is not None and self._gateway_watch[2] is on_change:
                    self.config.LLM_GATEWAY = candidate
                    clear_gateway_model_cache()
                    logger.info("Applied gateway update enabled=%s", candidate.enabled)

        previous = self.config.LLM_GATEWAY
        try:
            if self.config_client is None:
                self.config_client = await NacosConfigService.create_config_service(
                    self._client_config()
                )
            if watch:
                # Subscribe first so a publication during the initial read cannot be missed.
                self._gateway_watch = (data_id, group, on_change)
                await self.config_client.add_listener(data_id, group, on_change)
            content = await self.config_client.get_config(ConfigParam(data_id=data_id, group=group))
            if content == "":
                return
            candidate = await asyncio.to_thread(parse_gateway_config, content)
        except asyncio.CancelledError:
            await self._stop_gateway_listener()
            raise
        except Exception:
            await self._stop_gateway_listener()
            raise RuntimeError("Could not load a valid Nacos model gateway policy") from None
        # A newer notification or shutdown may have overtaken this read.
        async with lock:
            if self.config.LLM_GATEWAY is previous and (
                not watch
                or (self._gateway_watch is not None and self._gateway_watch[2] is on_change)
            ):
                self.config.LLM_GATEWAY = candidate
                clear_gateway_model_cache()
                logger.info("Loaded gateway policy enabled=%s", candidate.enabled)

    async def _stop_gateway_listener(self) -> None:
        watch, self._gateway_watch = self._gateway_watch, None
        if watch is not None and self.config_client is not None:
            data_id, group, listener = watch
            try:
                await self.config_client.remove_listener(data_id, group, listener)
            except Exception:
                logger.warning("Failed to remove gateway configuration listener")

    async def load_remote_skills(self) -> None:
        self.config.email_skill = None
        self.config.video_skill = None
        self.config.image_skill = None
        if self.config.VIDEO_SKILL_ENABLED:
            if not self.config.NACOS_ENABLED or not self.config.VIDEO_ENABLED:
                raise ValueError("视频技能需要启用 Nacos 和视频服务")
            self.config.video_skill = await self._load_managed_skill(
                VIDEO_SKILL_NAME,
                self.config.VIDEO_SKILL_VERSION,
                self.config.VIDEO_SKILL_LABEL,
            )
        if self.config.IMAGE_SKILL_ENABLED:
            if not self.config.NACOS_ENABLED or not self.config.IMAGE_ENABLED:
                raise ValueError("图像技能需要启用 Nacos 和图像服务")
            self.config.image_skill = await self._load_managed_skill(
                IMAGE_SKILL_NAME,
                self.config.IMAGE_SKILL_VERSION,
                self.config.IMAGE_SKILL_LABEL,
            )
        if not self.config.EMAIL_SKILL_ENABLED:
            return
        if not self.config.NACOS_ENABLED:
            raise ValueError("The email skill requires Nacos Skill management")
        if self.ai_client is None:
            self.ai_client = await NacosAIService.create_ai_service(self._client_config())
        archive = await self.ai_client.download_skill_zip(
            DownloadSkillParam(
                skill_name=EMAIL_SKILL_NAME,
                version=self.config.EMAIL_SKILL_VERSION,
                label=None if self.config.EMAIL_SKILL_VERSION else self.config.EMAIL_SKILL_LABEL,
            )
        )
        skill = read_email_skill(archive)
        self.config.email_skill = skill
        logger.info("Loaded Nacos skill name=%s digest=%s", skill.name, skill.digest[:12])

    async def _load_managed_skill(
        self, name: str, version: str | None, label: str
    ) -> SkillDefinition:
        if self.ai_client is None:
            self.ai_client = await NacosAIService.create_ai_service(self._client_config())
        archive = await self.ai_client.download_skill_zip(
            DownloadSkillParam(skill_name=name, version=version, label=None if version else label)
        )
        skill = read_skill(archive, name)
        logger.info(
            "Loaded Nacos skill name=%s selector=%s digest=%s",
            name,
            version or label,
            skill.digest[:12],
        )
        return skill

    async def load_remote_prompts(self) -> None:
        if not self.config.NACOS_ENABLED:
            return
        if self.ai_client is None:
            self.ai_client = await NacosAIService.create_ai_service(self._client_config())
        templates: dict[str, str] = {}
        versions: dict[str, str] = {}
        for name, key in self.config.CHAT_PROMPT_KEYS.model_dump().items():
            prompt = await self.ai_client.get_prompt(
                GetPromptParam(prompt_key=key, label=self.config.CHAT_PROMPT_LABEL)
            )
            if prompt.promptKey != key or not prompt.version or not prompt.template:
                raise RuntimeError(f"Nacos Prompt {key} is missing or has no published template")
            templates[name] = prompt.template
            versions[name] = str(prompt.version)
        self.config.chat_prompts = ChatPrompts.model_validate(templates)
        self.config.chat_prompt_versions = versions
        logger.info("Loaded %d chat templates from Nacos Prompt management", len(templates))

    async def register_service(self) -> None:
        if not self.config.NACOS_ENABLED:
            return

        self.naming_client = await NacosNamingService.create_naming_service(self._client_config())
        if not await self.naming_client.server_health():
            raise RuntimeError("Nacos naming service is unavailable")
        if not self.config.NACOS_REGISTER_SERVICE:
            return

        registration = RegisterInstanceParam(
            service_name=self.config.NACOS_SERVICE_NAME,
            group_name=self.config.NACOS_GROUP_NAME,
            ip=self.config.NACOS_SERVICE_IP or _local_ip(),
            port=self.config.NACOS_SERVICE_PORT or self.config.PORT,
            cluster_name=self.config.NACOS_CLUSTER_NAME,
            metadata=self.config.NACOS_METADATA,
            ephemeral=True,
        )
        if not await self.naming_client.register_instance(registration):
            raise RuntimeError(f"Nacos rejected registration for {registration.service_name}")
        self._registration = registration
        logger.info(
            "Registered Nacos service %s at %s:%s",
            registration.service_name,
            registration.ip,
            registration.port,
        )

    async def list_instances(
        self,
        service_name: str,
        *,
        group_name: str | None = None,
        healthy_only: bool | None = True,
    ) -> list[Instance]:
        if self.naming_client is None:
            raise RuntimeError("Nacos naming client is not running")
        return await self.naming_client.list_instances(
            ListInstanceParam(
                service_name=service_name,
                group_name=group_name or self.config.NACOS_GROUP_NAME,
                healthy_only=healthy_only,
            )
        )

    async def shutdown(self) -> None:
        await self._stop_judge_listener()
        await self._stop_gateway_listener()
        if self.ai_client is not None:
            try:
                await self.ai_client.shutdown()
            except Exception:
                logger.exception("Failed to shut down the Nacos AI client")
            self.ai_client = None
        registration = self._registration
        self._registration = None
        if self.naming_client is not None:
            try:
                if registration is not None:
                    removed = await self.naming_client.deregister_instance(
                        DeregisterInstanceParam(
                            service_name=registration.service_name,
                            group_name=registration.group_name,
                            ip=registration.ip,
                            port=registration.port,
                            cluster_name=registration.cluster_name,
                            ephemeral=registration.ephemeral,
                        )
                    )
                    if not removed:
                        logger.warning(
                            "Nacos did not confirm deregistration for %s",
                            registration.service_name,
                        )
            except Exception:
                logger.exception("Failed to deregister the Nacos service instance")
            finally:
                try:
                    await self.naming_client.shutdown()
                except Exception:
                    logger.exception("Failed to shut down the Nacos naming client")
                self.naming_client = None

        if self.config_client is not None:
            try:
                await self.config_client.shutdown()
            except Exception:
                logger.exception("Failed to shut down the Nacos configuration client")
            self.config_client = None


def _local_ip() -> str:
    return socket.gethostbyname(socket.gethostname())


def _prepare_runtime_directory(path: str) -> None:
    directory = Path(path)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
