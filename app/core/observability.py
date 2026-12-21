"""Fail-open Langfuse observability helpers across chat, voice, memory, and async jobs."""

import asyncio
import concurrent.futures
import logging
import re
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import Any, Literal
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler as _LangfuseCallbackHandler
from langfuse.types import TraceContext

from app.core.settings import settings

logger = logging.getLogger(__name__)


class CallbackHandler(_LangfuseCallbackHandler):
    """Downgrade expected stream/barge-in cancellations from ERROR to WARNING."""

    def _get_error_level_and_status_message(self, error: BaseException) -> tuple[Any, str]:
        if isinstance(
            error,
            (asyncio.CancelledError, concurrent.futures.CancelledError, GeneratorExit),
        ):
            return "WARNING", "cancelled"
        # Provider errors and graph interrupts may contain the original request.
        level, _ = super()._get_error_level_and_status_message(error)
        return level, type(error).__name__


ObservationType = Literal[
    "span",
    "generation",
    "agent",
    "tool",
    "chain",
    "retriever",
    "evaluator",
    "embedding",
    "guardrail",
]
ObservationLevel = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]
ScoreDataType = Literal["NUMERIC", "CATEGORICAL", "BOOLEAN"]

_OTEL_TRACE_ID = re.compile(r"^[0-9a-f]{32}$")
_MARKDOWN_NOISE_RE = re.compile(r"(```|\*\*|^#{1,6}\s|^\s*\|.+\|\s*$)", re.MULTILINE)
_RUN_TRACE_CACHE_LIMIT = 4096
_RUN_TRACE_MAP: OrderedDict[str, str] = OrderedDict()


def score_voice_friendliness(text: str, *, max_chars: int = 320) -> float:
    """Fast deterministic voice UX score (0.0-1.0) checking conciseness and Markdown/URL noise."""
    stripped = text.strip()
    if not stripped:
        return 0.0
    score = 1.0
    if _MARKDOWN_NOISE_RE.search(stripped):
        score -= 0.4
    if "http://" in stripped or "https://" in stripped:
        score -= 0.25
    if len(stripped) > max_chars:
        overflow = min(0.35, (len(stripped) - max_chars) / max(max_chars, 1) * 0.35)
        score -= overflow
    return round(max(0.0, score), 4)


def register_run_trace(run_id: str | None, trace_id: str | None) -> None:
    """Remember run_id -> Langfuse trace_id so /feedback can attach user scores reliably."""
    if not run_id or not trace_id:
        return
    valid_trace = _normalized_trace_id(trace_id)
    if valid_trace is None:
        return
    _RUN_TRACE_MAP[run_id] = valid_trace
    _RUN_TRACE_MAP.move_to_end(run_id)
    if len(_RUN_TRACE_MAP) > _RUN_TRACE_CACHE_LIMIT:
        _RUN_TRACE_MAP.popitem(last=False)


def resolve_run_trace_id(run_id: str) -> str | None:
    if mapped := _RUN_TRACE_MAP.get(run_id):
        return mapped
    compact = run_id.replace("-", "").strip().lower()
    return _normalized_trace_id(compact)


def _write_score_safe(
    client: Langfuse,
    *,
    trace_id: str,
    name: str,
    value: float | str | bool,
    observation_id: str | None = None,
    data_type: ScoreDataType | None = None,
    comment: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    try:
        if isinstance(value, str):
            client.create_score(
                name=name,
                value=value,
                trace_id=trace_id,
                observation_id=observation_id,
                data_type="CATEGORICAL",
                comment=comment,
                metadata=metadata,
            )
            return True
        if isinstance(value, bool):
            client.create_score(
                name=name,
                value=1.0 if value else 0.0,
                trace_id=trace_id,
                observation_id=observation_id,
                data_type="BOOLEAN",
                comment=comment,
                metadata=metadata,
            )
            return True
        num_type: Literal["NUMERIC", "BOOLEAN"] | None = (
            data_type if data_type in ("NUMERIC", "BOOLEAN") else None
        )
        client.create_score(
            name=name,
            value=float(value),
            trace_id=trace_id,
            observation_id=observation_id,
            data_type=num_type,
            comment=comment,
            metadata=metadata,
        )
        return True
    except Exception as exc:
        logger.debug("Langfuse score write skipped name=%s error_type=%s", name, type(exc).__name__)
        return False


def _langfuse_project_key() -> str | None:
    if not settings.LANGFUSE_TRACING or not settings.LANGFUSE_SECRET_KEY:
        return None
    if settings.LANGFUSE_PUBLIC_KEY:
        return settings.LANGFUSE_PUBLIC_KEY.get_secret_value() or None
    return None


def _normalized_trace_id(trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    cleaned = trace_id.strip().lower()
    if _OTEL_TRACE_ID.fullmatch(cleaned) and cleaned != "0" * 32:
        return cleaned
    return None


def langfuse_client() -> Langfuse | None:
    """Return the active Langfuse client when tracing is enabled, or None on error."""
    public_key = _langfuse_project_key()
    if public_key is None:
        return None
    try:
        return get_client(public_key=public_key)
    except Exception as exc:
        logger.debug("Langfuse client lookup failed error_type=%s", type(exc).__name__)
        return None


@asynccontextmanager
async def langfuse_lifespan() -> AsyncIterator[None]:
    """Initialize the process-wide project after Nacos applies its settings."""
    public_key = _langfuse_project_key()
    secret_key = settings.LANGFUSE_SECRET_KEY
    if public_key is None or secret_key is None:
        yield
        return

    init_kwargs: dict[str, Any] = {
        "public_key": public_key,
        "secret_key": secret_key.get_secret_value(),
        "base_url": settings.LANGFUSE_HOST,
    }
    if settings.LANGFUSE_ENVIRONMENT:
        init_kwargs["environment"] = settings.LANGFUSE_ENVIRONMENT

    try:
        client = Langfuse(**init_kwargs)
    except Exception as exc:
        logger.warning(
            "Langfuse initialization failed; tracing disabled error_type=%s", type(exc).__name__
        )
        yield
        return

    try:
        yield
    finally:
        try:
            await asyncio.to_thread(client.flush)
        except Exception as exc:
            logger.warning(
                "Langfuse flush failed during shutdown error_type=%s", type(exc).__name__
            )


def new_langfuse_trace_id() -> str:
    """Return a valid 32-char lowercase hex OTEL trace ID for unified multi-stage traces."""
    return uuid4().hex


def langfuse_callbacks(
    *, enabled: bool = True, trace_id: str | None = None
) -> list[BaseCallbackHandler]:
    if not enabled:
        return []
    public_key = _langfuse_project_key()
    if not public_key:
        return []
    try:
        valid_trace_id = _normalized_trace_id(trace_id)
        if valid_trace_id is not None and current_langfuse_trace_id() != valid_trace_id:
            return [
                CallbackHandler(
                    public_key=public_key,
                    trace_context=TraceContext(trace_id=valid_trace_id),
                )
            ]
        return [CallbackHandler(public_key=public_key)]
    except Exception as exc:
        logger.warning("Langfuse callback creation failed error_type=%s", type(exc).__name__)
        return []


async def langfuse_connected() -> bool:
    public_key = _langfuse_project_key()
    if public_key is None:
        return False
    return await asyncio.to_thread(get_client(public_key=public_key).auth_check)


def current_langfuse_trace_id() -> str | None:
    client = langfuse_client()
    if client is None:
        return None
    try:
        return _normalized_trace_id(client.get_current_trace_id())
    except Exception:
        return None


def prompt_lineage_metadata() -> dict[str, str]:
    """Summarize active Nacos prompt versions and loaded skill digests as compact <=200-char keys."""
    if not settings.LANGFUSE_PROMPT_METADATA_ENABLED:
        return {}
    lineage: dict[str, str] = {"prompt_label": settings.CHAT_PROMPT_LABEL[:64]}
    if versions := settings.chat_prompt_versions:
        compact_versions = ",".join(f"{k}={v}" for k, v in sorted(versions.items()))
        lineage["prompt_versions"] = compact_versions[:190]
    skill_parts: list[str] = []
    for attr in ("email_skill", "video_skill", "image_skill"):
        skill = getattr(settings, attr, None)
        if skill is not None and getattr(skill, "digest", None):
            short_name = attr.removesuffix("_skill")
            skill_parts.append(f"{short_name}={str(skill.digest)[:8]}")
    if skill_parts:
        lineage["skill_digests"] = ",".join(skill_parts)[:190]
    return lineage


def langfuse_trace_metadata(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    agent_id: str | None = None,
    channel: str | None = None,
    trace_name: str | None = None,
    tags: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build RunnableConfig metadata compatible with both checkpoints and Langfuse v4."""
    metadata: dict[str, Any] = dict(extra or {})
    if user_id:
        metadata.setdefault("user_id", user_id)
        metadata["langfuse_user_id"] = user_id
    if session_id:
        metadata["langfuse_session_id"] = session_id
    if agent_id:
        metadata.setdefault("agent_id", agent_id)
    if trace_name:
        metadata["langfuse_trace_name"] = trace_name

    merged_tags: list[str] = []
    if channel:
        merged_tags.append(f"channel:{channel}")
    if agent_id:
        merged_tags.append(f"agent:{agent_id}")
    if tags:
        merged_tags.extend(tags)
    if merged_tags:
        metadata["langfuse_tags"] = list(dict.fromkeys(merged_tags))

    if lineage := prompt_lineage_metadata():
        metadata.update(lineage)
    return metadata


class ObservationHandle:
    """Fail-open handle wrapping an active Langfuse observation."""

    def __init__(self, observation: Any | None, client: Langfuse | None) -> None:
        self._observation = observation
        self._client = client

    @property
    def active(self) -> bool:
        return self._observation is not None

    @property
    def trace_id(self) -> str | None:
        if self._observation is None:
            return None
        try:
            return _normalized_trace_id(getattr(self._observation, "trace_id", None))
        except Exception:
            return None

    def update(
        self,
        *,
        input: Any = None,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: ObservationLevel | None = None,
        status_message: str | None = None,
        usage_details: dict[str, int] | None = None,
        model: str | None = None,
    ) -> None:
        if self._observation is None:
            return
        kwargs: dict[str, Any] = {}
        if input is not None:
            kwargs["input"] = input
        if output is not None:
            kwargs["output"] = output
        if metadata is not None:
            kwargs["metadata"] = metadata
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = status_message
        if usage_details is not None:
            kwargs["usage_details"] = usage_details
        if model is not None:
            kwargs["model"] = model
        if not kwargs:
            return
        try:
            self._observation.update(**kwargs)
        except Exception as exc:
            logger.debug("Langfuse observation update skipped error_type=%s", type(exc).__name__)

    def score(
        self,
        name: str,
        value: float | str | bool,
        *,
        data_type: ScoreDataType | None = None,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._client is None or self._observation is None:
            return
        trace_id = self.trace_id
        if not trace_id:
            return
        _write_score_safe(
            self._client,
            trace_id=trace_id,
            observation_id=getattr(self._observation, "id", None),
            name=name,
            value=value,
            data_type=data_type,
            comment=comment,
            metadata=metadata,
        )

    def online_score(
        self,
        name: str,
        value: float | str | bool,
        *,
        data_type: ScoreDataType | None = None,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
        trace_level: bool = False,
    ) -> None:
        """Emit a runtime score when LANGFUSE_ONLINE_SCORING is enabled."""
        if not settings.LANGFUSE_ONLINE_SCORING:
            return
        if self._client is None or self._observation is None:
            return
        trace_id = self.trace_id
        if not trace_id:
            return
        _write_score_safe(
            self._client,
            trace_id=trace_id,
            observation_id=None if trace_level else getattr(self._observation, "id", None),
            name=name,
            value=value,
            data_type=data_type,
            comment=comment,
            metadata=metadata,
        )


@contextmanager
def langfuse_observation(
    name: str,
    *,
    as_type: ObservationType = "span",
    enabled: bool = True,
    trace_id: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    tags: list[str] | None = None,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
) -> Iterator[ObservationHandle]:
    """Open a fail-open Langfuse observation that never blocks or breaks business logic."""
    if not enabled:
        yield ObservationHandle(None, None)
        return
    client = langfuse_client()
    if client is None:
        yield ObservationHandle(None, None)
        return

    stack = ExitStack()
    observation: Any | None = None
    try:
        obs_kwargs: dict[str, Any] = {
            "name": name,
            "as_type": as_type,
        }
        valid_trace_id = _normalized_trace_id(trace_id)
        if valid_trace_id is not None and current_langfuse_trace_id() != valid_trace_id:
            obs_kwargs["trace_context"] = TraceContext(trace_id=valid_trace_id)
        if input is not None:
            obs_kwargs["input"] = input
        if metadata is not None:
            obs_kwargs["metadata"] = metadata
        if model is not None:
            obs_kwargs["model"] = model
        observation = stack.enter_context(client.start_as_current_observation(**obs_kwargs))
        attr_kwargs: dict[str, Any] = {}
        if user_id:
            attr_kwargs["user_id"] = user_id
        if session_id:
            attr_kwargs["session_id"] = session_id
        if tags:
            attr_kwargs["tags"] = list(dict.fromkeys(tags))
        if settings.LANGFUSE_ENVIRONMENT:
            attr_kwargs["environment"] = settings.LANGFUSE_ENVIRONMENT
        if attr_kwargs:
            stack.enter_context(propagate_attributes(**attr_kwargs))
    except Exception as exc:
        logger.debug(
            "Langfuse observation enter skipped name=%s error_type=%s", name, type(exc).__name__
        )
        try:
            stack.close()
        except Exception:
            pass
        yield ObservationHandle(None, None)
        return

    handle = ObservationHandle(observation, client)
    try:
        yield handle
    except (asyncio.CancelledError, concurrent.futures.CancelledError, GeneratorExit):
        handle.update(level="WARNING", status_message="cancelled")
        raise
    except Exception as exc:
        handle.update(level="ERROR", status_message=type(exc).__name__)
        raise
    finally:
        try:
            stack.close()
        except Exception as exc:
            logger.debug(
                "Langfuse observation exit skipped name=%s error_type=%s", name, type(exc).__name__
            )


def update_current_observation_metadata(metadata: dict[str, Any]) -> None:
    """Attach safe diagnostic metrics to the currently active Langfuse observation."""
    if not metadata:
        return
    client = langfuse_client()
    if client is None:
        return
    try:
        client.update_current_span(metadata=metadata)
    except Exception as exc:
        logger.debug("Langfuse span metadata update skipped error_type=%s", type(exc).__name__)


def record_online_score(
    name: str,
    value: float | str | bool,
    *,
    data_type: ScoreDataType | None = None,
    comment: str | None = None,
    metadata: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> bool:
    """Attach a deterministic online score to the current (or given) Langfuse trace."""
    if not settings.LANGFUSE_ONLINE_SCORING:
        return False
    client = langfuse_client()
    if client is None:
        return False
    resolved_trace = _normalized_trace_id(trace_id) or current_langfuse_trace_id()
    if not resolved_trace:
        return False
    return _write_score_safe(
        client,
        trace_id=resolved_trace,
        name=name,
        value=value,
        data_type=data_type,
        comment=comment,
        metadata=metadata,
    )


def record_langfuse_feedback(
    *,
    run_id: str,
    key: str,
    score: float,
    comment: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Record explicit user feedback from /feedback into Langfuse Scores."""
    client = langfuse_client()
    if client is None:
        return False
    trace_id = resolve_run_trace_id(run_id)
    if not trace_id:
        return False
    return _write_score_safe(
        client,
        trace_id=trace_id,
        name=key,
        value=float(score),
        data_type="NUMERIC",
        comment=comment,
        metadata={**(metadata or {}), "run_id": run_id, "source": "user_feedback"},
    )


def record_langfuse_event(
    name: str,
    *,
    as_type: ObservationType = "span",
    enabled: bool = True,
    trace_id: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    tags: list[str] | None = None,
    input: Any = None,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
    level: ObservationLevel | None = None,
    status_message: str | None = None,
    scores: dict[str, float | str | bool] | None = None,
) -> None:
    """Emit a self-contained fail-open observation for point-in-time events such as ASR finals."""
    with langfuse_observation(
        name,
        as_type=as_type,
        enabled=enabled,
        trace_id=trace_id,
        user_id=user_id,
        session_id=session_id,
        tags=tags,
        input=input,
        metadata=metadata,
    ) as obs:
        obs.update(output=output, level=level, status_message=status_message)
        if scores:
            for score_name, score_value in scores.items():
                obs.online_score(score_name, score_value, trace_level=True)
