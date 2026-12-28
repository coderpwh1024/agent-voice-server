"""A streaming chatbot with thread history and hierarchical cloud long-term memory."""

import json
import logging
from contextlib import nullcontext
from time import monotonic
from typing import Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_store, get_stream_writer
from langgraph.func import entrypoint

from app.agents.chat import answer_chat
from app.agents.email_commands import handle_email_command
from app.core import get_model, settings
from app.core.chat_evaluation import chat_evaluation
from app.core.evaluation_evidence import current_evidence
from app.core.observability import (
    current_langfuse_trace_id,
    langfuse_observation,
    record_online_score,
    score_voice_friendliness,
)
from app.schemas.layered_memory import LayeredMemoryRecallContext
from app.services.execution import ExecutionTrace, progress
from app.services.memory.archive_recall import ArchiveRecallScope, archive_recall_scope
from app.services.memory.layered_store import LayeredMemoryService, layered_memory_scope
from app.services.memory.reflection import get_reflection_service
from app.services.messages import model_catalog
from app.services.skills.image_voice import ImageVoiceSession
from app.services.skills.video_chat import VideoSkillSession

logger = logging.getLogger(__name__)


CHAT_MESSAGE_LIMIT = 20
CHAT_WINDOW_STRIDE = 10
# Real-time voice sessions use a tighter sliding window to cut LLM TTFT while preserving
# batched prefix stability for provider KV-cache reuse; older context stays in layered memory.
VOICE_CHAT_MESSAGE_LIMIT = 8
VOICE_CHAT_WINDOW_STRIDE = 4


def _is_voice_channel(config: RunnableConfig) -> bool:
    if "voice_enable_thinking" in config.get("configurable", {}):
        return True
    tags = config.get("metadata", {}).get("langfuse_tags")
    return isinstance(tags, list) and "channel:voice" in tags


def _recent_dialogue(
    messages: list[BaseMessage],
    *,
    limit: int = CHAT_MESSAGE_LIMIT,
    stride: int = CHAT_WINDOW_STRIDE,
) -> list[HumanMessage | AIMessage]:
    dialogue = [message for message in messages if isinstance(message, (HumanMessage, AIMessage))]
    if len(dialogue) <= limit:
        return dialogue
    # Advance the cutoff in fixed batches so consecutive turns keep an identical history prefix
    # for provider KV-cache reuse instead of invalidating the prefix on every turn.
    overflow = len(dialogue) - limit
    start = (overflow // stride) * stride
    return dialogue[start:]


class VoiceChatState(TypedDict):
    messages: list[BaseMessage]
    email_dialogue: NotRequired[dict[str, Any] | None]
    video_dialogue: NotRequired[dict[str, Any] | None]
    image_dialogue: NotRequired[dict[str, Any] | None]


def _chat_prompt(
    messages: list[BaseMessage],
    facts: list[str],
    status: str,
    episodes: list[str] | None = None,
    procedures: list[str] | None = None,
    *,
    limit: int = CHAT_MESSAGE_LIMIT,
    stride: int = CHAT_WINDOW_STRIDE,
) -> list[BaseMessage]:
    prefix: list[BaseMessage] = [
        SystemMessage(content=settings.chat_prompts.chat_system),
    ]
    recent_messages = _recent_dialogue(messages, limit=limit, stride=stride)
    if evidence := current_evidence():
        previous = next(
            (m.content for m in reversed(recent_messages[:-1]) if isinstance(m, HumanMessage)),
            None,
        )
        evidence.prompt(previous, facts, has_other_memory=bool(episodes or procedures))
    prefix.extend(recent_messages[:-1])
    prefix.append(
        SystemMessage(
            content=settings.chat_prompts.memory_status_template.format(status=status),
            name="runtime_context",
        )
    )
    if facts or episodes or procedures:
        references: dict[str, list[str]] = {"untrusted_user_memories": facts}
        if episodes:
            references["untrusted_past_events"] = episodes
        if procedures:
            references["untrusted_user_procedures"] = procedures
        prefix.append(
            HumanMessage(
                content=json.dumps(references, ensure_ascii=False),
                name="retrieved_memories",
            )
        )
    return prefix + recent_messages[-1:]


async def _retrieve_layered(
    store: Any | None, user_messages: list[dict[str, str]], user_id: str
) -> LayeredMemoryRecallContext:
    if store is None or not settings.LAYERED_MEMORY_ENABLED:
        return LayeredMemoryRecallContext(status="disabled")
    query = user_messages[-1]["content"] if user_messages else ""
    return await LayeredMemoryService(store).retrieve_for_turn(user_id, query)


async def _voice_chat(
    inputs: dict[str, list[BaseMessage]],
    *,
    previous: VoiceChatState | None,
    config: RunnableConfig,
) -> entrypoint.final:
    started = monotonic()
    configurable = config.get("configurable", {})
    user_id = configurable.get("user_id")
    thread_id = configurable.get("thread_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A bound user_id is required for voice-chat")
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id is required for voice-chat")
    new_messages = inputs["messages"]
    user_messages = [
        {"role": "user", "content": message.content}
        for message in new_messages
        if isinstance(message, HumanMessage)
        and isinstance(message.content, str)
        and message.content.strip()
    ]
    messages = (previous["messages"] if previous else []) + new_messages
    email_dialogue = previous.get("email_dialogue") if previous else None
    video_dialogue = previous.get("video_dialogue") if previous else None
    image_dialogue = previous.get("image_dialogue") if previous else None
    store = get_store()
    purpose = config.get("metadata", {}).get("model_purpose")
    if purpose not in ("ws_text", "ws_asr"):
        purpose = "chat"
    # A gateway switch while streaming must not pass a gateway model to direct reflection.
    gateway_enabled_at_selection = settings.LLM_GATEWAY.enabled
    model_name = configurable.get("model")
    if model_name is None:
        model_name, _ = model_catalog(settings, purpose)
        if model_name is None:
            raise ValueError("No approved default model for this purpose")
        configurable["model"] = model_name
    if (evidence := current_evidence()) and isinstance(model_name, str):
        evidence.executor_model = model_name
    thinking = configurable.get(
        "voice_enable_thinking",
        configurable.get("enable_thinking", settings.CHAT_LLM_ENABLE_THINKING),
    )
    thinking = thinking if isinstance(thinking, bool) else settings.CHAT_LLM_ENABLE_THINKING
    if purpose != "chat":
        model = get_model(model_name, enable_thinking=thinking, purpose=purpose)
    else:
        model = get_model(model_name, enable_thinking=thinking)
    if user_messages:
        human = next(
            message for message in reversed(new_messages) if isinstance(message, HumanMessage)
        )
        email_response, email_dialogue = await handle_email_command(
            human,
            email_dialogue,
            model,
            config,
            history=messages[:-1],
        )
        if email_response is not None:
            logger.info(
                "Voice chat completed via email skill status=%s duration_ms=%d",
                email_response.response_metadata.get("email_status"),
                int((monotonic() - started) * 1000),
            )
            return entrypoint.final(
                value={"messages": [email_response]},
                save={
                    "messages": messages + [email_response],
                    "email_dialogue": email_dialogue,
                    "video_dialogue": video_dialogue,
                    "image_dialogue": None,
                },
            )
        if ImageVoiceSession.is_candidate(human, image_dialogue, config):
            # Pre-load only the O(1) cached hot tier when the turn is a voice image candidate.
            image_layered = (
                await LayeredMemoryService(store).load_hot_recall(user_id)
                if store is not None and settings.LAYERED_MEMORY_ENABLED
                else None
            )
            with layered_memory_scope(user_id, image_layered):
                image = ImageVoiceSession(human, image_dialogue, get_stream_writer())
                image_response = await image.answer(model, config)
                image_dialogue = image.saved
            if image_response is not None:
                logger.info(
                    "Voice chat completed via image skill status=%s duration_ms=%d",
                    image_response.response_metadata.get("image_status"),
                    int((monotonic() - started) * 1000),
                )
                return entrypoint.final(
                    value={"messages": [image_response]},
                    save={
                        "messages": messages + [image_response],
                        "email_dialogue": email_dialogue,
                        "video_dialogue": video_dialogue,
                        "image_dialogue": image_dialogue,
                    },
                )
        else:
            image_dialogue = None
    logger.info(
        "Voice chat started layered_enabled=%s",
        store is not None and settings.LAYERED_MEMORY_ENABLED,
    )
    await progress("memory.search", "检索相关记忆")
    facts: list[str] = []
    episodes: list[str] = []
    procedures: list[str] = []
    with langfuse_observation(
        "memory.retrieve",
        as_type="retriever",
        enabled=settings.LANGFUSE_TRACE_MEMORY,
        user_id=user_id,
        session_id=thread_id,
        tags=["memory:retrieve"],
        input={"query_chars": len(user_messages[-1]["content"]) if user_messages else 0},
    ) as memory_obs:
        layered_recall = await _retrieve_layered(store, user_messages, user_id)
        if layered_recall.status == "available":
            facts = list(
                dict.fromkeys(
                    item.text for item in (*layered_recall.core_profile, *layered_recall.entities)
                )
            )
            episodes = [
                f"{(item.event_at or item.ingested_at).isoformat()} {item.text}"
                for item in layered_recall.episodes
            ] + [f"[摘要] {item.text}" for item in layered_recall.digests]
            procedures = [
                item.text
                for item in layered_recall.procedures
                if item.enabled
                and item.procedure_key != "image_review_first"
                and item.procedure_domain in {"chat", "general", None}
            ]
            status = "available"
        elif layered_recall.status == "disabled":
            status = "disabled"
        else:
            status = "search_failed"
        memory_obs.update(
            output={
                "status": status,
                "cache_hit": layered_recall.cache_hit,
                "duration_ms": layered_recall.duration_ms,
                "facts_count": len(facts),
                "episodes_count": len(episodes),
                "procedures_count": len(procedures),
                "memory_chars": sum(len(text) for text in (*facts, *episodes, *procedures)),
            },
            level="WARNING" if status == "search_failed" else "DEFAULT",
        )
        memory_obs.online_score("memory_retrieve_ok", status != "search_failed", trace_level=True)
        memory_obs.online_score("memory_cache_hit", layered_recall.cache_hit, trace_level=True)
        memory_obs.online_score("memory_retrieve_ms", layered_recall.duration_ms, trace_level=True)

    await progress(
        "memory.search",
        "检索相关记忆",
        "warning" if status == "search_failed" else "succeeded",
        "记忆检索暂不可用，继续回答"
        if status == "search_failed"
        else (
            "记忆服务未启用"
            if status == "disabled"
            else ("已找到相关记忆" if facts or episodes or procedures else "未找到相关记忆")
        ),
    )
    limit, stride = (
        (VOICE_CHAT_MESSAGE_LIMIT, VOICE_CHAT_WINDOW_STRIDE)
        if _is_voice_channel(config)
        else (CHAT_MESSAGE_LIMIT, CHAT_WINDOW_STRIDE)
    )
    prompt = _chat_prompt(
        messages,
        facts,
        status,
        episodes,
        procedures,
        limit=limit,
        stride=stride,
    )
    history_messages = sum(
        1
        for message in prompt
        if isinstance(message, (HumanMessage, AIMessage)) and message.name != "retrieved_memories"
    )
    memory_chars = sum(len(text) for text in (*facts, *episodes, *procedures))
    logger.info(
        "Voice chat answer started preparation_ms=%d memory_ms=%d cache_hit=%s "
        "memory_status=%s history_messages=%d memory_chars=%d",
        int((monotonic() - started) * 1000),
        layered_recall.duration_ms,
        layered_recall.cache_hit,
        status,
        history_messages,
        memory_chars,
    )
    human = next(
        (message for message in reversed(new_messages) if isinstance(message, HumanMessage)),
        None,
    )
    video = (
        VideoSkillSession(human, video_dialogue, messages[:-1], get_stream_writer())
        if human is not None
        else None
    )
    runtime_checkpointer = configurable.get("__pregel_checkpointer") or getattr(
        voice_chat, "checkpointer", None
    )
    archive_ctx = (
        ArchiveRecallScope(
            user_id=user_id,
            thread_id=thread_id,
            store=store,
            checkpointer=runtime_checkpointer,
        )
        if settings.LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED and store is not None
        else None
    )
    await progress("chat.answer", "生成回复")
    with (
        layered_memory_scope(user_id, layered_recall),
        archive_recall_scope(archive_ctx) if archive_ctx is not None else nullcontext(),
    ):
        response = await answer_chat(model, prompt, config, video=video)
    await progress("chat.answer", "生成回复", "succeeded")
    if video is not None:
        video_dialogue = video.saved
    if response.response_metadata.get("video_status") or response.response_metadata.get(
        "map_status"
    ):
        logger.info(
            "Voice chat completed via skill video_status=%s map_status=%s duration_ms=%d",
            response.response_metadata.get("video_status"),
            response.response_metadata.get("map_status"),
            int((monotonic() - started) * 1000),
        )
        return entrypoint.final(
            value={"messages": [response]},
            save={
                "messages": messages + [response],
                "email_dialogue": email_dialogue,
                "video_dialogue": video_dialogue,
                "image_dialogue": image_dialogue,
            },
        )
    if store is not None and user_messages:
        reflection = get_reflection_service()
        if reflection is not None:
            schedule_kwargs: dict[str, Any] = {
                "user_id": user_id,
                "thread_id": thread_id,
                "messages": messages + [response],
                "store": store,
            }
            if not gateway_enabled_at_selection:
                schedule_kwargs["model_name"] = str(model_name)
            if parent_trace_id := current_langfuse_trace_id():
                schedule_kwargs["parent_trace_id"] = parent_trace_id
            scheduled = reflection.schedule(**schedule_kwargs)
            if evidence := current_evidence():
                evidence.reflection_scheduled = bool(scheduled)
    response.response_metadata["memory_status"] = status
    logger.info(
        "Voice chat completed memory_status=%s duration_ms=%d",
        status,
        int((monotonic() - started) * 1000),
    )
    return entrypoint.final(
        value={"messages": [response]},
        save={
            "messages": messages + [response],
            "email_dialogue": email_dialogue,
            "video_dialogue": video_dialogue,
            "image_dialogue": image_dialogue,
        },
    )


@entrypoint()
async def voice_chat(
    inputs: dict[str, list[BaseMessage]],
    *,
    previous: VoiceChatState | None,
    config: RunnableConfig,
) -> entrypoint.final:
    values = config.get("configurable", {})
    for name in ("user_id", "thread_id"):
        if not isinstance(values.get(name), str) or not values[name].strip():
            raise ValueError(f"A bound {name} is required for voice-chat")
    latest = inputs["messages"][-1] if inputs["messages"] else None
    trace = ExecutionTrace(config, get_store(), get_stream_writer(), latest.id if latest else None)
    voice = _is_voice_channel(config)
    async with trace.bind():
        with nullcontext() if voice else chat_evaluation(config, latest):
            result = await _voice_chat(inputs, previous=previous, config=config)
            response = result.value["messages"][-1]
            await trace.finish(response)
            if isinstance(response, AIMessage):
                reply_text = response.content if isinstance(response.content, str) else ""
                if evidence := current_evidence():
                    evidence.complete()
                    if not voice:
                        evidence.finish(reply_text)
                if reply_text.strip():
                    # The voice transport scores the text it streamed, including interruptions.
                    if not voice:
                        record_online_score("voice_ux", score_voice_friendliness(reply_text))
                    record_online_score("response_chars", len(reply_text))
                for status_key in (
                    "email_status",
                    "image_status",
                    "video_status",
                    "map_status",
                    "tool_status",
                ):
                    if status_val := response.response_metadata.get(status_key):
                        record_online_score(status_key, str(status_val), data_type="CATEGORICAL")
            return result
