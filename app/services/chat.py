import asyncio
import logging
from time import monotonic
from typing import Any, Literal
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import ValidationError
from uuid_utils.compat import uuid7

from app.agents import AgentGraph
from app.core.exceptions import ServiceError
from app.core.observability import langfuse_run_callbacks, langfuse_trace_metadata
from app.core.settings import settings
from app.repositories.runs import RunRepository
from app.repositories.voice import VoiceRepository
from app.schemas import ChatMessage, UserInput
from app.schemas.execution import MemoryConfirmation
from app.services.agent_runner import delivery_context
from app.services.location import device_location_scope, needs_device_location
from app.services.messages import ensure_model_available, langchain_to_chat_message

logger = logging.getLogger(__name__)

RESERVED_CONFIGURABLE_KEYS: frozenset[str] = frozenset(
    {
        "thread_id",
        "checkpoint_id",
        "checkpoint_ns",
        "authenticated_user_id",
        "execution_run_id",
        "execution_response_id",
        "evaluation_trace_id",
        "local_memory",
        "device_location",
        "memory_mode",
        "model_purpose",
        "input_source",
        "voice_enable_thinking",
    }
)
_HTTP_RESERVED_CONFIGURABLE_KEYS: frozenset[str] = RESERVED_CONFIGURABLE_KEYS | {"user_id", "model"}


async def build_run_input(
    user_input: UserInput,
    agent: AgentGraph,
    agent_id: str,
    repo: VoiceRepository | None = None,
    *,
    runs: RunRepository | None = None,
    auto_resume: bool = True,
    authenticated_user_id: str | None = None,
    channel: str = "http",
    model_purpose: Literal["chat", "ws_text", "ws_asr"] = "chat",
    trace_id: str | None = None,
) -> tuple[dict[str, Any], UUID]:
    """
    Parse user input and handle any required interrupt resumption.
    Returns kwargs for agent invocation and the run_id.
    """
    started = monotonic()
    run_id = uuid7()
    thread_id = user_input.thread_id or str(uuid4())
    user_id = user_input.user_id or str(uuid4())

    configurable: dict[str, Any] = {"thread_id": thread_id, "user_id": user_id}
    if user_input.model is not None:
        ensure_model_available(user_input.model, purpose=model_purpose)
        configurable["model"] = user_input.model

    if user_input.agent_config:
        # Check for reserved keys (including 'model' and 'user_id' even if not in configurable)
        if overlap := _HTTP_RESERVED_CONFIGURABLE_KEYS & user_input.agent_config.keys():
            raise ServiceError(
                status_code=422,
                detail=f"agent_config contains reserved keys: {overlap}",
            )
        if "memory_confirmation" in user_input.agent_config:
            try:
                MemoryConfirmation.model_validate(user_input.agent_config["memory_confirmation"])
            except ValidationError:
                raise ServiceError(422, "Invalid memory confirmation") from None
        configurable.update(user_input.agent_config)

    configurable["authenticated_user_id"] = authenticated_user_id

    trace_id, callbacks = langfuse_run_callbacks(
        enabled=channel != "voice" or settings.LANGFUSE_TRACE_VOICE, trace_id=trace_id
    )
    config = RunnableConfig(
        configurable=configurable,
        metadata=langfuse_trace_metadata(
            user_id=user_id,
            session_id=thread_id,
            agent_id=agent_id,
            channel=channel,
            trace_name=f"{channel}.{agent_id}",
            extra={
                "execution_run_id": str(run_id),
                "model_purpose": model_purpose,
                **({"evaluation_trace_id": trace_id} if trace_id and channel != "voice" else {}),
            },
        ),
        run_id=run_id,
        callbacks=callbacks,
    )

    state_ms = 0
    interrupted_tasks: list[Any] = []
    if auto_resume:
        state_started = monotonic()
        state = await agent.aget_state(config=config)
        state_ms = int((monotonic() - state_started) * 1000)
        interrupted_tasks = [
            task for task in state.tasks if hasattr(task, "interrupts") and task.interrupts
        ]

    resumed = bool(interrupted_tasks and auto_resume)
    delivery_ms = 0
    context: list[Any] = []
    input: Command | dict[str, Any]
    if repo and not resumed:
        delivery_started = monotonic()
        context, _ = await asyncio.gather(
            delivery_context(repo, agent, thread_id),
            repo.register_run(str(run_id), user_id, thread_id, trace_id=trace_id),
        )
        delivery_ms = int((monotonic() - delivery_started) * 1000)
    elif registry := repo or runs:
        await registry.register_run(str(run_id), user_id, thread_id, trace_id=trace_id)
    if resumed:
        # assume user input is response to resume agent execution from interrupt
        input = Command(resume=user_input.message)
    else:
        input = {"messages": context + [HumanMessage(content=user_input.message)]}

    kwargs = {
        "input": input,
        "config": config,
    }
    if (
        user_input.device_location is not None
        and user_input.device_location.is_fresh()
        and needs_device_location(user_input.message)
    ):
        kwargs["_device_location"] = user_input.device_location

    logger.info(
        "Run input prepared run_id=%s agent_id=%s auto_resume=%s resumed=%s "
        "delivery_messages=%d state_ms=%d delivery_ms=%d duration_ms=%d",
        run_id,
        agent_id,
        auto_resume,
        resumed,
        len(context),
        state_ms,
        delivery_ms,
        int((monotonic() - started) * 1000),
    )
    return kwargs, run_id


async def invoke_agent(
    user_input: UserInput,
    agent: AgentGraph,
    agent_id: str,
    repo: VoiceRepository | None,
    *,
    runs: RunRepository | None = None,
    authenticated_user_id: str | None = None,
) -> ChatMessage:
    """
    Invoke an agent with user input to retrieve a final response.

    If agent_id is not provided, the default agent will be used.
    Use thread_id to persist and continue a multi-turn conversation. run_id kwarg
    is also attached to messages for recording feedback.
    Use user_id to persist and continue a conversation across multiple threads.
    """
    kwargs, run_id = await build_run_input(
        user_input, agent, agent_id, repo, runs=runs, authenticated_user_id=authenticated_user_id
    )

    try:
        with device_location_scope(kwargs.pop("_device_location", None)):
            response_events: list[tuple[str, Any]] = await agent.ainvoke(**kwargs, stream_mode=["updates", "values"])  # type: ignore # fmt: skip
        response_type, response = response_events[-1]
        # A run that stops on an interrupt reports it on the final event of either stream
        # mode, so check for the interrupt before falling back to the last message.
        if "__interrupt__" in response:
            # Return the value of the first interrupt as an AIMessage
            output = langchain_to_chat_message(
                AIMessage(content=response["__interrupt__"][0].value)
            )
        elif response_type == "values":
            # Normal response, the agent completed successfully
            output = langchain_to_chat_message(response["messages"][-1])
        else:
            raise ValueError(f"Unexpected response type: {response_type}")

        output.run_id = str(run_id)
        return output
    except Exception as exc:
        logger.error("Agent invocation failed run_id=%s error_type=%s", run_id, type(exc).__name__)
        raise ServiceError(status_code=500, detail="Unexpected error") from None
