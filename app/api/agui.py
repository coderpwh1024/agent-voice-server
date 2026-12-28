"""AG-UI protocol endpoint for the agent service.

Exposes any agent in the service over the AG-UI protocol (https://docs.ag-ui.com)
so it can be used with AG-UI compatible frontends like CopilotKit. The
LangGraph -> AG-UI event translation is handled by the official `ag-ui-langgraph`
package; this module only wires it into the service's agent registry, auth, and
tracing.
"""

import logging
from collections.abc import AsyncGenerator
from typing import Any
from uuid import uuid4

from ag_ui.core import EventType, RunAgentInput
from ag_ui.encoder import EventEncoder
from ag_ui_langgraph import LangGraphAgent
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.agents import DEFAULT_AGENT, AgentGraph
from app.api.dependencies import get_agent, repository, run_repository
from app.core.observability import (
    langfuse_callbacks,
    langfuse_run_callbacks,
    langfuse_trace_metadata,
)
from app.repositories.voice import VoiceRepository
from app.schemas.location import DeviceLocation
from app.services.agent_runner import thread_guard
from app.services.auth import authorize_thread, bind_user
from app.services.chat import RESERVED_CONFIGURABLE_KEYS
from app.services.location import device_location_events, needs_device_location
from app.services.messages import ensure_model_available

logger = logging.getLogger(__name__)


router = APIRouter(prefix="/agui")


def _base_config(input_data: RunAgentInput, agent_id: str) -> RunnableConfig:
    """Build the base RunnableConfig for an AG-UI run.

    Clients can pass configurable values (e.g. `model`, `user_id`, or custom agent
    config) in `forwardedProps.configurable` - the AG-UI equivalent of the vanilla
    API's `model` / `user_id` / `agent_config` fields. `thread_id` is taken from
    the AG-UI input by the `ag-ui-langgraph` package itself.
    """
    forwarded: dict[str, Any] = input_data.forwarded_props or {}
    configurable = forwarded.get("configurable") or {}
    if not isinstance(configurable, dict):
        raise HTTPException(status_code=422, detail="forwardedProps.configurable must be an object")
    if overlap := RESERVED_CONFIGURABLE_KEYS & configurable.keys():
        raise HTTPException(
            status_code=422,
            detail=f"forwardedProps.configurable contains reserved keys: {overlap}",
        )

    if (model := configurable.get("model")) is not None:
        ensure_model_available(model)

    configurable = dict(configurable)
    user_id = configurable.setdefault("user_id", str(uuid4()))

    return RunnableConfig(
        configurable=configurable,
        # Recorded in checkpoint metadata so AG-UI threads show up in /threads too.
        metadata=langfuse_trace_metadata(
            user_id=user_id,
            session_id=input_data.thread_id,
            agent_id=agent_id,
            channel="agui",
            trace_name=f"agui.{agent_id}",
            extra={"execution_run_id": input_data.run_id, "model_purpose": "chat"},
        ),
    )


async def _event_stream(
    agent_id: str,
    graph: AgentGraph,
    input_data: RunAgentInput,
    config: RunnableConfig,
    encoder: EventEncoder,
    repo: VoiceRepository | None = None,
    location: DeviceLocation | None = None,
) -> AsyncGenerator[str, None]:
    events = _scoped_event_stream(agent_id, graph, input_data, config, encoder, repo)
    async for event in device_location_events(events, location):
        yield event


async def _scoped_event_stream(
    agent_id: str,
    graph: AgentGraph,
    input_data: RunAgentInput,
    config: RunnableConfig,
    encoder: EventEncoder,
    repo: VoiceRepository | None,
) -> AsyncGenerator[str, None]:
    async with thread_guard(repo, input_data.thread_id):
        agent = LangGraphAgent(name=agent_id, graph=graph, config=config)  # type: ignore[arg-type]
        async for event in agent.run(input_data):
            if event.type == EventType.RAW:
                continue
            yield encoder.encode(event)


@router.post("/run", operation_id="agui_run_default")
@router.post("/{agent_id}/run", operation_id="agui_run")
async def agui_run(
    input_data: RunAgentInput, request: Request, agent_id: str = DEFAULT_AGENT
) -> StreamingResponse:
    """
    Run an agent over the AG-UI protocol, streaming AG-UI events via SSE.

    Point an AG-UI client (e.g. CopilotKit's runtime or HttpAgent) at this endpoint.
    Use the same threadId across runs to continue a conversation - threads are
    persisted in the service's checkpointer and shared with the vanilla API.
    """
    try:
        graph: AgentGraph = get_agent(agent_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")

    props = dict(input_data.forwarded_props or {})
    location = None
    if props.get("device_location") is not None:
        try:
            location = DeviceLocation.model_validate(props.pop("device_location"))
        except ValidationError:
            raise HTTPException(422, "Invalid device location") from None
    latest_message = input_data.messages[-1] if input_data.messages else None
    latest_content = getattr(latest_message, "content", None)
    if (
        not isinstance(latest_content, str)
        or not needs_device_location(latest_content)
        or (location is not None and not location.is_fresh())
    ):
        location = None
    configurable = props.get("configurable") or {}
    if not isinstance(configurable, dict):
        raise HTTPException(422, "configurable must be an object")
    configurable = dict(configurable)
    runs = run_repository(request)
    requested_user = configurable.get("user_id")
    if request.state.principal.admin and not requested_user and runs and input_data.run_id:
        requested_user = await runs.run_user_id(input_data.run_id, input_data.thread_id)
    configurable["user_id"] = bind_user(request.state.principal, requested_user)
    props["configurable"] = configurable
    input_data.forwarded_props = props
    repo = repository(request)
    await authorize_thread(
        repo,
        graph,
        input_data.thread_id,
        agent_id,
        request.state.principal,
        configurable["user_id"],
        create=True,
    )
    config = _base_config(input_data, agent_id)
    config["configurable"]["authenticated_user_id"] = request.state.principal.user_id
    trace_id, callbacks = langfuse_run_callbacks()
    if runs and input_data.run_id:
        registered = await runs.register_run(
            str(input_data.run_id), configurable["user_id"], input_data.thread_id, trace_id=trace_id
        )
        if registered != trace_id and callbacks:
            callbacks = langfuse_callbacks(trace_id=registered) if registered else []
            # Resuming a run still traces its continuation, without a second chat.turn root.
            trace_id = None
    if callbacks and trace_id:
        config["metadata"]["evaluation_trace_id"] = trace_id
    config["callbacks"] = callbacks
    encoder = EventEncoder(accept=request.headers.get("accept", ""))
    return StreamingResponse(
        _event_stream(agent_id, graph, input_data, config, encoder, repo, location),
        media_type=encoder.get_content_type(),
    )
