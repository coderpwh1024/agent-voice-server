from collections.abc import Mapping
from typing import Any, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages import ChatMessage as LangchainChatMessage

from app.core import settings
from app.core.exceptions import ServiceError
from app.core.gateway_config import GatewayPurpose
from app.core.settings import Settings
from app.schemas import ChatMessage


def model_catalog(
    config: Settings, purpose: GatewayPurpose = "chat"
) -> tuple[str | None, set[str]]:
    """Expose approved business names only, never a deployment alias or backup."""
    policy = config.LLM_GATEWAY
    route = policy.routes.get(purpose) if policy.enabled is True else None
    if route is None:
        return config.DEFAULT_MODEL, set(config.AVAILABLE_MODELS)
    names = {route.model, *route.alternatives}
    allowed = {
        name
        for name in names
        if (target := route.resolve(name)) is not None
        and target.allow_sensitive
        and (target.provider != "dashscope" or config.is_dashscope_model(name))
    }
    return route.model if route.model in allowed else None, allowed


def ensure_model_available(model: Any, *, purpose: GatewayPurpose = "chat") -> None:
    """Check each channel against its own model policy before running a turn."""
    _, allowed = model_catalog(settings, purpose)
    if not isinstance(model, str) or model not in allowed:
        raise ServiceError(
            status_code=400,
            detail=f"Model '{model}' is not available. Allowed: {sorted(allowed)}",
        )


def convert_message_content_to_string(content: str | list[str | dict]) -> str:
    if isinstance(content, str):
        return content
    text: list[str] = []
    for content_item in content:
        if isinstance(content_item, str):
            text.append(content_item)
            continue
        if content_item["type"] == "text":
            text.append(content_item["text"])
    return "".join(text)


def langchain_to_chat_message(message: BaseMessage) -> ChatMessage:
    """Create a ChatMessage from a LangChain message."""
    match message:
        case HumanMessage():
            human_message = ChatMessage(
                type="human",
                content=convert_message_content_to_string(message.content),
            )
            return human_message
        case AIMessage():
            ai_message = ChatMessage(
                type="ai",
                content=convert_message_content_to_string(message.content),
            )
            if message.tool_calls:
                ai_message.tool_calls = message.tool_calls
            if message.response_metadata:
                ai_message.response_metadata = message.response_metadata
            return ai_message
        case ToolMessage():
            tool_message = ChatMessage(
                type="tool",
                content=convert_message_content_to_string(message.content),
                tool_call_id=message.tool_call_id,
            )
            return tool_message
        case LangchainChatMessage():
            if message.role == "custom":
                custom_message = ChatMessage(
                    type="custom",
                    content="",
                    custom_data=cast(dict[str, Any], message.content[0]),
                )
                return custom_message
            else:
                raise ValueError(f"Unsupported chat message role: {message.role}")
        case _:
            raise ValueError(f"Unsupported message type: {message.__class__.__name__}")


def messages_from_checkpoint(checkpoint: Mapping[str, Any]) -> list[BaseMessage]:
    """Extract a thread's conversation from a raw checkpoint.

    Graph-state agents keep the conversation in the `messages` channel. Functional-API
    (`@entrypoint`) agents keep it in `__previous__` instead, which `aget_state` does not
    surface - it only returns the entrypoint's final value.
    """
    channel_values = checkpoint.get("channel_values") or {}
    messages = channel_values.get("messages")
    if not messages:
        previous = channel_values.get("__previous__")
        if isinstance(previous, Mapping):
            messages = previous.get("messages")
        elif isinstance(previous, list):
            messages = previous
    return [m for m in (messages or []) if isinstance(m, BaseMessage)]


def remove_tool_calls(content: str | list[str | dict]) -> str | list[str | dict]:
    """Remove tool calls from content."""
    if isinstance(content, str):
        return content
    # Currently only Anthropic models stream tool calls, using content item type tool_use.
    return [
        content_item
        for content_item in content
        if isinstance(content_item, str) or content_item["type"] != "tool_use"
    ]
