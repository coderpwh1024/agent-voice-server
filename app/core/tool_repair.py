"""Share a single format-correction attempt and evidence normalization across a turn."""

import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


@dataclass
class _Budget:
    used: bool = False


# Child tasks share this turn's budget even when the reads run concurrently.
_budget: ContextVar[_Budget | None] = ContextVar("tool_repair", default=None)


@contextmanager
def repair_budget() -> Iterator[None]:
    if _budget.get() is not None:
        yield
        return
    token = _budget.set(_Budget())
    try:
        yield
    finally:
        _budget.reset(token)


def was_repaired() -> bool:
    budget = _budget.get()
    return budget is not None and budget.used


def allow_repair() -> bool:
    budget = _budget.get()
    if budget is None:
        return True
    if budget.used:
        return False
    budget.used = True
    return True


def normalize_evidence(text: str) -> str:
    """Normalize punctuation and whitespace so minor copy variations don't break authorization."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in normalized if ch.isalnum())


def evidence_matches(evidence: str, text: str) -> bool:
    """Verify the model anchored its action to the full current user turn, not history or a fragment."""
    left, right = normalize_evidence(evidence), normalize_evidence(text)
    if left and right:
        return left == right
    return bool(text.strip()) and evidence.strip() == text.strip()


def compact_schema(value: Any, *, drop_properties: frozenset[str] = frozenset()) -> Any:
    """Drop cosmetic JSON Schema titles and excluded fields without altering contracts."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for k, v in value.items():
            if k == "title":
                continue
            if k == "properties" and isinstance(v, dict) and drop_properties:
                result[k] = {
                    pk: compact_schema(pv, drop_properties=drop_properties)
                    for pk, pv in v.items()
                    if pk not in drop_properties
                }
            elif k == "required" and isinstance(v, list) and drop_properties:
                filtered = [item for item in v if item not in drop_properties]
                if filtered:
                    result[k] = filtered
            else:
                result[k] = compact_schema(v, drop_properties=drop_properties)
        return result
    if isinstance(value, list):
        return [compact_schema(item, drop_properties=drop_properties) for item in value]
    return value


def repair_prompt(prompt: list[BaseMessage], reason: str) -> list[BaseMessage]:
    # Malformed JSON must not be replayed as a provider tool call or as an instruction.
    call_id = str(uuid4())
    return [
        *prompt,
        AIMessage(
            content="", tool_calls=[{"id": call_id, "name": "validate_tool_call", "args": {}}]
        ),
        ToolMessage(
            tool_call_id=call_id,
            status="error",
            content=f"{reason}。仅按已提供的工具格式纠正一次，不能改变用户要求、补造授权或调整业务参数。",
        ),
    ]
