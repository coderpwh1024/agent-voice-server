"""Link text chat turns to the active trace without duplicating WebSocket observations."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.core.evaluation_evidence import EvaluationEvidence, capture_evidence, current_evidence
from app.core.observability import langfuse_observation
from app.core.settings import settings


class ChatScorer(Protocol):
    def notify(
        self,
        session: str,
        trace: str,
        *,
        user: str,
        answer: str,
        evidence: EvaluationEvidence,
    ) -> None: ...


_scorer: ChatScorer | None = None


def set_chat_scorer(scorer: ChatScorer | None) -> None:
    global _scorer
    _scorer = scorer


@contextmanager
def chat_evaluation(config: RunnableConfig, latest: BaseMessage | None) -> Iterator[None]:
    metadata = config.get("metadata", {})
    tags = metadata.get("langfuse_tags")
    trace = metadata.get("evaluation_trace_id")
    session = config.get("configurable", {}).get("thread_id")
    if (
        not isinstance(tags, list)
        or "channel:voice" in tags
        or not any(tag in tags for tag in ("channel:http", "channel:sse", "channel:agui"))
        or not isinstance(session, str)
        or metadata.get("langfuse_session_id", session) != session
        or current_evidence() is not None
        or not isinstance(trace, str)
        or not re.fullmatch("[a-f0-9]{32}", trace)
        or trace == "0" * 32
    ):
        yield
        return
    with langfuse_observation(
        "chat.turn",
        trace_id=trace,
        session_id=session,
        user_id=config.get("configurable", {}).get("user_id"),
    ) as observation:
        scorer = _scorer
        if (
            scorer is None
            or observation.trace_id != trace
            or not settings.ONLINE_JUDGE_MODEL
            or not isinstance(latest, HumanMessage)
            or not isinstance(latest.content, str)
            or not latest.content.strip()
        ):
            yield
            return
        user = latest.content

        def submit(answer: str, evidence: EvaluationEvidence) -> None:
            if _scorer is scorer and settings.ONLINE_JUDGE_MODEL:
                scorer.notify(session, trace, user=user, answer=answer, evidence=evidence)

        with capture_evidence(enabled=True, on_finish=submit):
            yield
