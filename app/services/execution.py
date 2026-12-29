"""Publish real execution boundaries and retain recoverable PostgreSQL Store snapshots."""

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import StreamWriter
from pydantic import BaseModel

from app.schemas.events import CustomData
from app.schemas.execution import (
    ExecutionImage,
    ExecutionImageResults,
    ExecutionSnapshot,
    ExecutionStatus,
    ExecutionStep,
)
from app.services.messages import convert_message_content_to_string

logger = logging.getLogger(__name__)

_current: ContextVar["ExecutionTrace | None"] = ContextVar("execution_trace", default=None)
_voice_commit: ContextVar[asyncio.Event | None] = ContextVar("voice_commit", default=None)
_SYNC_PERSIST_STAGES = frozenset(
    {
        "email.submit",
        "video.submit",
        "image.submit",
        "memory.command",
        "memory.write",
    }
)


@contextmanager
def voice_commit_scope(committing: asyncio.Event) -> Iterator[None]:
    """Share the write marker with this turn's LangGraph tasks only."""
    token = _voice_commit.set(committing)
    try:
        yield
    finally:
        _voice_commit.reset(token)


@contextmanager
def shielded_commit() -> Iterator[None]:
    """Delay voice interruption during an authorized write, never during tool selection."""
    committing = _voice_commit.get()
    if committing is None or committing.is_set():
        yield
        return
    committing.set()
    try:
        yield
    finally:
        committing.clear()


def confirmation_id(pending: dict[str, Any] | BaseModel) -> str:
    data = pending.model_dump(mode="json") if isinstance(pending, BaseModel) else pending
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def execution_namespace(user_id: str, thread_id: str) -> tuple[str, ...]:
    return ("execution", user_id, thread_id)


async def execution_history(
    store: BaseStore | None, user_id: str, thread_id: str
) -> list[ExecutionSnapshot]:
    if store is None:
        return []
    rows = await store.asearch(execution_namespace(user_id, thread_id), limit=100)
    snapshots = [ExecutionSnapshot.model_validate(row.value) for row in rows]
    for snapshot in snapshots:
        if snapshot.status == "running" and snapshot.updated_at < datetime.now(UTC) - timedelta(
            minutes=5
        ):
            snapshot.status = "unknown"
            for step in snapshot.steps:
                if step.status == "running":
                    step.status = "unknown"
                    step.detail = "执行状态长时间未更新，请核实业务结果后再决定是否重试"
        if snapshot.confirmation and snapshot.confirmation.expires_at <= datetime.now(UTC):
            snapshot.confirmation = None
            if snapshot.status == "waiting_confirmation":
                snapshot.status = "cancelled"
                for step in snapshot.steps:
                    if step.status == "waiting_confirmation":
                        step.status = "cancelled"
                        step.detail = "确认已过期，请重新发起操作"
    return sorted(snapshots, key=lambda item: item.updated_at)


class ExecutionTrace:
    def __init__(
        self,
        config: RunnableConfig,
        store: BaseStore | None,
        writer: StreamWriter,
        input_message_id: str | None,
    ) -> None:
        self.config = config
        metadata = config.get("metadata", {})
        self.snapshot = ExecutionSnapshot(
            run_id=str(metadata.get("execution_run_id") or uuid4()),
            response_id=metadata.get("execution_response_id"),
            message_id=str(uuid4()),
            input_message_id=input_message_id,
        )
        values = config.get("configurable", {})
        self.namespace = execution_namespace(str(values["user_id"]), str(values["thread_id"]))
        self.store = store
        self.writer = writer
        self.started: dict[str, float] = {}
        self._bound = False
        self._pending_snapshot: dict[str, Any] | None = None
        self._persist_task: asyncio.Task[None] | None = None

    async def _drain_persist(self) -> None:
        while self._pending_snapshot is not None:
            payload, self._pending_snapshot = self._pending_snapshot, None
            if self.store is None:
                continue
            try:
                await self.store.aput(self.namespace, self.snapshot.run_id, payload, index=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Execution snapshot background persist failed run_id=%s error_type=%s",
                    self.snapshot.run_id,
                    type(exc).__name__,
                )

    async def _wait_persist(self) -> None:
        task = self._persist_task
        if task is not None and not task.done():
            await task
        if self._persist_task is task:
            self._persist_task = None

    @asynccontextmanager
    async def bind(self) -> AsyncIterator[None]:
        token = _current.set(self)
        self._bound = True
        try:
            yield
        except asyncio.CancelledError:
            await self.abort(True)
            raise
        except Exception:
            await self.abort(False)
            raise
        finally:
            try:
                await self._wait_persist()
            finally:
                self._bound = False
                _current.reset(token)

    async def publish(self, *, persist: Literal["sync", "async"] = "sync") -> None:
        self.snapshot.sequence += 1
        self.snapshot.updated_at = datetime.now(UTC)
        data = self.snapshot.model_dump(mode="json")
        if persist == "async" and self._bound and self.store is not None:
            CustomData(data=data).dispatch(self.writer)
            if self.config.get("callbacks") is not None:
                await adispatch_custom_event("execution.progress", data, config=self.config)
            self._pending_snapshot = data
            if self._persist_task is None or self._persist_task.done():
                self._persist_task = asyncio.create_task(
                    self._drain_persist(),
                    name=f"execution-persist:{self.snapshot.run_id}",
                )
            return
        if self.store is not None:
            self._pending_snapshot = None
            await self._wait_persist()
            await self.store.aput(self.namespace, self.snapshot.run_id, data, index=False)
        CustomData(data=data).dispatch(self.writer)
        if self.config.get("callbacks") is not None:
            await adispatch_custom_event("execution.progress", data, config=self.config)

    async def step(
        self, stage: str, label: str, status: ExecutionStatus = "running", detail: str | None = None
    ) -> None:
        step = next((item for item in reversed(self.snapshot.steps) if item.stage == stage), None)
        if step is None or (status == "running" and step.status != "running"):
            step = ExecutionStep(step_id=str(uuid4()), stage=stage, label=label)
            self.snapshot.steps.append(step)
            self.started[step.step_id] = monotonic()
        step.status = status
        step.detail = detail
        if status != "running":
            step.duration_ms = int((monotonic() - self.started[step.step_id]) * 1000)
        needs_sync = (
            not self._bound or status == "waiting_confirmation" or stage in _SYNC_PERSIST_STAGES
        )
        await self.publish(persist="sync" if needs_sync else "async")

    async def finish(self, response: AIMessage) -> None:
        metadata = response.response_metadata
        outcome: ExecutionStatus = "succeeded"
        business_status = (
            metadata.get("video_status")
            or metadata.get("image_status")
            or metadata.get("email_status")
            # A batch may be partial even when its map query succeeded.
            or metadata.get("tool_status")
            or metadata.get("map_status")
            or metadata.get("memory_status")
        )
        if business_status in {"confirmation_required"}:
            outcome = "waiting_confirmation"
        elif business_status in {
            "draft",
            "clarification",
            "clarification_required",
            "location_required",
            "selection_required",
            "invalid_time",
            "missing",
            "needs_confirmation",
            "plan_ready",
        }:
            outcome = "waiting_input"
        elif business_status in {"unknown", "operation_failed", "submission_unknown", "busy"}:
            outcome = "unknown"
        elif business_status == "cancelled":
            outcome = "cancelled"
        elif business_status == "partial":
            outcome = "warning"
        elif business_status in {
            "invalid",
            "timeout",
            "unavailable",
            "rejected",
            "forbidden",
            "unauthenticated",
            "conflict",
            "not_found",
            "limited",
            "unsupported",
            "no_pending",
            "expired",
        }:
            outcome = "failed"
        if metadata.get("image_status") == "failed":
            outcome = "failed"
        if business_status == "unavailable" and any(
            step.stage == "video.submit" for step in self.snapshot.steps
        ):
            outcome = "unknown"
        if business_status == "disabled" and any(
            step.stage == "memory.command" for step in self.snapshot.steps
        ):
            outcome = "warning"
        video = metadata.get("video")
        if isinstance(video, dict):
            if video.get("status") in {"SUBMISSION_UNKNOWN", "UNKNOWN"}:
                outcome = "unknown"
            elif video.get("status") in {"FAILED", "CANCELED"}:
                outcome = "failed"
        for step in self.snapshot.steps:
            if step.status == "running":
                step.status = outcome
                step.duration_ms = int((monotonic() - self.started[step.step_id]) * 1000)
        self.snapshot.status = outcome
        self.snapshot.text = convert_message_content_to_string(response.content)
        self.snapshot.video = metadata.get("video")
        image = metadata.get("image")
        if metadata.get("image_status") and isinstance(image, dict):
            self.snapshot.image = ExecutionImage.model_validate(image)
        image_results = metadata.get("image_results")
        if metadata.get("image_status") and isinstance(image_results, dict):
            self.snapshot.image_results = ExecutionImageResults.model_validate(image_results)
        if response.id:
            self.snapshot.message_id = response.id
        else:
            response.id = self.snapshot.message_id
        await self.publish()
        metadata["execution"] = self.snapshot.model_dump(mode="json")

    async def abort(self, cancelled: bool) -> None:
        self.snapshot.status = "cancelled" if cancelled else "failed"
        for step in self.snapshot.steps:
            if step.status == "running":
                step.status = (
                    "unknown"
                    if step.stage
                    in {
                        "email.submit",
                        "video.submit",
                        "image.submit",
                        "memory.command",
                        "memory.write",
                    }
                    else self.snapshot.status
                )
                step.duration_ms = int((monotonic() - self.started[step.step_id]) * 1000)
        await asyncio.shield(self.publish())


async def progress(
    stage: str, label: str, status: ExecutionStatus = "running", detail: str | None = None
) -> None:
    trace = _current.get()
    if trace is not None:
        await trace.step(stage, label, status, detail)


def record_video_result(value: dict[str, object]) -> None:
    trace = _current.get()
    if trace is None:
        return
    trace.snapshot.video = value
    status: ExecutionStatus = "succeeded"
    if value.get("status") in {"SUBMISSION_UNKNOWN", "UNKNOWN"}:
        status = "unknown"
    elif value.get("status") in {"FAILED", "CANCELED"}:
        status = "failed"
    for step in trace.snapshot.steps:
        if step.stage == "video.submit" and step.status == "running":
            step.status = status
            step.duration_ms = int((monotonic() - trace.started[step.step_id]) * 1000)
