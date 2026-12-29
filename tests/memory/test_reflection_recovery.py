"""Restart safety for debounced reflection, independent of the model provider."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.func import entrypoint
from langgraph.store.memory import InMemoryStore

from app.core import settings
from app.core.agent_ids import MAIN_AGENT_ID
from app.schemas.layered_memory import ReflectionRunResult
from app.services.memory.pending_reflections import PendingReflections
from app.services.memory.reflection import MemoryReflectionService


async def _checkpoint(
    saver: MemorySaver, run: str, *, user: str = "alice", agent: str = MAIN_AGENT_ID
) -> None:
    @entrypoint(checkpointer=saver)
    async def conversation(text: str):
        state = {"messages": [HumanMessage(content=text), AIMessage(content="ok")]}
        return entrypoint.final(value="ok", save=state)

    await conversation.ainvoke(
        f"synthetic dialogue {run}",
        RunnableConfig(
            configurable={"thread_id": "t", "user_id": user},
            metadata={"agent_id": agent, "execution_run_id": run},
        ),
    )


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(settings, "LAYERED_MEMORY_ENABLED", True)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_ENABLED", True)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 30)


@pytest.mark.asyncio
async def test_debounce_flushes_latest_cursor_and_replays_only_its_checkpoint(monkeypatch):
    store = InMemoryStore()
    saver = MemorySaver()
    pending = PendingReflections(store)
    service = MemoryReflectionService(pending=pending)
    for run in ("first", "second"):
        await _checkpoint(saver, run, agent="chatbot")
        assert service.schedule(
            user_id="alice",
            thread_id="t",
            messages=[HumanMessage(content="unpersisted")],
            store=store,
            run_id=run,
        )
    await service.shutdown()
    [cursor] = await store.asearch(pending.namespace)
    assert cursor.value == {"user_id": "alice", "thread_id": "t", "run_id": "second"}
    await _checkpoint(saver, "unrelated")
    restarted = PendingReflections(store)
    service = MemoryReflectionService(pending=restarted)
    reflect = AsyncMock(return_value=ReflectionRunResult(status="completed"))
    monkeypatch.setattr(service, "reflect_now", reflect)
    for _ in range(2):
        await restarted.recover(service, saver, MAIN_AGENT_ID, lambda _: nullcontext(True))
    reflect.assert_awaited_once()
    assert reflect.await_args.kwargs["messages"][0].content == "synthetic dialogue second"
    assert await store.asearch(pending.namespace) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user", "agent", "run"),
    [
        ("wrong", MAIN_AGENT_ID, "target"),
        ("alice", "other-agent", "target"),
        ("alice", MAIN_AGENT_ID, "missing"),
    ],
)
async def test_unverifiable_cursor_never_uses_other_dialogue(monkeypatch, user, agent, run):
    store = InMemoryStore()
    saver = MemorySaver()
    await _checkpoint(saver, run, user=user, agent=agent)
    pending = PendingReflections(store)
    await pending.record("alice", "t", "target")
    service = MemoryReflectionService()
    reflect = AsyncMock()
    monkeypatch.setattr(service, "reflect_now", reflect)
    await PendingReflections(store).recover(
        service, saver, MAIN_AGENT_ID, lambda _: nullcontext(True)
    )
    reflect.assert_not_awaited()
    assert await store.asearch(pending.namespace) == []


@pytest.mark.asyncio
async def test_running_reflection_cannot_acknowledge_newer_cursor(monkeypatch):
    store = InMemoryStore()
    pending = PendingReflections(store)
    service = MemoryReflectionService(pending=pending)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def reflect(**kwargs):
        started.set()
        await finish.wait()
        return ReflectionRunResult(status="completed")

    monkeypatch.setattr(service, "reflect_now", reflect)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 0)
    try:
        service.schedule(user_id="a", thread_id="t", run_id="first", messages=[], store=store)
        async with asyncio.timeout(1):
            await started.wait()
        monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 30)
        service.schedule(user_id="a", thread_id="t", run_id="second", messages=[], store=store)
        await pending.flush()
        finish.set()
        await asyncio.gather(*service._running)
        [cursor] = await store.asearch(pending.namespace)
        assert cursor.value["run_id"] == "second"
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_active_replica_and_transient_model_failure_keep_cursor(monkeypatch):
    store = InMemoryStore()
    saver = MemorySaver()
    await _checkpoint(saver, "run")
    active = PendingReflections(store)
    await active.record("alice", "t", "run")
    restarted = PendingReflections(store)
    service = MemoryReflectionService()
    reflect = AsyncMock(
        side_effect=[ReflectionRunResult(status="failed"), ReflectionRunResult(status="skipped")]
    )
    monkeypatch.setattr(service, "reflect_now", reflect)
    await restarted.recover(service, saver, MAIN_AGENT_ID, lambda _: nullcontext(False))
    reflect.assert_not_awaited()
    await restarted.recover(service, saver, MAIN_AGENT_ID, lambda _: nullcontext(True))
    assert len(await store.asearch(active.namespace)) == 1
    await restarted.recover(service, saver, MAIN_AGENT_ID, lambda _: nullcontext(True))
    assert await store.asearch(active.namespace) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("storage_down", [False, True])
async def test_live_completion_and_write_failure_never_block_the_turn(monkeypatch, storage_down):
    store = InMemoryStore()
    pending = PendingReflections(store)
    service = MemoryReflectionService(pending=pending)
    reflect = AsyncMock(return_value=ReflectionRunResult(status="completed"))
    monkeypatch.setattr(service, "reflect_now", reflect)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 0)
    if storage_down:
        monkeypatch.setattr(InMemoryStore, "aput", AsyncMock(side_effect=OSError("unavailable")))
    try:
        assert service.schedule(
            user_id="alice", thread_id="t", run_id="run", messages=[], store=store
        )
        await service._timers["alice", "t"]
        reflect.assert_awaited_once()
        assert not await store.asearch(pending.namespace)
    finally:
        await service.shutdown()
