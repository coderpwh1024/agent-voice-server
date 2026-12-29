"""Exercise both production memory factories against a real PostgreSQL database."""

from uuid import uuid4

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.postgres import AsyncPostgresStore

from app.core.database import get_postgres_connection_string
from app.core.persistence import initialize_database, initialize_store


@pytest.mark.docker
@pytest.mark.asyncio
async def test_both_memories_survive_reconnecting():
    """A new thread reads user memory after all original pools have been closed."""
    user_id = f"memory-smoke-{uuid4()}"
    first_thread = f"{user_id}-first"
    second_thread = f"{user_id}-second"

    async def remember(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
        namespace = (config["configurable"]["user_id"],)
        saved = await store.aget(namespace, "preference")
        if saved is None:
            value = {"drink": state["messages"][-1].content}
            await store.aput(namespace, "preference", value)
        else:
            value = saved.value
        return {"messages": [AIMessage(content=value["drink"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("remember", remember)
    builder.add_edge(START, "remember")
    builder.add_edge("remember", END)
    config = RunnableConfig(configurable={"thread_id": first_thread, "user_id": user_id})

    try:
        async with initialize_database() as saver, initialize_store() as store:
            assert isinstance(saver, AsyncPostgresSaver)
            assert isinstance(store, AsyncPostgresStore)
            graph = builder.compile(checkpointer=saver, store=store)
            await graph.ainvoke({"messages": [HumanMessage(content="tea")]}, config)

        # Direct SQL proves that both kinds of memory reached the same PG database.
        async with await psycopg.AsyncConnection.connect(get_postgres_connection_string()) as conn:
            cursor = await conn.execute(
                "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (first_thread,)
            )
            row = await cursor.fetchone()
            assert row is not None and row[0] > 0
            cursor = await conn.execute(
                "SELECT value FROM store WHERE prefix = %s AND key = %s",
                (user_id, "preference"),
            )
            assert await cursor.fetchone() == ({"drink": "tea"},)

        async with initialize_database() as saver, initialize_store() as store:
            graph = builder.compile(checkpointer=saver, store=store)
            state = await graph.aget_state(config)
            assert [message.content for message in state.values["messages"]] == ["tea", "tea"]
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="What do I drink?")]},
                RunnableConfig(configurable={"thread_id": second_thread, "user_id": user_id}),
            )
            assert result["messages"][-1].content == "tea"
    finally:
        async with initialize_database() as saver, initialize_store() as store:
            await saver.adelete_thread(first_thread)
            await saver.adelete_thread(second_thread)
            await store.adelete((user_id,), "preference")


@pytest.mark.docker
@pytest.mark.asyncio
async def test_pending_reflection_survives_pool_restart(monkeypatch):
    """A live owner is left alone. After restart, its completed graph run is recovered once."""
    from unittest.mock import AsyncMock

    from langgraph.func import entrypoint

    from app.core import settings
    from app.core.agent_ids import MAIN_AGENT_ID
    from app.repositories.reflection import reflection_owner
    from app.schemas.layered_memory import ReflectionRunResult
    from app.services.memory.reflection import (
        MemoryReflectionService,
        get_reflection_service,
        reflection_lifespan,
    )

    monkeypatch.setattr(settings, "LAYERED_MEMORY_ENABLED", True)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_VECTOR_ENABLED", False)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_ENABLED", True)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 300)
    reflect = AsyncMock(return_value=ReflectionRunResult(status="completed"))
    monkeypatch.setattr(MemoryReflectionService, "reflect_now", reflect)
    user_id, thread_id, run_id = (str(uuid4()) for _ in range(3))
    config = RunnableConfig(
        configurable={"thread_id": thread_id, "user_id": user_id},
        metadata={"agent_id": MAIN_AGENT_ID, "execution_run_id": run_id},
    )
    async with initialize_database() as saver, initialize_store() as store:
        async with reflection_lifespan(store=store, saver=saver, agent_id=MAIN_AGENT_ID):
            service = get_reflection_service()
            assert service is not None and service.pending is not None
            pending = service.pending

            @entrypoint(checkpointer=saver)
            async def conversation(text: str):
                messages = [HumanMessage(content=text), AIMessage(content="ok")]
                assert service.schedule(
                    user_id=user_id,
                    thread_id=thread_id,
                    messages=messages,
                    store=store,
                    run_id=run_id,
                )
                return entrypoint.final(value="ok", save={"messages": messages})

            await conversation.ainvoke("synthetic checkpoint", config)
            async with reflection_owner(get_postgres_connection_string(), uuid4().hex) as claim:
                async with claim(pending.owner) as acquired:
                    assert not acquired
        [marker] = await store.asearch(pending.namespace)
        assert marker.value == {"user_id": user_id, "thread_id": thread_id, "run_id": run_id}
        reflect.assert_not_awaited()

    async with initialize_database() as saver, initialize_store() as store:
        try:
            for _ in range(2):
                async with reflection_lifespan(store=store, saver=saver, agent_id=MAIN_AGENT_ID):
                    service = get_reflection_service()
                    assert service is not None
                    for task in list(service._running):
                        await task
            reflect.assert_awaited_once()
            assert reflect.await_args.kwargs["messages"][0].content == "synthetic checkpoint"
            assert await store.asearch(pending.namespace) == []
        finally:
            await saver.adelete_thread(thread_id)
            await store.adelete(pending.namespace, marker.key)
