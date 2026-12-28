import os
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.sql import SQL, Identifier

from app.core.database import get_postgres_connection_string
from app.core.exceptions import ServiceError
from app.repositories.runs import RunRepository
from app.repositories.voice import VoiceRepository
from client import AgentClient

# Shared with scripts/smoke_test.sh via the environment so the script can verify
# this exact thread's checkpoints landed in the intended backend. Falls back to a
# fixed id when the test is run on its own.
THREAD_ID = os.environ.get("SMOKE_THREAD_ID", "smoke-test-persistence-thread")


@pytest.mark.docker
def test_checkpointer_persists_history():
    """Confirm the configured checkpointer persists conversation state across turns.

    scripts/smoke_test.sh separately verifies the data landed in PostgreSQL;
    this API test alone cannot prove which backend was used.
    Requires a running service (USE_FAKE_MODEL=true) backed by a live database.

    Uses the default agent for both invoke and get_history. Since /history is
    agent-aware and AgentClient scopes it to the client's selected agent, the same
    graph that created the thread also reads it back — which is what makes the
    round-trip work now that each agent is a distinct graph with its own state.
    """
    client = AgentClient(os.environ.get("AGENT_URL", "http://localhost:8080"))

    client.invoke("Tell me a joke?", thread_id=THREAD_ID, model="fake")
    client.invoke("Tell me another?", thread_id=THREAD_ID, model="fake")

    history = client.get_history(thread_id=THREAD_ID)
    human_messages = [m for m in history.messages if m.type == "human"]
    assert len(human_messages) == 2
    assert human_messages[0].content == "Tell me a joke?"
    assert human_messages[1].content == "Tell me another?"


@pytest.mark.docker
def test_threads_lists_user_threads():
    """Confirm /threads enumerates threads through the configured checkpointer.

    The unit tests use a fake checkpointer and the SQLite integration tests only
    prove the SQLite driver, so this is the check that the metadata filter
    (including the step -1 head lookup) works with PostgreSQL.
    Requires a running service (USE_FAKE_MODEL=true) backed by a live database.
    """
    client = AgentClient(os.environ.get("AGENT_URL", "http://localhost:8080"))
    user_id = f"{THREAD_ID}-user"
    other_user_id = f"{THREAD_ID}-other"

    single_turn = f"{THREAD_ID}-single"
    multi_turn = f"{THREAD_ID}-multi"
    client.invoke("Only turn", thread_id=single_turn, user_id=user_id, model="fake")
    client.invoke("First turn", thread_id=multi_turn, user_id=user_id, model="fake")
    client.invoke("Second turn", thread_id=multi_turn, user_id=user_id, model="fake")
    client.invoke("Not mine", thread_id=f"{THREAD_ID}-other", user_id=other_user_id, model="fake")

    threads = client.get_user_threads(user_id=user_id).threads
    # Most recently updated first; the single-turn thread must be listed even though
    # it never advanced past its head checkpoint.
    assert [t.thread_id for t in threads] == [multi_turn, single_turn]
    assert [t.title for t in threads] == ["First turn", "Only turn"]
    assert all(t.updated_at for t in threads)

    other_threads = client.get_user_threads(user_id=other_user_id).threads
    assert [t.thread_id for t in other_threads] == [f"{THREAD_ID}-other"]


@pytest.mark.docker
@pytest.mark.asyncio
async def test_run_traces_survive_legacy_schema_upgrade_and_reconnect() -> None:
    schema = "runs_smoke_" + uuid4().hex
    conninfo = get_postgres_connection_string()
    scoped = make_conninfo(conninfo, options=f"-csearch_path={schema}")
    async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute(SQL("CREATE SCHEMA {}").format(Identifier(schema)))
    first = RunRepository(scoped)
    second = VoiceRepository(scoped)
    try:
        async with await psycopg.AsyncConnection.connect(scoped) as conn:
            await conn.execute("""
                CREATE TABLE app_runs (
                    run_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, thread_id TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """)
            await conn.execute("""
                INSERT INTO app_runs(run_id, user_id, thread_id) VALUES ('legacy', 'u1', 't')
            """)
        await first.open()
        assert await first.run_trace_id("legacy", "u1") is None
        await first.register_run("r1", "u1", "t", trace_id="a" * 32)
        await first.register_run("r2", "u1", "t", trace_id="b" * 32)
        await first.register_run("no-tracing", "u1", "t")
        await first.close()
        await second.open()
        assert await second.run_trace_id("r2", "u1") == "b" * 32
        assert await second.run_trace_id("r1", "u1") == "a" * 32
        trace_id, created_at = await second.run_trace("r1", "u1")
        assert trace_id == "a" * 32 and created_at is not None
        assert await second.run_user_id("r1", "t") == "u1"
        assert await second.run_user_id("r1", "wrong-thread") is None
        assert await second.run_trace_id("no-tracing", "u1") is None
        assert await second.register_run("r1", "u1", "t", trace_id="c" * 32) == "a" * 32
        for owner, thread in (("u2", "t"), ("u1", "other")):
            with pytest.raises(ServiceError) as exc:
                await second.register_run("r1", owner, thread, trace_id="d" * 32)
            assert exc.value.status_code == 403
        with pytest.raises(ServiceError) as exc:
            await second.run_trace_id("r1", "u2")
        assert exc.value.status_code == 403
        assert await second.run_trace_id("r1", None) == "a" * 32
        async with second.pool.connection() as conn:
            indexes = await conn.execute("""
                SELECT indexname FROM pg_indexes
                WHERE schemaname = current_schema() AND tablename = 'app_runs'
            """)
            assert {row["indexname"] for row in await indexes.fetchall()} >= {
                "app_runs_pkey",
                "app_runs_user_created",
            }
    finally:
        await first.close()
        await second.close()
        async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
            await conn.execute(SQL("DROP SCHEMA {} CASCADE").format(Identifier(schema)))
