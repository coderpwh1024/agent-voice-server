import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage
from pydantic_core import ValidationError

from app.repositories.voice import VoiceRepository
from app.schemas import UserInput
from app.schemas.voice import AudioSegment, VoiceTurn
from app.services.agent_runner import (
    create_ai_message as _create_ai_message,
)
from app.services.agent_runner import (
    delivery_context,
    reset_delivery_context_cache,
)
from app.services.chat import build_run_input


@pytest.mark.parametrize(
    "parts, expected",
    [
        # 1) Basic content + tool_calls
        (
            {"content": "Hello", "tool_calls": []},
            {"content": "Hello", "tool_calls": []},
        ),
        # 2) Unknown keys are ignored
        (
            {"content": "Test", "foobar": 123, "tool_calls": []},
            {"content": "Test", "tool_calls": []},
        ),
        # 3) Extra valid AIMessage params (id, type) pass through
        (
            {
                "content": "Hey",
                "id": "abc-123",
                "type": "ai",
                "tool_calls": [],
            },
            {"content": "Hey", "id": "abc-123", "type": "ai", "tool_calls": []},
        ),
    ],
)
def test_create_ai_message_filters_and_passes_through(parts, expected):
    """
    _create_ai_message should:
      - Drop unknown keys ("foobar")
      - Preserve keys that match AIMessage signature
      - Use the final value for duplicate keys in the parts dict
    """
    msg: AIMessage = _create_ai_message(parts)
    for key, val in expected.items():
        assert getattr(msg, key) == val


def test_create_ai_message_missing_required_content_raises():
    """
    AIMessage requires 'content'; if missing, _create_ai_message should
    raise a pydantic ValidationError from the constructor.

    LANGCHAIN V1 MIGRATION NOTE:
    - Previously raised TypeError for missing required arguments
    - In langchain v1 with Pydantic v2, validation errors are now pydantic_core.ValidationError
    - This is more explicit about what failed (validation) vs generic TypeError
    """
    with pytest.raises(ValidationError):
        _create_ai_message({"tool_calls": []})


def test_create_ai_message_empty_dict_raises():
    """
    Completely empty parts should also fail to construct an AIMessage,
    raising a pydantic ValidationError.

    LANGCHAIN V1 MIGRATION NOTE:
    - Exception type changed from TypeError to pydantic_core.ValidationError
    - Reflects the shift to Pydantic v2 for model validation in langchain_core
    """
    with pytest.raises(ValidationError):
        _create_ai_message({})


@pytest.mark.asyncio
async def test_delivery_context_skips_checkpoint_read_without_interrupted_turns():
    repo = Mock(turns=AsyncMock(return_value=[]))
    checkpointer = Mock(aget_tuple=AsyncMock())
    agent = SimpleNamespace(checkpointer=checkpointer)

    notes = await delivery_context(repo, agent, "thread-clean")

    assert notes == []
    repo.turns.assert_awaited_once_with("thread-clean")
    checkpointer.aget_tuple.assert_not_awaited()


@pytest.mark.asyncio
async def test_delivery_context_reads_checkpoint_only_when_interrupted_turns_exist():
    turn = VoiceTurn(
        session_id="00000000-0000-0000-0000-000000000001",
        thread_id="thread-interrupted",
        input_id="in-1",
        input_text="你好",
        interrupted=True,
        execution_status="cancelled",
        segments=[
            AudioSegment(index=1, text="前半句", samples=100, played_samples=100, complete=True)
        ],
    )
    repo = Mock(turns=AsyncMock(return_value=[turn]))
    checkpointer = Mock(aget_tuple=AsyncMock(return_value=None))
    agent = SimpleNamespace(checkpointer=checkpointer)

    notes = await delivery_context(repo, agent, "thread-interrupted")

    checkpointer.aget_tuple.assert_awaited_once()
    assert len(notes) == 2
    assert "前半句" in notes[1].content


@pytest.mark.asyncio
async def test_build_run_input_skips_aget_state_when_auto_resume_false_and_logs_metrics(caplog):
    repo = Mock(turns=AsyncMock(return_value=[]), register_run=AsyncMock())
    agent = Mock(aget_state=AsyncMock(), checkpointer=Mock(aget_tuple=AsyncMock()))
    caplog.set_level(logging.INFO, logger="app.services.chat")

    kwargs, run_id = await build_run_input(
        UserInput(message="绝密文本内容", thread_id="t-1", user_id="u-1"),
        agent,
        "voice-chat",
        repo,
        auto_resume=False,
        authenticated_user_id="u-1",
    )

    assert run_id
    assert kwargs["input"]["messages"][-1].content == "绝密文本内容"
    agent.aget_state.assert_not_awaited()
    agent.checkpointer.aget_tuple.assert_not_awaited()
    repo.register_run.assert_awaited_once()
    assert "Run input prepared" in caplog.text
    assert "绝密文本内容" not in caplog.text


@pytest.mark.asyncio
async def test_voice_repository_guard_uses_lock_pool_and_closes_conn_on_failed_unlock():
    repo = VoiceRepository("postgresql://postgres:postgres@127.0.0.1:5432/agent_service")
    executed: list[str] = []

    class FakeConn:
        def __init__(self, unlock_ok: bool) -> None:
            self.unlock_ok = unlock_ok
            self.closed = False

        async def execute(self, sql: str, params=None):
            executed.append(sql)
            if "pg_try_advisory_lock" in sql:
                return SimpleNamespace(fetchone=AsyncMock(return_value={"acquired": True}))
            return SimpleNamespace(fetchone=AsyncMock(return_value={"unlocked": self.unlock_ok}))

        async def close(self) -> None:
            self.closed = True

    good_conn = FakeConn(unlock_ok=True)
    bad_conn = FakeConn(unlock_ok=False)
    conns = iter([good_conn, bad_conn])

    @asynccontextmanager
    async def fake_connection():
        yield next(conns)

    repo.lock_pool = Mock(connection=fake_connection)  # type: ignore[assignment]

    async with repo.guard("thread:ok"):
        pass
    assert good_conn.closed is False

    async with repo.guard("thread:bad"):
        pass
    assert bad_conn.closed is True
    assert any("pg_try_advisory_lock" in sql for sql in executed)
    assert any("pg_advisory_unlock" in sql for sql in executed)


@pytest.mark.asyncio
async def test_delivery_context_caches_confirmed_interrupted_turns_and_retries_uncommitted():
    from langchain_core.messages import HumanMessage

    reset_delivery_context_cache()
    try:
        old_turn = VoiceTurn(
            session_id="00000000-0000-0000-0000-000000000001",
            thread_id="thread-cached",
            input_id="in-old",
            input_text="旧问题",
            interrupted=True,
            execution_status="cancelled",
            segments=[
                AudioSegment(index=1, text="旧回答", samples=100, played_samples=100, complete=True)
            ],
        )
        new_turn = VoiceTurn(
            session_id="00000000-0000-0000-0000-000000000001",
            thread_id="thread-cached",
            input_id="in-new",
            input_text="新问题",
            interrupted=True,
            execution_status="cancelled",
            segments=[],
        )
        checkpoint_messages = [
            HumanMessage(content="旧问题", id=f"voice-input-{old_turn.turn_id}"),
            AIMessage(content="旧记录", id=f"voice-delivery-{old_turn.response_id}"),
        ]
        checkpoint = SimpleNamespace(
            checkpoint={"channel_values": {"__previous__": {"messages": checkpoint_messages}}}
        )
        checkpointer = Mock(aget_tuple=AsyncMock(return_value=checkpoint))
        agent = SimpleNamespace(checkpointer=checkpointer)
        repo = Mock(turns=AsyncMock(return_value=[old_turn]))

        # First call verifies checkpoint and caches confirmed IDs.
        assert await delivery_context(repo, agent, "thread-cached") == []
        assert checkpointer.aget_tuple.await_count == 1

        # Second call skips checkpoint read completely because old_turn is already confirmed synced.
        assert await delivery_context(repo, agent, "thread-cached") == []
        assert checkpointer.aget_tuple.await_count == 1

        # When a new interrupted turn appears (not yet in checkpoint), checkpoint is read and NOT cached yet.
        repo.turns.return_value = [old_turn, new_turn]
        notes = await delivery_context(repo, agent, "thread-cached")
        assert len(notes) == 2
        assert checkpointer.aget_tuple.await_count == 2

        # If the previous turn crashed before checkpoint commit, next call still retries injection.
        retry_notes = await delivery_context(repo, agent, "thread-cached")
        assert len(retry_notes) == 2
        assert checkpointer.aget_tuple.await_count == 3
    finally:
        reset_delivery_context_cache()
