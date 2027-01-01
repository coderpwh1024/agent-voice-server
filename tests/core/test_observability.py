import asyncio
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from app.core import observability


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_langfuse_uses_one_configured_project(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(observability.settings, "LANGFUSE_TRACING", enabled)
    monkeypatch.setattr(observability.settings, "LANGFUSE_HOST", "http://127.0.0.1:3000/")
    monkeypatch.setattr(observability.settings, "LANGFUSE_PUBLIC_KEY", SecretStr("example-public"))
    monkeypatch.setattr(observability.settings, "LANGFUSE_SECRET_KEY", SecretStr("example-secret"))
    client = Mock()
    client.auth_check.return_value = True
    callback = Mock()
    initialize_client = Mock(return_value=client)
    get_client = Mock(return_value=client)
    create_callback = Mock(return_value=callback)
    monkeypatch.setattr(observability, "Langfuse", initialize_client)
    monkeypatch.setattr(observability, "get_client", get_client)
    monkeypatch.setattr(observability, "CallbackHandler", create_callback)

    async with observability.langfuse_lifespan():
        assert observability.langfuse_callbacks() == ([callback] if enabled else [])
        assert await observability.langfuse_connected() is enabled

    if enabled:
        initialize_client.assert_called_once_with(
            public_key="example-public",
            secret_key="example-secret",
            base_url="http://127.0.0.1:3000/",
            mask=observability.mask_trace_data,
            mask_otel_spans=observability.mask_exported_spans,
        )
        create_callback.assert_called_once_with(public_key="example-public")
        get_client.assert_called_once_with(public_key="example-public")
        client.flush.assert_called_once_with()
    else:
        initialize_client.assert_not_called()
        create_callback.assert_not_called()
        get_client.assert_not_called()


def test_langfuse_trace_metadata_includes_v4_keys_and_compact_prompt_lineage(monkeypatch) -> None:
    monkeypatch.setattr(observability.settings, "CHAT_PROMPT_LABEL", "staging")
    monkeypatch.setattr(
        observability.settings,
        "_chat_prompt_versions",
        {"chat_system": "1.2.0", "memory_status_template": "1.0.0"},
    )
    monkeypatch.setattr(observability.settings, "LANGFUSE_PROMPT_METADATA_ENABLED", True)

    metadata = observability.langfuse_trace_metadata(
        user_id="user-1",
        session_id="thread-9",
        agent_id="voice-chat",
        channel="voice",
        trace_name="voice.voice-chat",
        extra={"execution_run_id": "run-123"},
    )

    assert metadata["user_id"] == "user-1"
    assert metadata["agent_id"] == "voice-chat"
    assert metadata["execution_run_id"] == "run-123"
    assert metadata["langfuse_user_id"] == "user-1"
    assert metadata["langfuse_session_id"] == "thread-9"
    assert metadata["langfuse_trace_name"] == "voice.voice-chat"
    assert metadata["langfuse_tags"] == ["channel:voice", "agent:voice-chat"]
    assert metadata["prompt_label"] == "staging"
    assert "chat_system=1.2.0" in metadata["prompt_versions"]
    assert len(metadata["prompt_versions"]) <= 200


@pytest.mark.asyncio
async def test_langfuse_observation_is_fail_open_and_preserves_business_logic(monkeypatch) -> None:
    monkeypatch.setattr(observability.settings, "LANGFUSE_TRACING", True)
    monkeypatch.setattr(observability.settings, "LANGFUSE_PUBLIC_KEY", SecretStr("pk"))
    monkeypatch.setattr(observability.settings, "LANGFUSE_SECRET_KEY", SecretStr("sk"))
    broken_client = Mock()
    broken_client.start_as_current_observation.side_effect = RuntimeError("langfuse offline")
    monkeypatch.setattr(observability, "get_client", Mock(return_value=broken_client))

    with observability.langfuse_observation("voice.turn", user_id="u1", session_id="t1") as obs:
        assert obs.active is False
        obs.update(output={"ok": True})
        obs.score("quality", 1.0)
        result = "business-ok"
    assert result == "business-ok"

    with pytest.raises(asyncio.CancelledError):
        with observability.langfuse_observation("voice.tts"):
            raise asyncio.CancelledError()


@pytest.mark.asyncio
async def test_langfuse_lifespan_tolerates_init_and_flush_errors(monkeypatch) -> None:
    monkeypatch.setattr(observability.settings, "LANGFUSE_TRACING", True)
    monkeypatch.setattr(observability.settings, "LANGFUSE_PUBLIC_KEY", SecretStr("pk"))
    monkeypatch.setattr(observability.settings, "LANGFUSE_SECRET_KEY", SecretStr("sk"))
    monkeypatch.setattr(observability, "Langfuse", Mock(side_effect=RuntimeError("boom")))

    entered = False
    async with observability.langfuse_lifespan():
        entered = True
    assert entered is True


def test_online_scoring_respects_toggle_and_feedback_bridge(monkeypatch) -> None:
    monkeypatch.setattr(observability.settings, "LANGFUSE_TRACING", True)
    monkeypatch.setattr(observability.settings, "LANGFUSE_PUBLIC_KEY", SecretStr("pk"))
    monkeypatch.setattr(observability.settings, "LANGFUSE_SECRET_KEY", SecretStr("sk"))
    client = Mock()
    client.get_current_trace_id.return_value = "a" * 32
    monkeypatch.setattr(observability, "get_client", Mock(return_value=client))

    monkeypatch.setattr(observability.settings, "LANGFUSE_ONLINE_SCORING", False)
    assert observability.record_online_score("voice_ux", 0.9) is False
    client.create_score.assert_not_called()

    monkeypatch.setattr(observability.settings, "LANGFUSE_ONLINE_SCORING", True)
    assert observability.record_online_score("voice_ux", 0.95) is True
    assert observability.record_online_score("turn_succeeded", True) is True
    assert client.create_score.call_count == 2

    assert (
        observability.record_langfuse_feedback(
            run_id="run-xyz-1", trace_id="b" * 32, key="thumbs", score=1.0, comment="great"
        )
        is True
    )
    last_call = client.create_score.call_args.kwargs
    assert last_call["trace_id"] == "b" * 32
    assert last_call["name"] == "thumbs"
    assert last_call["value"] == 1.0
    assert last_call["comment"] == "great"
    assert observability.score_voice_friendliness("简明清晰的语音回复。") == 1.0
    assert observability.score_voice_friendliness("**粗体** https://example.com") < 0.5


def test_feedback_never_guesses_trace_and_retries_use_the_same_score_id(monkeypatch) -> None:
    client = Mock()
    monkeypatch.setattr(observability, "langfuse_client", lambda: client)
    run_id = "847c6285-8fc9-4560-a83f-4e6285809254"
    for missing in (None, "", "0" * 32, "not-a-trace"):
        assert not observability.record_langfuse_feedback(
            run_id=run_id, trace_id=missing, key="human-feedback-stars", score=0.2
        )
    client.create_score.assert_not_called()
    for run, key, score in (
        (run_id, "human-feedback-stars", 0.2),
        (run_id, "human-feedback-stars", 0.2),
        (run_id, "human-feedback-stars", 0.8),
        (run_id, "rating", 0.2),
        ("other-run", "human-feedback-stars", 0.2),
    ):
        assert observability.record_langfuse_feedback(
            run_id=run, trace_id="a" * 32, key=key, score=score
        )
    first, repeated, edited, other_key, other_run = [
        call.kwargs["score_id"] for call in client.create_score.call_args_list
    ]
    assert first and first == repeated == edited
    assert len({first, other_key, other_run}) == 3


def test_run_callbacks_preserve_parent_and_skip_missing_instrumentation(monkeypatch) -> None:
    monkeypatch.setattr(observability, "_langfuse_project_key", lambda: "pk-test")
    monkeypatch.setattr(observability, "current_langfuse_trace_id", lambda: "b" * 32)
    create = Mock()
    monkeypatch.setattr(observability, "CallbackHandler", create)
    assert observability.langfuse_run_callbacks() == ("b" * 32, [create.return_value])
    create.assert_called_once_with(public_key="pk-test")
    assert observability.langfuse_run_callbacks(enabled=False) == (None, [])
    create.side_effect = RuntimeError("callback unavailable")
    assert observability.langfuse_run_callbacks() == (None, [])


def test_langfuse_callbacks_binds_shared_trace_id_when_provided(monkeypatch) -> None:
    monkeypatch.setattr(observability.settings, "LANGFUSE_TRACING", True)
    monkeypatch.setattr(observability.settings, "LANGFUSE_PUBLIC_KEY", SecretStr("pk-shared"))
    monkeypatch.setattr(observability.settings, "LANGFUSE_SECRET_KEY", SecretStr("sk-shared"))
    created = Mock()
    monkeypatch.setattr(observability, "CallbackHandler", created)
    monkeypatch.setattr(observability, "current_langfuse_trace_id", lambda: None)

    tid = observability.new_langfuse_trace_id()
    assert len(tid) == 32
    observability.langfuse_callbacks(trace_id=tid)

    created.assert_called_once()
    kwargs = created.call_args.kwargs
    assert kwargs["public_key"] == "pk-shared"
    assert kwargs["trace_context"]["trace_id"] == tid
    monkeypatch.setattr(observability, "current_langfuse_trace_id", lambda: tid)
    for trace_id in (tid, "0" * 32):
        created.reset_mock()
        observability.langfuse_callbacks(trace_id=trace_id)
        created.assert_called_once_with(public_key="pk-shared")


def test_langfuse_callback_handler_downgrades_cancellation_to_warning() -> None:
    handler = observability.CallbackHandler.__new__(observability.CallbackHandler)

    assert handler._get_error_level_and_status_message(asyncio.CancelledError()) == (
        "WARNING",
        "cancelled",
    )
    assert handler._get_error_level_and_status_message(asyncio.CancelledError(object())) == (
        "WARNING",
        "cancelled",
    )
    level, message = handler._get_error_level_and_status_message(RuntimeError("private input"))
    assert level == "ERROR"
    assert message == "RuntimeError"


def test_feedback_blocks_reserved_keys_and_forwards_timestamp_and_score_id(monkeypatch) -> None:
    from datetime import UTC, datetime

    client = Mock()
    monkeypatch.setattr(observability, "langfuse_client", lambda: client)
    for reserved in ("first_playback_ack_ms", "card_gate", "v0123456789_intent_main"):
        assert not observability.record_langfuse_feedback(
            run_id="run-1", trace_id="a" * 32, key=reserved, score=1.0
        )
    client.create_score.assert_not_called()

    created = datetime(2026, 12, 26, 23, 59, tzinfo=UTC)
    assert observability.record_langfuse_feedback(
        run_id="run-1",
        trace_id="a" * 32,
        key="human-feedback-stars",
        score=0.8,
        timestamp=created,
    )
    assert client.create_score.call_args.kwargs["timestamp"] == created

    assert observability._write_score_safe(
        client, trace_id="a" * 32, name="state", value="ok", score_id="sid-str", timestamp=created
    )
    assert client.create_score.call_args.kwargs["score_id"] == "sid-str"
    assert client.create_score.call_args.kwargs["timestamp"] == created
    assert observability._write_score_safe(
        client, trace_id="a" * 32, name="flag", value=True, score_id="sid-bool", timestamp=created
    )
    assert client.create_score.call_args.kwargs["score_id"] == "sid-bool"
    assert client.create_score.call_args.kwargs["timestamp"] == created


def test_user_interrupted_upserts_with_same_deterministic_score_id(monkeypatch) -> None:
    client = Mock()
    span = Mock(id="obs-1", trace_id="b" * 32)
    monkeypatch.setattr(observability.settings, "LANGFUSE_ONLINE_SCORING", True)
    monkeypatch.setattr(observability, "langfuse_client", lambda: client)

    handle = observability.ObservationHandle(span, client)
    handle.online_score("user_interrupted", False, trace_level=True)
    first_call = client.create_score.call_args.kwargs

    observability.record_online_score("user_interrupted", True, trace_id="b" * 32)
    second_call = client.create_score.call_args.kwargs

    assert first_call["score_id"] is not None
    assert first_call["score_id"] == second_call["score_id"]
    assert first_call["value"] == 0.0 and second_call["value"] == 1.0
