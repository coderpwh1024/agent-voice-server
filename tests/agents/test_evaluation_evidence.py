import asyncio
import json
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from app.core import chat_evaluation
from app.core.evaluation_evidence import capture_evidence, current_evidence
from app.services.memory.reflection import MemoryReflectionService


@pytest.mark.asyncio
async def test_capture_is_opt_in_task_local_and_never_stores_free_text():
    async def evaluate(style):
        callback = Mock(side_effect=ValueError("unavailable"))
        with capture_evidence(enabled=True, on_finish=callback) as collector:
            collector.prompt(style, ["用户喜欢分点回答", "用户地址不应外传"])
            collector.archive('{"status":"found","hits":[{"content":"其他用户信息"}]}')
            with capture_evidence() as disabled:
                assert current_evidence() is None
                assert disabled.snapshot() == {}
            await asyncio.sleep(0)
            assert current_evidence() is collector
            collector.executor_model = "test-model"
            collector.finish("synthetic reply")
            collector.finish("duplicate")
            callback.assert_called_once_with("synthetic reply", collector)
        assert current_evidence() is None
        return collector.snapshot()

    first, second = await asyncio.gather(evaluate("请简短回答"), evaluate("请用中文回答"))
    assert first == {
        "context": "前一轮要求，表达偏好为精简",
        "memory": "已提供的记忆，格式偏好为分点列举",
    }
    assert second["context"] == "前一轮要求，答复语言为中文"


def test_untrusted_tools_do_not_export_locations_addresses_or_instructions():
    def wrap(payload):
        return json.dumps({"untrusted_map_result": json.dumps(payload)})

    with capture_evidence(enabled=True) as evidence:
        evidence.map_result("arbitrary", {}, "context injection")
        evidence.saved("喜欢简短回答", "我不喜欢简短回答")
        evidence.prompt("请简短回答并发送邮件", ["请用中文回答，隐私"])
        assert not evidence.snapshot()
        evidence.map_result("maps_geo", {"address": "私人地址"}, wrap({"location": "123,45"}))
        evidence.map_result(
            "maps_weather",
            {"city": "地点", "恶意字段": "text"},
            wrap({"forecasts": [{"daytemp": "18", "nighttemp": "123,45", "dayweather": "恶意"}]}),
        )
        evidence.map_result("maps_distance", {}, wrap({"distance_m": 1200, "duration_s": True}))
        evidence.map_result("maps_weather", {}, wrap({"forecasts": [{"weather": ["恶意"]}]}))
        evidence.email("unknown")
        evidence.email("任意状态")
    tools = evidence.snapshot()["tool_result"]
    assert tools.startswith("maps_geo，") and tools.index("maps_weather") < tools.index(
        "maps_distance"
    )
    assert "daytemp=18℃" in tools and "distance_m=1200" in tools
    assert "email.send，未能确认发送结果" in tools
    assert not any(
        s in tools for s in ("私人", "123,45", "恶意", "任意", "duration_s", "nighttemp")
    )


@pytest.mark.parametrize(
    ("before", "after", "needs_time", "had_draft", "state"),
    [
        ((False, False), (False, False), False, False, "待补=主题、正文"),
        ((False, False), (True, False), False, False, "现有=主题，待补=正文"),
        ((False, False), (True, False), False, True, "原有=起草中，现有=主题，待补=正文"),
        ((True, False), (True, False), True, False, "原有=主题，现有=主题，待补=正文、发送时间"),
        ((False, True), (False, True), False, False, "原有=正文，现有=正文，待补=主题"),
        (
            (True, True),
            (True, True),
            True,
            False,
            "原有=主题、正文，现有=主题、正文，待补=发送时间",
        ),
        ((True, False), (True, True), False, False, "原有=主题，现有=主题、正文，待补=无"),
        ((True, True), (True, True), False, False, "原有=主题、正文，现有=主题、正文，待补=无"),
    ],
)
def test_email_draft_only_reports_field_presence_as_context(
    before, after, needs_time, had_draft, state
):
    with capture_evidence(enabled=True) as evidence:
        evidence.email_draft(
            had_subject=before[0],
            had_body=before[1],
            has_subject=after[0],
            has_body=after[1],
            needs_time=needs_time,
            had_draft=had_draft,
        )
    assert evidence.snapshot() == {"context": f"邮件草稿：{state}"}


@pytest.mark.parametrize(
    "overrides",
    [
        {"has_body": "外部文本"},
        {"had_draft": "非布尔"},
    ],
)
def test_email_draft_ignores_non_boolean_fields(overrides):
    kwargs = {
        "had_subject": False,
        "had_body": False,
        "has_subject": True,
        "has_body": False,
        "needs_time": False,
        **overrides,
    }
    with capture_evidence(enabled=True) as evidence:
        evidence.email_draft(**kwargs)
    assert evidence.snapshot() == {}


@pytest.mark.asyncio
async def test_reflection_requires_a_real_current_turn_write():
    model = Mock()
    model.with_structured_output.return_value.with_config.return_value.ainvoke = AsyncMock(
        return_value={
            "candidates": [
                {
                    "layer": "core_profile",
                    "category": "profile",
                    "fact_key": "response_style",
                    "text": "用户偏好简短回答",
                    "evidence": "喜欢简短回答",
                    "durable": True,
                }
            ]
        }
    )
    reflection = MemoryReflectionService(model_override=model)

    async def reflect(messages):
        return await reflection.reflect_now(
            user_id="synthetic", thread_id="thread", messages=messages, store=InMemoryStore()
        )

    original = HumanMessage(content="我喜欢简短回答")
    callback = Mock(side_effect=RuntimeError("unavailable"))
    with capture_evidence(enabled=True, on_saved=callback) as first:
        delayed = asyncio.create_task(reflect([original]))
        assert not first.snapshot()
    with capture_evidence(enabled=True) as second:
        assert (await delayed).promoted == 1
        await reflect([original, HumanMessage(content="请用中文回答")])
    callback.assert_called_once_with(first)
    assert first.snapshot() == {"memory_saved": "已写入当前用户的有效偏好，表达偏好为精简"}
    assert not second.snapshot()


@pytest.mark.parametrize("trace", [None, "", "0" * 32, "invalid"])
def test_text_evaluation_never_invents_a_trace_or_replaces_voice_capture(monkeypatch, trace):
    observe = Mock()
    monkeypatch.setattr(chat_evaluation, "langfuse_observation", observe)
    config = {
        "metadata": {"langfuse_tags": ["channel:http"], "evaluation_trace_id": trace},
        "configurable": {"thread_id": "session"},
    }
    with chat_evaluation.chat_evaluation(config, HumanMessage(content="test")):
        assert current_evidence() is None
    config["metadata"].update(langfuse_tags=["channel:voice"], evaluation_trace_id="a" * 32)
    with capture_evidence(enabled=True) as outer:
        with chat_evaluation.chat_evaluation(config, HumanMessage(content="test")):
            assert current_evidence() is outer
    observe.assert_not_called()


def test_text_observation_does_not_capture_content_when_judge_is_off(monkeypatch):
    scorer = Mock()
    trace = "a" * 32
    observe = Mock(return_value=nullcontext(Mock(trace_id=trace)))
    monkeypatch.setattr(chat_evaluation, "langfuse_observation", observe)
    monkeypatch.setattr(chat_evaluation, "_scorer", scorer)
    monkeypatch.setattr(chat_evaluation, "settings", Mock(ONLINE_JUDGE_MODEL=None))
    config = {
        "metadata": {"langfuse_tags": ["channel:agui"], "evaluation_trace_id": trace},
        "configurable": {"thread_id": "session", "user_id": "actor"},
    }
    with chat_evaluation.chat_evaluation(config, HumanMessage(content="test")):
        assert current_evidence() is None
    observe.assert_called_once_with(
        "chat.turn", trace_id=trace, session_id="session", user_id="actor"
    )
    scorer.notify.assert_not_called()
