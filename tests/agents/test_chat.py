import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.agents.chat import answer_chat
from app.core import settings
from app.schemas.location import DeviceLocation
from app.services.location import device_location_scope
from app.services.skills.video_chat import VideoSkillSession

CONFIG = {"configurable": {"user_id": "7", "thread_id": "chat", "model": "qwen3.8-max"}}


@pytest.mark.asyncio
async def test_current_device_location_reaches_map_prompt_for_one_turn(monkeypatch):
    monkeypatch.setattr(settings, "AMAP_MCP_ENABLED", True)
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    human = HumanMessage(content="我现在在哪？")
    model = chat_model(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "load_amap_maps",
                    "id": "locate",
                    "args": {"query": human.content, "use_device_location": True},
                }
            ],
        )
    )
    map_answer = AsyncMock(
        return_value=AIMessage(content="地图结果", response_metadata={"map_status": "succeeded"})
    )
    monkeypatch.setattr("app.agents.chat_reads.answer_amap", map_answer)
    location = DeviceLocation(
        latitude=39.9,
        longitude=116.4,
        accuracy_meters=20,
        captured_at=datetime.now(UTC),
    )
    with device_location_scope(location):
        await answer_chat(model, [AIMessage(content="previous private answer"), human], CONFIG)
    first_prompt = map_answer.await_args.args[1]
    assert first_prompt[-1].content == human.content
    assert "经度=116.406243,纬度=39.901404" in first_prompt[-2].content
    assert "previous private answer" not in str(first_prompt)
    assert human.content == "我现在在哪？"
    assert "116.406243" not in str(model.ainvoke.await_args_list)

    model.ainvoke.return_value = AIMessage(content="收到")
    await answer_chat(model, [HumanMessage(content="你好")], CONFIG)
    assert all(message.name != "device_location" for message in model.ainvoke.await_args.args[0])
    map_answer.assert_awaited_once()


def chat_model(response):
    model = Mock(ainvoke=AsyncMock(return_value=response))
    model.bind_tools.return_value = model
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("model_name", "enabled", "video_enabled", "expected_search"),
    [
        ("qwen3.8-flash", True, False, True),
        ("qwen3.8-flash", True, True, True),
        ("qwen3.8-flash", False, False, False),
        ("gpt-5-nano", True, False, False),
    ],
)
async def test_bailian_search_is_scoped_to_main_answer(
    monkeypatch, model_name, enabled, video_enabled, expected_search, streaming
):
    monkeypatch.setattr(settings, "DASHSCOPE_ENABLE_SEARCH", enabled)
    monkeypatch.setattr(settings, "DASHSCOPE_MODELS", ["qwen3.8-flash"])
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", video_enabled)
    requests = []

    async def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "回答"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model = ChatOpenAI(
        model=model_name,
        api_key="test-key",
        base_url="https://example.com/compatible-mode/v1",
        extra_body={"enable_thinking": False},
        http_async_client=client,
    )
    human = HumanMessage(content="查最新消息")
    video = VideoSkillSession(human, None, []) if video_enabled else None
    config = {"configurable": {"user_id": "7", "thread_id": "chat", "model": model_name}}
    if streaming:
        config["metadata"] = {"model_purpose": "ws_text"}
    async with client:
        reply = await answer_chat(model, [human], config, video=video)

    assert reply.content == "回答"
    assert len(requests) == 1
    request = requests[0]
    assert request["enable_thinking"] is False
    assert request.get("enable_search") is (True if expected_search else None)
    assert ("tools" in request) is video_enabled
    assert all(
        tool.get("function", {}).get("name") != "answer_directly"
        for tool in request.get("tools", [])
    )
    assert model.extra_body == {"enable_thinking": False}
    rules = "\n".join(
        message["content"] for message in request["messages"] if message["role"] == "system"
    )
    assert ("可以使用百炼内置联网搜索" in rules) is expected_search


@pytest.mark.asyncio
async def test_plain_chat_has_no_research_tools_and_uses_runtime_date(monkeypatch):
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    model = chat_model(AIMessage(content="暂时无法联网核实最新消息。"))
    prompt = [SystemMessage(content="角色规则"), HumanMessage(content="联网查最新消息")]
    reply = await answer_chat(model, prompt, CONFIG)
    assert reply.content == "暂时无法联网核实最新消息。"
    model.ainvoke.assert_awaited_once()
    model.bind_tools.assert_not_called()
    sent_prompt = model.ainvoke.await_args.args[0]
    runtime = next(message for message in sent_prompt if message.name == "runtime_context")
    assert (
        datetime.now(ZoneInfo(settings.EMAIL_SKILL_TIMEZONE)).date().isoformat() in runtime.content
    )
    assert sent_prompt[-1] == prompt[-1]
    assert "research_status" not in reply.response_metadata
    assert len(prompt) == 2


@pytest.mark.asyncio
async def test_only_video_skill_is_offered_when_enabled(monkeypatch):
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", True)
    human = HumanMessage(content="你好")
    video = VideoSkillSession(human, None, [])
    model = chat_model(AIMessage(content="你好。"))
    reply = await answer_chat(model, [human], CONFIG, video=video)
    assert reply.content == "你好。"
    assert [tool["name"] for tool in model.bind_tools.call_args.args[0]] == ["load_video_skill"]


@pytest.mark.asyncio
async def test_model_without_tool_support_keeps_chat_available(monkeypatch):
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", True)
    human = HumanMessage(content="你好")
    model = chat_model(AIMessage(content="你好。"))
    model.bind_tools.side_effect = NotImplementedError
    reply = await answer_chat(model, [human], CONFIG, video=VideoSkillSession(human, None, []))
    assert reply.content == "你好。"
    model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["research_assistant", "send_email", "video_operation"])
async def test_unavailable_tool_calls_are_not_executed_or_returned(monkeypatch, tool_name):
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    model = chat_model(
        AIMessage(content="", tool_calls=[{"name": tool_name, "args": {}, "id": "obsolete"}])
    )
    reply = await answer_chat(model, [HumanMessage(content="执行操作")], CONFIG)
    assert reply.response_metadata["tool_status"] == "invalid"
    assert reply.content and not reply.tool_calls
    model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_model_failure_keeps_existing_error_semantics(monkeypatch):
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    model = chat_model(AIMessage(content=""))
    model.ainvoke.side_effect = ConnectionError("provider unavailable")
    with pytest.raises(ConnectionError):
        await answer_chat(model, [HumanMessage(content="你好")], CONFIG)


@pytest.mark.asyncio
async def test_main_model_cancellation_propagates(monkeypatch):
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def slow_reply(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    model = chat_model(AIMessage(content=""))
    model.ainvoke.side_effect = slow_reply
    invocation = asyncio.create_task(answer_chat(model, [HumanMessage(content="你好")], CONFIG))
    async with asyncio.timeout(2):
        await started.wait()
        invocation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await invocation
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_chat_prompt_enforces_plain_voice_output_and_map_poi_distance_routing(monkeypatch):
    monkeypatch.setattr(settings, "AMAP_MCP_ENABLED", True)
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    model = chat_model(AIMessage(content="好的。"))
    await answer_chat(model, [HumanMessage(content="你好")], CONFIG)
    sent_prompt = model.ainvoke.await_args.args[0]
    rules = "\n".join(
        message.content for message in sent_prompt if isinstance(message, SystemMessage)
    )
    assert "自然纯文本" in rules
    assert "不依赖联网搜索" in rules
    assert "专用工具已返回的数据可据实回答" in rules
    assert "仅回忆去过或住过的地方时不查地图" in rules
    assert "maps_distance" in rules
