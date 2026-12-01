import importlib
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock, call

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from app.core import settings as app_settings
from app.core.skills import IMAGE_SKILL_NAME, SkillDefinition
from app.models.image import ImageEditLimitError
from app.schemas.image import ImageListQuery, ImageLoop, ImageStatus, ImageTask, ImageTaskPage
from app.schemas.layered_memory import LayeredMemoryCreate
from app.services.memory.layered_store import LayeredMemoryService, reset_hot_cache
from app.services.skills import image_voice

agent_module = importlib.import_module("app.agents.voice_chat")
SKILL_REFERENCE = "已发布图像工作流测试说明"


def operation(action: str, **args: str | int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "image_voice_operation", "args": {"action": action, **args}, "id": "call"}
        ],
    )


def image_task(image_id: int, status: ImageStatus, *, parent: int | None = None) -> ImageTask:
    return ImageTask(
        id=image_id,
        title="纸艺风景",
        prompt="测试图像",
        model="qwen-image-3.0",
        status=status,
        source_image_id=parent,
        source_file_ids=[],
        size=None,
        image_url="https://images.example.com/art.png" if status == ImageStatus.SUCCEEDED else None,
        error_code=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )


def config(*, authenticated: str = "7", voice: bool = True) -> dict:
    return {
        "configurable": {
            "user_id": "7",
            "authenticated_user_id": authenticated,
            "thread_id": "voice-image-tests",
        },
        "metadata": {"execution_response_id": "response"} if voice else {},
    }


def user_input(text: str, turn: str = "one") -> dict:
    return {"messages": [HumanMessage(content=text, id=f"voice-input-{turn}")]}


@pytest.fixture
def setup(monkeypatch):
    model = Mock(ainvoke=AsyncMock(return_value=AIMessage(content="普通回复")))
    model.bind_tools.return_value = model
    service = Mock(create=AsyncMock(), query=AsyncMock(), list_tasks=AsyncMock())
    reflection = Mock(schedule=Mock())
    monkeypatch.setattr(agent_module, "get_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: reflection)
    monkeypatch.setattr(image_voice, "get_image_service", lambda: service)
    monkeypatch.setattr(app_settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        app_settings,
        "_image_skill",
        SkillDefinition(IMAGE_SKILL_NAME, "语音生成图像", SKILL_REFERENCE, "a" * 64),
    )
    graph = agent_module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    return graph, model, service, reflection


@pytest.mark.asyncio
async def test_active_layered_procedure_previews_without_submitting(setup):
    reset_hot_cache()
    graph, model, service, _ = setup
    model.ainvoke.return_value = operation("create", prompt="纸艺小船")
    service.create.return_value = image_task(14, ImageStatus.QUEUED)
    store = InMemoryStore()
    await LayeredMemoryService(store).upsert_item(
        "7",
        LayeredMemoryCreate(
            layer="procedural",
            category="procedure",
            procedure_key="image_review_first",
            procedure_domain="image",
            text="先看方案",
            enabled=True,
        ),
    )
    graph.store = store
    draft = await graph.ainvoke(user_input("生成一张纸艺小船的图片"), config())
    assert draft["messages"][0].response_metadata["image_status"] == "plan_ready"
    assert "纸艺小船" in draft["messages"][0].text
    service.create.assert_not_awaited()
    await graph.ainvoke(user_input("直接生成一张纸艺小船的图片", "direct"), config())
    service.create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("expire", [False, True], ids=["topic-switch", "timeout"])
async def test_voice_edit_asks_for_id_when_image_context_is_stale(setup, monkeypatch, expire):
    graph, model, service, _ = setup
    model.ainvoke.side_effect = [
        operation("detail", image_id=12),
        *([] if expire else [AIMessage(content="普通回复")]),
        operation("edit", prompt="把背景换成蓝色"),
    ]
    service.query.return_value = image_task(12, ImageStatus.SUCCEEDED)
    service.create.return_value = image_task(13, ImageStatus.QUEUED, parent=12)
    await graph.ainvoke(user_input("查一下十二号图片的详情"), config())
    if expire:
        clock = Mock(wraps=datetime)
        clock.now.return_value = datetime.now(UTC) + timedelta(minutes=11)
        monkeypatch.setattr(image_voice, "datetime", clock)
    else:
        await graph.ainvoke(user_input("解释一下什么是质数", "other"), config())
    follow_up = await graph.ainvoke(user_input("把这张图的背景换成蓝色", "edit"), config())
    assert follow_up["messages"][0].response_metadata["image_status"] == "clarification"
    assert "编号" in follow_up["messages"][0].text
    service.create.assert_not_awaited()
    model.ainvoke.side_effect = [operation("edit", image_id=12, prompt="把背景换成蓝色")]
    explicit = await graph.ainvoke(user_input("把十二号图片的背景换成蓝色", "explicit"), config())
    assert explicit["messages"][0].response_metadata["image"]["source_image_id"] == 12
    assert service.create.await_args.kwargs["source_image_id"] == 12


@pytest.mark.asyncio
async def test_legacy_image_context_does_not_supply_an_edit_target(setup):
    _, model, service, _ = setup
    model.ainvoke.return_value = operation("edit", prompt="背景换蓝色")
    service.create.return_value = image_task(13, ImageStatus.QUEUED, parent=12)
    session = image_voice.ImageVoiceSession(
        user_input("把这张图的背景换成蓝色")["messages"][0],
        {"user_id": "7", "image_id": 12},
        Mock(),
    )
    response = await session.answer(model, config())
    assert response is not None and response.response_metadata["image_status"] == "clarification"
    service.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_voice_background_change_requires_an_image_reference(setup):
    graph, model, service, _ = setup
    model.ainvoke.side_effect = [operation("detail", image_id=12), AIMessage(content="普通回复")]
    service.query.return_value = image_task(12, ImageStatus.SUCCEEDED)
    await graph.ainvoke(user_input("查一下十二号图片的详情"), config())
    follow_up = await graph.ainvoke(user_input("把背景颜色改浅一点", "edit"), config())
    assert follow_up["messages"][0].response_metadata.get("image_status") is None
    assert all(
        message.name != "image_skill_reference" for message in model.ainvoke.await_args.args[0]
    )
    service.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transcript", ["请生成一张图像，纸艺风景里有一座绿色小山", "给我画个纸艺风格的小山"]
)
async def test_voice_generation_is_idempotent_and_publishes_structured_task(setup, transcript):
    graph, model, service, reflection = setup
    model.ainvoke.return_value = operation("create", prompt="纸艺风景，一座绿色小山")
    service.create.return_value = image_task(12, ImageStatus.QUEUED)
    request = user_input(transcript)
    events = [event async for event in graph.astream(request, config(), stream_mode="custom")]
    task_event = next(
        event.content[0] for event in events if event.content[0]["type"] == "image.task"
    )
    image = task_event["image"]
    assert image["id"] == 12
    assert image["status"] == "QUEUED" and image["image_url"] is None
    assert any(
        event.content[0].get("image") == image
        for event in events
        if event.content[0]["type"] == "execution.progress"
    )
    result = await graph.ainvoke(request, config())
    assert "图像编号 12" in result["messages"][0].content
    assert service.create.await_args_list[0] == service.create.await_args_list[1]
    assert service.create.await_args.args[0] == 7
    assert service.create.await_args.kwargs["loop"] is True
    assert model.ainvoke.await_count == 2
    reference = next(
        message
        for message in model.ainvoke.await_args.args[0]
        if message.name == "image_skill_reference"
    )
    assert isinstance(reference, HumanMessage)
    assert json.loads(reference.content) == {
        "name": IMAGE_SKILL_NAME,
        "instructions": SKILL_REFERENCE,
    }
    reflection.schedule.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_voice_image_requires_published_skill(setup, monkeypatch, enabled):
    graph, model, service, _ = setup
    monkeypatch.setattr(app_settings, "IMAGE_SKILL_ENABLED", enabled)
    if enabled:
        monkeypatch.setattr(app_settings, "_image_skill", None)
    result = await graph.ainvoke(user_input("请生成一张图片，画一棵树"), config())
    assert result["messages"][0].response_metadata["image_status"] == "unavailable"
    model.ainvoke.assert_not_awaited()
    service.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_image_voice_request_does_not_load_image_workflow(setup):
    graph, model, service, _ = setup
    await graph.ainvoke(user_input("你好"), config())
    assert all(
        message.name != "image_skill_reference" for message in model.ainvoke.await_args.args[0]
    )
    service.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_voice_edits_use_saved_target_and_stop_when_limit_reached(setup):
    graph, model, service, _ = setup
    model.ainvoke.side_effect = [
        operation("detail", image_id=12),
        operation("edit", prompt="把背景换成蓝色"),
        operation("edit", prompt="把背景换成灰色"),
    ]
    service.query.return_value = image_task(12, ImageStatus.SUCCEEDED)
    service.create.side_effect = [
        image_task(13, ImageStatus.QUEUED, parent=12).model_copy(
            update={"loop_root_image_id": 12, "loop_version": 3}
        ),
        ImageEditLimitError(3),
    ]
    detail = await graph.ainvoke(user_input("查一下十二号图片的状态"), config())
    assert detail["messages"][0].response_metadata["image"]["image_url"].endswith("/art.png")
    assert "纸艺风景" in detail["messages"][0].content
    assert "生成描述为：测试图像" in detail["messages"][0].content
    service.query.assert_awaited_once_with(12, 7)
    edited = await graph.ainvoke(user_input("这张图的背景换成蓝色", "two"), config())
    assert edited["messages"][0].response_metadata["image"]["loop_version"] == 3
    stopped = await graph.ainvoke(user_input("这张图的背景换成灰色", "three"), config())
    assert "3 次" in stopped["messages"][0].content
    assert stopped["messages"][0].response_metadata["execution"]["status"] == "failed"
    assert [call.kwargs["source_image_id"] for call in service.create.await_args_list] == [12, 13]
    assert model.ainvoke.await_count == 3


@pytest.mark.asyncio
async def test_voice_can_accept_an_explicit_loop_version_without_generating(setup):
    graph, model, service, _ = setup
    service.close_loop = AsyncMock(
        return_value=ImageLoop(
            root_image_id=12,
            used_edits=3,
            max_edits=5,
            status="ACCEPTED",
            accepted_image_id=13,
            versions=[],
        )
    )
    result = await graph.ainvoke(user_input("就用十三号图片"), config())
    assert "已采用 13 号图片" in result["messages"][0].content
    service.close_loop.assert_awaited_once_with(13, 7, "ACCEPTED")
    service.create.assert_not_awaited()
    model.ainvoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcript", "term", "field"),
    [
        ("我想看标题叫远山的图片", "远山", "title"),
        ("看看有没有画着蓝色小船的图片", "蓝色小船", "content"),
    ],
)
async def test_voice_search_shows_single_match_and_details(setup, transcript, term, field):
    graph, model, service, _ = setup
    model.ainvoke.return_value = operation("search", query=term, search_field=field)
    task = image_task(12, ImageStatus.SUCCEEDED).model_copy(update={"size": "1024*768"})
    service.list_tasks.return_value = ImageTaskPage(
        items=[task], total=1, page=1, page_size=6, total_pages=1
    )
    result = await graph.ainvoke(user_input(transcript), config())
    answer = result["messages"][0]
    assert "1024 乘 768" in answer.content
    assert answer.response_metadata["execution"]["image"]["id"] == 12
    service.list_tasks.assert_awaited_once_with(
        7, ImageListQuery(q=term, search_field=field, page_size=6)
    )
    service.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcript", "selected_id"),
    [("十八号", 18), ("查一下 17 号", 17), ("16", 16), ("这张图的画面详情", None), ("19号", None)],
)
async def test_voice_search_publishes_ordered_results_and_accepts_a_follow_up_id(
    setup, transcript, selected_id
):
    graph, model, service, _ = setup
    model.ainvoke.return_value = operation("search", query="远山")
    service.list_tasks.return_value = ImageTaskPage(
        items=[image_task(i, ImageStatus.SUCCEEDED) for i in range(18, 12, -1)],
        total=8,
        page=1,
        page_size=6,
        total_pages=2,
    )
    events = [
        event.content[0]
        async for event in graph.astream(
            user_input("找找远山的图片"), config(), stream_mode="custom"
        )
    ]
    result = next(event for event in events if event["type"] == "image.list")
    assert [item["id"] for item in result["items"]] == list(range(18, 12, -1))
    final = events[-1]
    assert final["type"] == "execution.progress"
    assert final["image_results"] == {"items": result["items"], "total": 8}
    assert "8 张" in final["text"] and "6 张" in final["text"]
    service.query.return_value = image_task(selected_id or 18, ImageStatus.SUCCEEDED)
    follow_up = await graph.ainvoke(user_input(transcript, "two"), config())
    metadata = follow_up["messages"][0].response_metadata
    if selected_id is not None:
        assert metadata["image"]["id"] == selected_id
        service.query.assert_awaited_once_with(selected_id, 7)
        assert model.ainvoke.await_count == 1
    else:
        assert metadata["image_status"] == "clarification"
        service.query.assert_not_awaited()
        correction = await graph.ainvoke(user_input("十八号", "three"), config())
        assert correction["messages"][0].response_metadata["image"]["id"] == 18
        service.query.assert_awaited_once_with(18, 7)
        assert model.ainvoke.await_count == 1
    service.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_voice_short_id_does_not_reuse_a_list_after_another_topic(setup):
    graph, model, service, _ = setup
    model.ainvoke.side_effect = [
        operation("search", query="远山"),
        AIMessage(content="普通回复"),
        AIMessage(content="普通回复"),
    ]
    service.list_tasks.return_value = ImageTaskPage(
        items=[image_task(i, ImageStatus.SUCCEEDED) for i in (18, 17)],
        total=2,
        page=1,
        page_size=6,
        total_pages=1,
    )
    await graph.ainvoke(user_input("找找远山的图片"), config())
    await graph.ainvoke(user_input("解释一下什么是质数", "other"), config())
    follow_up = await graph.ainvoke(user_input("十八号", "number"), config())
    assert follow_up["messages"][0].response_metadata.get("image_status") is None
    service.query.assert_not_awaited()


@pytest.mark.asyncio
async def test_voice_search_reports_no_results_without_a_fabricated_image(setup):
    graph, model, service, _ = setup
    model.ainvoke.return_value = operation("search", query="蓝色小船")
    service.list_tasks.return_value = ImageTaskPage(
        items=[], total=0, page=1, page_size=6, total_pages=0
    )
    result = await graph.ainvoke(user_input("展示蓝色小船的图片"), config())
    answer = result["messages"][0]
    data = answer.response_metadata
    assert data["image_status"] == "not_found"
    assert "最近 3 天没有可展示的图片" in answer.content
    assert service.list_tasks.await_count == 2
    assert "image" not in data["execution"] and "image_results" not in data["execution"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcript", "intent", "original_query"),
    [
        ("找找标题叫远山的图片", operation("search", query="远山"), True),
        ("查一下图像编号 999", operation("detail", image_id=999), False),
        ("看看我最近三天的图片", operation("recent"), False),
    ],
)
async def test_voice_query_lists_images_from_three_days_on_miss_or_explicit_request(
    setup, transcript, intent, original_query
):
    graph, model, service, _ = setup
    model.ainvoke.return_value = intent
    service.query.side_effect = LookupError
    recent = ImageTaskPage(
        items=[image_task(15, ImageStatus.SUCCEEDED)], total=1, page=1, page_size=6, total_pages=1
    )
    empty = recent.model_copy(update={"items": [], "total": 0, "total_pages": 0})
    service.list_tasks.side_effect = [empty, recent] if original_query else [recent]
    start = datetime.now(UTC) - timedelta(days=3)
    events = [
        event.content[0]
        async for event in graph.astream(user_input(transcript), config(), stream_mode="custom")
    ]
    end = datetime.now(UTC) - timedelta(days=3)
    assert service.list_tasks.await_count == (2 if original_query else 1)
    if original_query:
        assert service.list_tasks.await_args_list[0] == call(
            7, ImageListQuery(q="远山", page_size=6)
        )
    args, kwargs = service.list_tasks.await_args
    assert args == (7, ImageListQuery(page_size=6))
    assert start <= kwargs["created_since"] <= end
    result = next(event for event in events if event["type"] == "image.list")
    assert result["items"][0]["id"] == 15
    assert datetime.fromisoformat(result["items"][0]["create_time"]) == recent.items[0].create_time
    final = events[-1]
    assert final["image_results"] == {"items": result["items"], "total": 1}
    assert "最近 3 天有 1 张图片" in final["text"]
    assert ("没有找到符合条件" in final["text"]) == (transcript != "看看我最近三天的图片")
    service.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_voice_query_does_not_report_a_database_failure_as_no_match(setup):
    graph, model, service, _ = setup
    model.ainvoke.return_value = operation("detail", image_id=12)
    service.query.side_effect = RuntimeError
    result = await graph.ainvoke(user_input("查一下十二号图片"), config())
    assert result["messages"][0].response_metadata["image_status"] == "operation_failed"
    service.list_tasks.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "settings", "decision", "expected"),
    [
        ("先不要生成图片", config(), operation("create", prompt="猫"), "clarification"),
        (
            "编辑图片 12 的背景",
            config(),
            operation("edit", image_id=99, prompt="猫"),
            "clarification",
        ),
        ("请生成一张图片", config(), AIMessage(content="虚构的图片"), "clarification"),
        ("请生成一张图片", config(), TimeoutError(), "timeout"),
        ("不要查询我的图片", config(), operation("recent"), "clarification"),
        (
            "查一下标题叫去掉背景的图片",
            config(),
            operation("edit", image_id=12, prompt="去掉背景"),
            "clarification",
        ),
        (
            "查找蓝色小船的图片",
            config(),
            operation("search", query="其他标题"),
            "clarification",
        ),
        ("请生成一张图片", config(authenticated="8"), AIMessage(content="普通回复"), None),
        ("请生成一张图片", config(voice=False), AIMessage(content="普通回复"), None),
    ],
)
async def test_voice_requires_current_authorized_unambiguous_operation(
    setup, text, settings, decision, expected
):
    graph, model, service, _ = setup
    model.ainvoke.side_effect = [decision]
    result = await graph.ainvoke(user_input(text), settings)
    assert result["messages"][0].response_metadata.get("image_status") == expected
    service.create.assert_not_awaited()
    service.query.assert_not_awaited()
    service.list_tasks.assert_not_awaited()
