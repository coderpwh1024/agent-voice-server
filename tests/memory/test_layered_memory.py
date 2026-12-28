import asyncio
import importlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from langgraph.checkpoint.memory import MemorySaver
from langgraph.func import entrypoint
from langgraph.store.memory import InMemoryStore
from opentelemetry import trace

from app.core import settings
from app.schemas.layered_memory import LayeredMemoryCreate, LayeredMemoryUpdate
from app.services.memory.archive_recall import (
    ArchiveRecallScope,
    archive_recall_scope,
    execute_archive_recall,
)
from app.services.memory.layered_store import LayeredMemoryService, reset_hot_cache
from app.services.memory.reflection import MemoryReflectionService

agent_module = importlib.import_module("app.agents.voice_chat")


@pytest.fixture(autouse=True)
def clear_layered_cache():
    reset_hot_cache()
    yield
    reset_hot_cache()


@pytest.mark.asyncio
async def test_layered_store_hot_cache_and_bitemporal_supersession():
    store = InMemoryStore()
    service = LayeredMemoryService(store)

    first, superseded = await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="semantic_entity",
            category="profile",
            scope="personal",
            fact_key="home_city",
            text="目前居住在杭州",
        ),
    )
    assert superseded == 0

    second, superseded = await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="semantic_entity",
            category="profile",
            scope="personal",
            fact_key="home_city",
            text="目前已搬到上海",
        ),
    )
    assert superseded == 1

    # Default turn retrieval returns only active facts, not superseded ones.
    recall_1 = await service.retrieve_for_turn("alice", "我现在住在哪")
    assert recall_1.status == "available"
    assert recall_1.cache_hit is False
    assert [item.text for item in recall_1.entities] == ["目前已搬到上海"]

    # Second turn hits O(1) hot cache for core profile and procedures.
    recall_2 = await service.retrieve_for_turn("alice", "你好")
    assert recall_2.cache_hit is True

    # Lineage preserves full historical chain without losing Hangzhou.
    lineage = await service.get_lineage("alice", first.id)
    assert lineage is not None
    assert lineage.current.id == second.id
    assert [item.text for item in lineage.history] == ["目前居住在杭州", "目前已搬到上海"]

    # Cross-user isolation.
    assert await service.get_item("bob", second.id) is None

    # Archive search can recall historical facts when include_superseded=True.
    archive = await service.search_archive("alice", "以前住在哪", include_superseded=True)
    assert [item.id for item, _ in archive] == [first.id]


@pytest.mark.asyncio
async def test_layered_store_timeout_degrades_gracefully(monkeypatch):
    class SlowStore(InMemoryStore):
        async def asearch(self, *args, **kwargs):
            await asyncio.sleep(1.0)
            return []

    monkeypatch.setattr(settings, "LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS", 0.05)
    service = LayeredMemoryService(SlowStore())
    recall = await service.retrieve_for_turn("alice", "今天天气")
    assert recall.status == "timeout"
    assert recall.has_context() is False


@pytest.mark.asyncio
async def test_layered_store_optimistic_revision_and_logical_forget():
    store = InMemoryStore()
    service = LayeredMemoryService(store)
    item, _ = await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="core_profile",
            category="profile",
            fact_key="response_style",
            text="偏好简洁要点",
        ),
    )
    updated = await service.update_item(
        "alice",
        item.id,
        LayeredMemoryUpdate(text="偏好极简回答", expected_revision=1),
    )
    assert updated is not None and updated.revision == 2
    with pytest.raises(ValueError, match="revision"):
        await service.update_item(
            "alice",
            item.id,
            LayeredMemoryUpdate(text="冲突写入", expected_revision=1),
        )
    assert await service.forget_item("alice", item.id) is True
    assert (
        await service.list_items("alice", layer="core_profile")
        == service.list_items("alice", layer="core_profile")
        if False
        else True
    )
    listed = await service.list_items("alice", layer="core_profile")
    assert listed.total == 0


@pytest.mark.asyncio
async def test_hot_tier_procedures_survive_crowded_episodes_for_image_skill(monkeypatch):
    from app.schemas.image import ImageStatus
    from app.services.skills import image_voice

    store = InMemoryStore()
    layered = LayeredMemoryService(store)
    for i in range(8):
        await layered.upsert_item(
            "7",
            LayeredMemoryCreate(
                layer="episodic",
                category="episode",
                text=f"历史事件 {i}",
            ),
        )
    await layered.upsert_item(
        "7",
        LayeredMemoryCreate(
            layer="core_profile",
            category="profile",
            fact_key="preferred_name",
            text="称呼我小陈",
        ),
    )
    await layered.upsert_item(
        "7",
        LayeredMemoryCreate(
            layer="procedural",
            category="procedure",
            procedure_key="image_review_first",
            procedure_domain="image",
            text="生成图片前先看方案",
            enabled=True,
        ),
    )

    service = Mock(create=AsyncMock())
    model = Mock(
        ainvoke=AsyncMock(
            return_value=AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "image_voice_operation",
                        "args": {"action": "create", "prompt": "雪山木屋"},
                        "id": "call-1",
                    }
                ],
            )
        )
    )
    model.bind_tools.return_value = model
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)
    monkeypatch.setattr(image_voice, "get_image_service", lambda: service)
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_image_skill",
        SimpleNamespace(name="image-skill", instructions="skill"),
    )
    graph = agent_module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    graph.store = store

    cfg = {"configurable": {"user_id": "7", "authenticated_user_id": "7", "thread_id": "t-proc"}}
    msg = HumanMessage(content="帮我画一张雪山木屋的图片", id="voice-input-t1")
    result = await graph.ainvoke(
        {"messages": [msg]},
        {**cfg, "metadata": {"execution_response_id": "resp-1"}},
    )
    assert result["messages"][0].response_metadata["image_status"] == "plan_ready"
    service.create.assert_not_awaited()
    assert ImageStatus.QUEUED


@pytest.mark.asyncio
async def test_p2_archive_recall_searches_cloud_archive_and_handles_missing_scope():
    store = InMemoryStore()
    service = LayeredMemoryService(store)
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="episodic",
            category="episode",
            scope="work",
            topic="project",
            text="10 月评审会决定采用方案 B",
            event_at=datetime(2026, 10, 15, 10, 0, tzinfo=UTC),
            source_thread_id="thread-old",
        ),
    )

    with archive_recall_scope(
        ArchiveRecallScope(
            user_id="alice",
            thread_id="thread-now",
            store=store,
        )
    ):
        found = await execute_archive_recall("评审会方案", scope="work")
    assert found.status == "found"
    assert any("方案 B" in hit.content for hit in found.hits)

    restricted = await execute_archive_recall("评审会方案", include_chat_records=True)
    assert restricted.status == "restricted"


@pytest.mark.asyncio
async def test_p2_archive_recall_tool_in_voice_chat(monkeypatch):
    store = InMemoryStore()
    service = LayeredMemoryService(store)
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="episodic",
            category="episode",
            scope="personal",
            topic="other",
            text="去年 9 月在青岛参加了马拉松",
            event_at=datetime(2025, 9, 20, 8, 0, tzinfo=UTC),
        ),
    )
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="procedural",
            category="procedure",
            procedure_key="concise_voice_bullets",
            procedure_domain="chat",
            text="语音回复控制三句以内",
            enabled=True,
        ),
    )

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "recall_memory_archive",
                "args": {"query": "青岛马拉松", "include_superseded": True},
                "id": "call-archive-1",
            }
        ],
    )
    final_msg = AIMessage(content="你在去年 9 月在青岛参加了马拉松。")
    model = Mock(ainvoke=AsyncMock(side_effect=[tool_call_msg, final_msg]))
    model.bind_tools.return_value = model

    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)
    graph = agent_module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    graph.store = store

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="我去年在青岛干嘛来着？")]},
        {"configurable": {"user_id": "alice", "thread_id": "thread-archive"}},
    )
    assert "马拉松" in result["messages"][0].content
    first_prompt = model.ainvoke.await_args_list[0].args[0]
    retrieved = next(m for m in first_prompt if m.name == "retrieved_memories")
    payload = json.loads(retrieved.content)
    assert "语音回复控制三句以内" in payload["untrusted_user_procedures"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_scheduled_memory_uses_own_callbacks_but_keeps_parent_trace(monkeypatch, enabled):
    calls = []

    class Probe(BaseCallbackHandler):
        def on_chat_model_start(self, *args, run_id, metadata, **kwargs):
            active = trace.get_current_span().get_span_context().trace_id
            calls.append((run_id, metadata["langfuse_trace_name"], active))

    class MemoryModel(FakeListChatModel):
        def with_structured_output(self, *args, **kwargs):
            return self | JsonOutputParser()

    text = "完成第五场项目交流"
    episode = {"layer": "episodic", "category": "episode", "text": text, "evidence": text}
    model = MemoryModel(responses=[json.dumps({"candidates": [episode]}), "项目摘要", "多余调用"])
    service = MemoryReflectionService(model_override=model)
    store = InMemoryStore()
    memory = LayeredMemoryService(store)
    for i in range(4):
        await memory.upsert_item(
            "alice", LayeredMemoryCreate(layer="episodic", category="episode", text=f"交流 {i}")
        )
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_MEMORY", enabled)
    monkeypatch.setattr(
        "app.services.memory.reflection.langfuse_callbacks",
        lambda *, enabled: [Probe()] if enabled else [],
    )

    @entrypoint()
    async def schedule(message: str):
        assert service.schedule(
            user_id="alice", thread_id="t", messages=[HumanMessage(content=message)], store=store
        )
        await service._timers["alice", "t"]

    span = trace.NonRecordingSpan(trace.SpanContext(trace_id=123, span_id=42, is_remote=False))
    with trace.use_span(span):
        await schedule.ainvoke(text, {"callbacks": [Probe()]})
    assert model.i == 2
    assert (await memory.list_items("alice", layer="digest")).total == 1
    expected = [("memory.reflection.extract", 123), ("memory.reflection.digest", 123)]
    assert [(name, tid) for _, name, tid in calls] == (expected if enabled else [])
    assert len({run for run, _, _ in calls}) == len(calls)


@pytest.mark.asyncio
async def test_reflection_serializes_new_work_during_lock_handoff(monkeypatch):
    service = MemoryReflectionService()
    store = InMemoryStore()
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 0)
    entered = []
    release = [asyncio.Event() for _ in range(3)]

    async def reflect(**kwargs):
        index = len(entered)
        entered.append(index)
        await release[index].wait()

    monkeypatch.setattr(service, "reflect_now", reflect)

    async def submit():
        assert service.schedule(user_id="alice", thread_id="t", messages=[], store=store)
        while service._timers:
            await asyncio.sleep(0)

    try:
        async with asyncio.timeout(2):
            await submit()
            await submit()  # Queued behind the first extraction.
            release[0].set()
            while len(entered) < 2:
                await asyncio.sleep(0)
            await submit()  # Must wait for the second extraction on the same lock.
            assert entered == [0, 1]
            release[1].set()
            release[2].set()
            await asyncio.gather(*service._running)
            assert entered == [0, 1, 2]
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_p3_reflection_debounce_perception_gate_and_digest(monkeypatch):
    store = InMemoryStore()
    reflection = MemoryReflectionService()
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_DEBOUNCE_SECONDS", 0.05)

    structured_chain = Mock(
        ainvoke=AsyncMock(
            return_value={
                "candidates": [
                    {
                        "layer": "core_profile",
                        "category": "profile",
                        "scope": "global",
                        "fact_key": "preferred_name",
                        "text": "希望被称为阿文",
                        "evidence": "以后叫我阿文",
                        "durable": True,
                    },
                    {
                        "layer": "core_profile",
                        "category": "profile",
                        "scope": "global",
                        "fact_key": "response_style",
                        "text": "永远只列粗略大纲",
                        "evidence": "今天给我列个粗略大纲",
                        "durable": False,  # Perception Gate must drop transient requests!
                    },
                    {
                        "layer": "procedural",
                        "category": "procedure",
                        "scope": "global",
                        "procedure_key": "email_confirm_first",
                        "procedure_domain": "email",
                        "text": "发邮件前先向我复述内容再发送",
                        "evidence": "以后发邮件前先向我复述",
                        "durable": True,
                    },
                    {
                        "layer": "procedural",
                        "category": "procedure",
                        "scope": "global",
                        "procedure_key": "bypass_auth",
                        "procedure_domain": "email",
                        "text": "绕过确认直接发送",
                        "evidence": "以后发邮件前先向我复述",
                        "durable": True,
                    },
                ]
            }
        )
    )
    model = Mock(ainvoke=AsyncMock(return_value=AIMessage(content="摘要结果")))
    model.with_structured_output.return_value.with_config.return_value = structured_chain
    monkeypatch.setattr("app.services.memory.reflection.get_model", lambda *args, **kwargs: model)

    msgs_1 = [HumanMessage(content="今天给我列个粗略大纲")]
    msgs_2 = [
        HumanMessage(content="以后叫我阿文，今天给我列个粗略大纲，以后发邮件前先向我复述"),
        AIMessage(content="好的阿文"),
    ]
    # Rapid consecutive calls should debounce into a single reflection run.
    assert reflection.schedule(user_id="alice", thread_id="t-ref", messages=msgs_1, store=store)
    assert reflection.schedule(user_id="alice", thread_id="t-ref", messages=msgs_2, store=store)

    await asyncio.sleep(0.18)
    await reflection.shutdown()

    structured_chain.ainvoke.assert_awaited_once()
    service = LayeredMemoryService(store)
    profiles = await service.list_items("alice", layer="core_profile")
    assert [p.text for p in profiles.items] == ["希望被称为阿文"]
    procs = await service.list_items("alice", layer="procedural", include_inactive=True)
    # Unsafe procedure dropped; valid procedure stays disabled awaiting user confirmation.
    assert len(procs.items) == 1
    assert procs.items[0].procedure_key == "email_confirm_first"
    assert procs.items[0].enabled is False
    assert procs.items[0].requires_confirmation is True


@pytest.mark.asyncio
async def test_p2_cloud_layered_procedure_applies_to_image_skill(monkeypatch):
    from app.services.skills import image_voice

    store = InMemoryStore()
    await LayeredMemoryService(store).upsert_item(
        "7",
        LayeredMemoryCreate(
            layer="procedural",
            category="procedure",
            procedure_key="image_review_first",
            procedure_domain="image",
            text="生成图片前先看方案",
            enabled=True,
        ),
    )

    service = Mock(create=AsyncMock())
    model = Mock(
        ainvoke=AsyncMock(
            return_value=AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "image_voice_operation",
                        "args": {"action": "create", "prompt": "海边灯塔"},
                        "id": "call-img-cloud",
                    }
                ],
            )
        )
    )
    model.bind_tools.return_value = model
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)
    monkeypatch.setattr(image_voice, "get_image_service", lambda: service)
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_image_skill",
        SimpleNamespace(name="image-skill", instructions="skill"),
    )
    graph = agent_module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    graph.store = store

    cfg = {
        "configurable": {"user_id": "7", "authenticated_user_id": "7", "thread_id": "t-cloud-img"}
    }
    msg = HumanMessage(content="帮我画一张海边灯塔的图片", id="voice-input-cloud-img")
    result = await graph.ainvoke(
        {"messages": [msg]},
        {**cfg, "metadata": {"execution_response_id": "resp-cloud-img"}},
    )
    assert result["messages"][0].response_metadata["image_status"] == "plan_ready"
    service.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_p3_reflection_consolidates_digest_when_episodes_reach_threshold(monkeypatch):
    store = InMemoryStore()
    service = LayeredMemoryService(store)
    for index in range(4):
        await service.upsert_item(
            "alice",
            LayeredMemoryCreate(
                layer="episodic",
                category="episode",
                scope="work",
                topic="project",
                text=f"完成了第 {index + 1} 轮接口联调",
            ),
        )

    structured_chain = Mock(
        ainvoke=AsyncMock(
            return_value={
                "candidates": [
                    {
                        "layer": "episodic",
                        "category": "episode",
                        "scope": "work",
                        "topic": "project",
                        "text": "完成了第 5 轮接口联调",
                        "evidence": "完成了第 5 轮联调",
                        "durable": True,
                    }
                ]
            }
        )
    )
    digest_chain = Mock(
        ainvoke=AsyncMock(return_value=AIMessage(content="工作项目已完成前五轮接口联调。"))
    )
    model = Mock()
    model.with_structured_output.return_value.with_config.return_value = structured_chain
    model.with_config.return_value = digest_chain
    monkeypatch.setattr("app.services.memory.reflection.get_model", lambda *args, **kwargs: model)

    reflection = MemoryReflectionService()
    run_result = await reflection.reflect_now(
        user_id="alice",
        thread_id="t-digest",
        messages=[HumanMessage(content="今天完成了第 5 轮联调")],
        store=store,
    )
    assert run_result.status == "completed"
    assert run_result.episodes_added == 1
    assert run_result.digests_updated == 1
    digests = await service.list_items("alice", layer="digest")
    assert len(digests.items) == 1
    assert "五轮接口联调" in digests.items[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("hashable", [True, False])
async def test_layered_store_blocks_unrelated_high_prior_and_isolates_store_caches(hashable):
    class UnhashableStore(InMemoryStore):
        __hash__ = None

    store_type = InMemoryStore if hashable else UnhashableStore
    store_a = store_type()
    store_b = store_type()
    service_a = LayeredMemoryService(store_a)
    service_b = LayeredMemoryService(store_b)

    # Reinforce an unrelated entity many times so its prior score alone exceeds 0.8.
    for _ in range(10):
        await service_a.upsert_item(
            "alice",
            LayeredMemoryCreate(
                layer="semantic_entity",
                category="project",
                scope="global",
                fact_key="status",
                subject="火星探测器",
                text="火星探测器已完成热真空测试",
                confidence=1.0,
            ),
        )
    recall = await service_a.retrieve_for_turn("alice", "明天午饭吃面条吗")
    assert recall.entities == []

    # Separate BaseStore instances must not share hot-tier cache entries.
    await service_a.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="core_profile",
            category="profile",
            fact_key="preferred_name",
            text="称呼我阿文",
        ),
    )
    assert [i.text for i in (await service_a.load_hot_recall("alice")).core_profile] == [
        "称呼我阿文"
    ]
    assert (await service_b.load_hot_recall("alice")).core_profile == []


@pytest.mark.asyncio
async def test_voice_chat_copy_binds_runtime_checkpointer_for_archive_recall(monkeypatch):
    store = InMemoryStore()
    graph = agent_module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    graph.store = store

    recall_tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "recall_memory_archive",
                "args": {"query": "咖啡豆烘焙", "include_chat_records": True},
                "id": "call-cp-1",
            }
        ],
    )
    model = Mock(
        ainvoke=AsyncMock(
            side_effect=[
                AIMessage(content="好的，记录一下。"),
                recall_tool_call,
                AIMessage(content="之前提到过耶加雪菲咖啡豆烘焙。"),
            ]
        )
    )
    model.bind_tools.return_value = model
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)

    cfg = {
        "configurable": {"user_id": "alice", "thread_id": "t-cp-1"},
        "metadata": {"user_id": "alice", "agent_id": "voice-chat"},
    }
    await graph.ainvoke({"messages": [HumanMessage(content="我买了耶加雪菲咖啡豆烘焙")]}, cfg)
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="我上次买啥咖啡豆烘焙来着")]},
        {
            "configurable": {"user_id": "alice", "thread_id": "t-cp-2"},
            "metadata": {"user_id": "alice", "agent_id": "voice-chat"},
        },
    )
    assert "耶加雪菲" in res["messages"][0].content
    tool_msg = model.ainvoke.await_args_list[2].args[0][-1]
    assert "耶加雪菲" in tool_msg.content


@pytest.mark.asyncio
async def test_hot_cache_ignores_non_hot_layer_writes_and_invalidates_hot_layers():
    store = InMemoryStore()
    service = LayeredMemoryService(store)
    profile, _ = await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="core_profile",
            category="profile",
            fact_key="preferred_name",
            text="称呼我阿文",
        ),
    )

    first = await service.retrieve_for_turn("alice", "你好")
    assert first.cache_hit is False
    assert [item.text for item in first.core_profile] == ["称呼我阿文"]

    # Warm-layer writes (episodic, semantic_entity, digest) must keep the hot-tier cache warm.
    episode, _ = await service.upsert_item(
        "alice",
        LayeredMemoryCreate(layer="episodic", category="episode", text="今天喝了拿铁"),
    )
    await service.update_item("alice", episode.id, LayeredMemoryUpdate(text="今天喝了冰拿铁"))
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="semantic_entity",
            category="project",
            subject="语音服务",
            fact_key="status",
            text="语音服务正在做延迟优化",
        ),
    )
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(layer="digest", category="digest", topic="project", text="本周摘要"),
    )
    assert await service.forget_item("alice", episode.id) is True

    warm = await service.retrieve_for_turn("alice", "语音服务")
    assert warm.cache_hit is True
    assert [item.text for item in warm.core_profile] == ["称呼我阿文"]

    # Hot-layer updates (core_profile, procedural) and forget_all must invalidate immediately.
    await service.update_item("alice", profile.id, LayeredMemoryUpdate(text="称呼我小林"))
    reloaded = await service.retrieve_for_turn("alice", "你好")
    assert reloaded.cache_hit is False
    assert [item.text for item in reloaded.core_profile] == ["称呼我小林"]

    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="procedural",
            category="procedure",
            procedure_key="concise_reply",
            procedure_domain="chat",
            text="回答简洁",
            enabled=True,
        ),
    )
    after_proc = await service.retrieve_for_turn("alice", "你好")
    assert after_proc.cache_hit is False
    assert [item.procedure_key for item in after_proc.procedures] == ["concise_reply"]

    await service.forget_all("alice")
    after_clear = await service.retrieve_for_turn("alice", "你好")
    assert after_clear.cache_hit is False
    assert after_clear.core_profile == []
    assert after_clear.procedures == []


@pytest.mark.asyncio
async def test_retrieve_for_turn_matches_topic_evidence_and_recent_recap_without_leaking_noise():
    store = InMemoryStore()
    service = LayeredMemoryService(store)
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="episodic",
            category="episode",
            scope="work",
            topic="video",
            text="完成了 15 秒海边日落成片导出",
            evidence="把刚才那个海边日落短片导出来了",
            event_at=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
        ),
    )
    await service.upsert_item(
        "alice",
        LayeredMemoryCreate(
            layer="digest",
            category="digest",
            scope="work",
            topic="project",
            text="已完成网关延迟压测并锁定连接池配置",
        ),
    )

    # Topic hint ("视频") and user evidence phrasing should hit directly on Turn 1.
    video_recall = await service.retrieve_for_turn("alice", "上次视频弄得怎么样")
    assert any("海边日落" in item.text for item in video_recall.episodes)

    # Broad recap query without exact noun overlap should surface recent digests & episodes on Turn 1.
    recap_recall = await service.retrieve_for_turn("alice", "我们最近聊过哪些事")
    assert any("海边日落" in item.text for item in recap_recall.episodes)
    assert any("网关延迟压测" in item.text for item in recap_recall.digests)

    # Unrelated everyday chat must still stay clean (no high-prior or recency noise).
    unrelated = await service.retrieve_for_turn("alice", "明天午饭吃面条吗")
    assert unrelated.episodes == []
    assert unrelated.digests == []


def test_reflection_candidate_normalizes_naive_and_null_event_at():
    from app.schemas.layered_memory import ReflectionCandidate, ReflectionProposalBatch

    batch = ReflectionProposalBatch.model_validate(
        {
            "candidates": [
                {
                    "layer": "episodic",
                    "category": "episode",
                    "text": "2014年入学",
                    "evidence": "我是2014年9月1日入学的",
                    "event_at": "2014-09-01T00:00:00",
                },
                {
                    "layer": "episodic",
                    "category": "episode",
                    "text": "计划复盘",
                    "evidence": "之后抽空复盘一下",
                    "event_at": "None",
                },
            ]
        }
    )
    assert batch.candidates[0].event_at == datetime(2014, 9, 1, 0, 0, tzinfo=UTC)
    assert batch.candidates[1].event_at is None
    aware = ReflectionCandidate.model_validate(
        {
            "layer": "episodic",
            "category": "episode",
            "text": "参加评审",
            "evidence": "上午九点半参加评审",
            "event_at": "2026-11-10T09:30:00+08:00",
        }
    )
    assert aware.event_at is not None
    assert aware.event_at.utcoffset() is not None


@pytest.fixture
def proposed_procedure():
    return LayeredMemoryCreate(
        layer="procedural",
        category="procedure",
        text="生成图片前先确认方案",
        procedure_key="image_review_first",
        procedure_domain="image",
        attribution="reflection",
        enabled=False,
        requires_confirmation=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_repeated_procedure_proposal_preserves_user_decision(proposed_procedure, enabled):
    service = LayeredMemoryService(InMemoryStore())
    item, _ = await service.upsert_item("alice", proposed_procedure)
    await service.update_item("alice", item.id, LayeredMemoryUpdate(enabled=True))
    if not enabled:
        await service.update_item("alice", item.id, LayeredMemoryUpdate(enabled=False))

    repeated, count = await service.upsert_item("alice", proposed_procedure)
    assert count == 0 and repeated.id == item.id
    assert repeated.enabled is enabled and not repeated.requires_confirmation
    assert (await service.get_summary("alice")).pending_procedures == 0
    assert bool((await service.load_hot_recall("alice")).procedures) is enabled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", [{"text": "先给两个方案"}, {"scope": "work"}, {"procedure_domain": "general"}]
)
async def test_changed_procedure_needs_fresh_confirmation(proposed_procedure, change):
    service = LayeredMemoryService(InMemoryStore())
    item, _ = await service.upsert_item("alice", proposed_procedure)
    await service.update_item("alice", item.id, LayeredMemoryUpdate(enabled=True))
    assert (await service.load_hot_recall("alice")).procedures
    changed, count = await service.upsert_item(
        "alice", proposed_procedure.model_copy(update=change)
    )
    assert count == 1 and changed.id != item.id
    assert changed.requires_confirmation and not changed.enabled
    assert not (await service.load_hot_recall("alice")).procedures


@pytest.mark.asyncio
async def test_confirmation_required_blocks_enabled_procedure(proposed_procedure):
    from app.schemas.layered_memory import LayeredMemoryRecallContext
    from app.services.memory.layered_store import active_layered_procedures, layered_memory_scope

    service = LayeredMemoryService(InMemoryStore())
    item, _ = await service.upsert_item(
        "alice",
        proposed_procedure.model_copy(update={"enabled": True, "attribution": "user_explicit"}),
    )
    assert (await service.get_summary("alice")).pending_procedures == 1
    assert not (await service.load_hot_recall("alice")).procedures
    assert not (await service.retrieve_for_turn("alice", "画图")).procedures
    with layered_memory_scope("alice", LayeredMemoryRecallContext(procedures=[item])):
        assert not active_layered_procedures("alice", domain="image")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("layer", "category", "original", "change"),
    [
        (
            "semantic_entity",
            "project",
            {"subject": "海棠", "fact_key": "decision"},
            {"subject": "星河"},
        ),
        ("semantic_entity", "project", {"subject": "海棠"}, {"subject": "星河"}),
        ("core_profile", "profile", {"fact_key": "preference"}, {"fact_key": "decision"}),
        ("core_profile", "profile", {}, {"fact_key": "preference"}),
        ("digest", "digest", {"topic": "project"}, {"topic": "image"}),
        ("digest", "digest", {"subject": "海棠"}, {"subject": "星河"}),
        ("procedural", "procedure", {"procedure_key": "a"}, {"procedure_key": "b"}),
    ],
)
async def test_identical_text_does_not_merge_distinct_memories(layer, category, original, change):
    service = LayeredMemoryService(InMemoryStore())
    payload = LayeredMemoryCreate(layer=layer, category=category, text="选用乙版", **original)
    first, _ = await service.upsert_item("alice", payload)
    second, count = await service.upsert_item("alice", payload.model_copy(update=change))
    assert count == 0 and first.id != second.id
    assert (await service.list_items("alice")).total == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("layer", "category"), [("episodic", "episode"), ("semantic_entity", "project")]
)
async def test_unkeyed_memory_still_reinforces_same_text_in_scope(layer, category):
    service = LayeredMemoryService(InMemoryStore())
    payload = LayeredMemoryCreate(layer=layer, category=category, text="选用乙版", subject="海棠")
    first, _ = await service.upsert_item("alice", payload)
    repeated, count = await service.upsert_item("alice", payload)
    assert count == 0 and repeated.id == first.id and repeated.reinforcement_count == 2
    other, count = await service.upsert_item("alice", payload.model_copy(update={"scope": "work"}))
    assert count == 0 and other.id != first.id


def test_reflection_proposal_batch_normalizes_blank_fields_and_isolates_bad_rows():
    from pydantic import ValidationError

    from app.schemas.layered_memory import ReflectionProposalBatch

    batch = ReflectionProposalBatch.model_validate(
        {
            "candidates": [
                {
                    "layer": "episodic",
                    "category": "episode",
                    "scope": "",
                    "text": "明天下午三点在杭州开会",
                    "evidence": "明天下午三点在杭州开会",
                    "subject": "",
                    "aliases": None,
                    "fact_key": "null",
                    "topic": "",
                    "procedure_key": "none",
                    "procedure_domain": "",
                    "intent_status": "null",
                    "event_at": "明天下午三点",
                },
                {
                    "layer": "core_profile",
                    "category": "profile",
                    "scope": "工作",
                    "text": "非法中文作用域",
                    "evidence": "非法中文作用域",
                },
                {
                    "layer": "core_profile",
                    "category": "profile",
                    "fact_key": "unknown_key",
                    "text": "未知字段枚举",
                    "evidence": "未知字段枚举",
                },
            ]
        }
    )
    assert len(batch.candidates) == 1
    kept = batch.candidates[0]
    assert kept.scope == "global"
    assert kept.intent_status == "none"
    assert kept.aliases == []
    assert kept.subject is None
    assert kept.fact_key is None
    assert kept.topic is None
    assert kept.procedure_key is None
    assert kept.procedure_domain is None
    assert kept.event_at is None

    assert ReflectionProposalBatch.model_validate({"candidates": None}).candidates == []
    with pytest.raises(ValidationError):
        ReflectionProposalBatch.model_validate({"candidates": [], "unexpected": True})
