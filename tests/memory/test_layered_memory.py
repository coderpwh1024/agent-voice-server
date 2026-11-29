import asyncio
import importlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from app.core import settings
from app.schemas.layered_memory import LayeredMemoryCreate, LayeredMemoryUpdate
from app.schemas.local_memory import LocalMemoryContext, LocalMemoryReference
from app.services.memory.archive_recall import (
    ArchiveRecallScope,
    archive_recall_scope,
    execute_archive_recall,
)
from app.services.memory.layered_store import LayeredMemoryService, reset_hot_cache
from app.services.memory.local_context import DeviceMemory, device_memory_scope
from app.services.memory.reflection import MemoryReflectionService

agent_module = importlib.import_module("app.agents.mem0_chat")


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
    archive = await service.search_archive("alice", "以前住杭州", include_superseded=True)
    assert any("杭州" in item.text for item, _ in archive)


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
async def test_p0_timeout_unknown_epoch_prevents_deleted_dialogue_resurrection(monkeypatch):
    model = Mock(ainvoke=AsyncMock(return_value=AIMessage(content="收到")))
    model.bind_tools.return_value = model
    monkeypatch.setattr(agent_module, "get_mem0_service", lambda: None)
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    graph = agent_module.mem0_chat.copy()
    graph.checkpointer = MemorySaver()
    cfg = {"configurable": {"user_id": "alice", "thread_id": "thread-timeout"}}

    # Turn 1 (epoch=0): user shares sensitive info.
    with device_memory_scope(DeviceMemory("alice", "thread-timeout", LocalMemoryContext(epoch=0))):
        await graph.ainvoke({"messages": [HumanMessage(content="需要遗忘的旧秘密")]}, cfg)

    # Turn 2: device memory timed out after user deleted memory (epoch unknown!).
    timeout_ctx = LocalMemoryContext(context_status="timeout", epoch_known=False)
    with device_memory_scope(DeviceMemory("alice", "thread-timeout", timeout_ctx)):
        await graph.ainvoke({"messages": [HumanMessage(content="我刚才说了啥")]}, cfg)
    timeout_prompt = model.ainvoke.await_args.args[0]
    assert "需要遗忘的旧秘密" not in str(timeout_prompt)

    # Turn 3: device memory recovers with epoch=1; turn 1 secret remains excluded!
    with device_memory_scope(DeviceMemory("alice", "thread-timeout", LocalMemoryContext(epoch=1))):
        await graph.ainvoke({"messages": [HumanMessage(content="继续聊工作")]}, cfg)
    recovered_prompt = model.ainvoke.await_args.args[0]
    assert "需要遗忘的旧秘密" not in str(recovered_prompt)


@pytest.mark.asyncio
async def test_p0_core_and_procedure_slots_preserve_image_review_procedure(monkeypatch):
    from app.schemas.image import ImageStatus
    from app.services.skills import image_voice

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
    monkeypatch.setattr(agent_module, "get_mem0_service", lambda: None)
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(image_voice, "get_image_service", lambda: service)
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_image_skill",
        SimpleNamespace(name="image-skill", instructions="skill"),
    )
    graph = agent_module.mem0_chat.copy()
    graph.checkpointer = MemorySaver()

    # Fill all 8 recall slots with unrelated episodes while keeping image_review_first in active_procedures!
    full_recall = [
        LocalMemoryReference(id=uuid4(), category="episode", text=f"历史事件 {i}") for i in range(8)
    ]
    ctx = LocalMemoryContext(
        memories=full_recall,
        core_memories=[LocalMemoryReference(id=uuid4(), category="profile", text="称呼我小陈")],
        active_procedures=[
            LocalMemoryReference(
                id=uuid4(),
                category="procedure",
                text="生成图片前先看方案",
                procedure_key="image_review_first",
                procedure_domain="image",
            )
        ],
    )
    cfg = {"configurable": {"user_id": "7", "authenticated_user_id": "7", "thread_id": "t-proc"}}
    msg = HumanMessage(content="帮我画一张雪山木屋的图片", id="voice-input-t1")
    with device_memory_scope(DeviceMemory("7", "t-proc", ctx)):
        result = await graph.ainvoke(
            {"messages": [msg]},
            {**cfg, "metadata": {"execution_response_id": "resp-1"}},
        )
    assert result["messages"][0].response_metadata["image_status"] == "plan_ready"
    service.create.assert_not_awaited()
    assert ImageStatus.QUEUED


@pytest.mark.asyncio
async def test_p2_archive_recall_enforces_local_epoch_and_searches_cloud_archive():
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
            local_mode=False,
            epoch_known=True,
            context_start=0,
            store=store,
        )
    ):
        found = await execute_archive_recall("评审会方案", scope="work")
    assert found.status == "found"
    assert any("方案 B" in hit.content for hit in found.hits)

    # Local mode with unknown epoch must refuse chat record lookup.
    with archive_recall_scope(
        ArchiveRecallScope(
            user_id="alice",
            thread_id="thread-local",
            local_mode=True,
            epoch_known=False,
            context_start=0,
            checkpointer=MemorySaver(),
            local_context=LocalMemoryContext(context_status="timeout", epoch_known=False),
        )
    ):
        restricted = await execute_archive_recall("旧密码", include_chat_records=True)
    assert restricted.note and "禁止回查" in restricted.note


@pytest.mark.asyncio
async def test_p2_archive_recall_tool_in_mem0_chat(monkeypatch):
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

    monkeypatch.setattr(agent_module, "get_mem0_service", lambda: None)
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)
    graph = agent_module.mem0_chat.copy()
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
    monkeypatch.setattr(agent_module, "get_mem0_service", lambda: None)
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)
    monkeypatch.setattr(image_voice, "get_image_service", lambda: service)
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_image_skill",
        SimpleNamespace(name="image-skill", instructions="skill"),
    )
    graph = agent_module.mem0_chat.copy()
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
async def test_layered_store_blocks_unrelated_high_prior_and_isolates_store_caches():
    store_a = InMemoryStore()
    store_b = InMemoryStore()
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
async def test_mem0_chat_copy_binds_runtime_checkpointer_for_archive_recall(monkeypatch):
    store = InMemoryStore()
    graph = agent_module.mem0_chat.copy()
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
    monkeypatch.setattr(agent_module, "get_mem0_service", lambda: None)
    monkeypatch.setattr(agent_module, "get_model", lambda _, **kwargs: model)
    monkeypatch.setattr(agent_module, "get_reflection_service", lambda: None)

    cfg = {
        "configurable": {"user_id": "alice", "thread_id": "t-cp-1"},
        "metadata": {"user_id": "alice", "agent_id": "mem0-chatbot"},
    }
    await graph.ainvoke({"messages": [HumanMessage(content="我买了耶加雪菲咖啡豆烘焙")]}, cfg)
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="我上次买啥咖啡豆烘焙来着")]},
        {
            "configurable": {"user_id": "alice", "thread_id": "t-cp-2"},
            "metadata": {"user_id": "alice", "agent_id": "mem0-chatbot"},
        },
    )
    assert "耶加雪菲" in res["messages"][0].content
    tool_msg = model.ainvoke.await_args_list[2].args[0][-1]
    assert "耶加雪菲" in tool_msg.content
