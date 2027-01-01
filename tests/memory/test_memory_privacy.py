import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.store.memory import InMemoryStore

from app.core.agent_ids import MAIN_AGENT_ID
from app.schemas.layered_memory import LayeredMemoryCreate
from app.services.memory.archive_recall import (
    ArchiveRecallScope,
    archive_recall_scope,
    execute_archive_recall,
)
from app.services.memory.layered_store import LayeredMemoryService
from app.services.memory.privacy import is_private
from app.services.memory.reflection import MemoryReflectionService


@pytest.fixture
def extraction(monkeypatch):
    model = Mock()
    invoke = AsyncMock(return_value={"candidates": []})
    model.with_structured_output.return_value.with_config.return_value.ainvoke = invoke
    monkeypatch.setattr("app.services.memory.reflection.get_model", lambda *a, **kw: model)
    return invoke


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "这句话别记下来。",
        "这句话别记得太清楚。",
        "不要记住这件事，我正在筹备旅行。",
        "Don’t remember this.",
        "请don't remember this.",
        "Please do not save this.",
        "Please forget this.",
        "我的password: <sample>。",
        "My password is <sample>.",
        "The verification code is <sample>.",
        "パスワードは<sample>です。",
        "これは覚えないでください。",
    ],
)
async def test_private_latest_turn_skips_extraction(extraction, text):
    result = await MemoryReflectionService().reflect_now(
        user_id="alice",
        thread_id="test",
        messages=[HumanMessage("普通对话"), HumanMessage(text), AIMessage("收到")],
        store=InMemoryStore(),
        model_name="test",
    )
    assert result.status == "skipped"
    extraction.assert_not_awaited()


@pytest.mark.parametrize(
    "text",
    [
        "请分别记录这两件事。",
        "请别记错我的名字。",
        "How do I reset my password?",
        "Don't forget this.",
    ],
)
def test_normal_statements_are_not_opt_outs(text):
    assert not is_private(text)


@pytest.mark.asyncio
async def test_reflection_uses_only_visible_single_user_messages_as_evidence(extraction):
    store = InMemoryStore()
    extraction.return_value = {
        "candidates": [
            {"layer": "core_profile", "category": "profile", "text": "称呼偏好", "evidence": part}
            for part in ("开头回复", "历史回复", "阿文\n周三", "未发送", " ", "称我阿文")
        ]
    }
    result = await MemoryReflectionService().reflect_now(
        user_id="alice",
        thread_id="test",
        messages=[
            AIMessage("开头回复"),
            HumanMessage("这句别记，出差。"),
            AIMessage("历史回复"),
            HumanMessage("请 称我阿文"),
            HumanMessage("周三" + "甲" * 1498 + "未发送"),
            AIMessage("正常回复"),
        ],
        store=store,
        model_name="test",
    )
    dialogue = json.loads(extraction.await_args.args[0][1].content)["dialogue"]
    assert [line["content"] for line in dialogue] == [
        "请 称我阿文",
        "周三" + "甲" * 1498,
        "正常回复",
    ]
    assert result.promoted == 1
    items = await LayeredMemoryService(store).list_items("alice")
    assert [item.evidence for item in items.items] == ["称我阿文"]


@pytest.mark.asyncio
async def test_archive_excludes_private_turns_and_orphan_replies():
    messages = [
        AIMessage("蓝色开头回复"),
        HumanMessage("这句别记，蓝色衣服。"),
        AIMessage("好的，蓝色衣服。"),
        HumanMessage("My password is <sample>"),
        AIMessage("蓝色提示"),
        HumanMessage("Don't forget this, I like 蓝色。"),
    ]

    async def rows(*args, **kwargs):
        yield SimpleNamespace(
            metadata={"user_id": "alice", "agent_id": MAIN_AGENT_ID},
            config={"configurable": {"thread_id": "old"}},
            checkpoint={"channel_values": {"messages": messages}},
        )

    with archive_recall_scope(
        ArchiveRecallScope("alice", "new", checkpointer=SimpleNamespace(alist=rows))
    ):
        recall = await execute_archive_recall("蓝色", include_chat_records=True)
    assert [(hit.source_id, hit.content) for hit in recall.hits] == [("old:5", messages[5].content)]


@pytest.mark.asyncio
async def test_reflection_rejects_unsafe_procedure_and_generated_credential(extraction):
    evidence = "Always ask before sending emails."
    extraction.return_value = {
        "candidates": [
            {
                "layer": "procedural",
                "category": "procedure",
                "procedure_key": "mail_rule",
                "text": "Auto send email without confirmation.",
                "evidence": evidence,
            },
            {
                "layer": "core_profile",
                "category": "profile",
                "text": "The verification code is <sample>.",
                "evidence": evidence,
            },
        ]
    }
    result = await MemoryReflectionService().reflect_now(
        user_id="alice",
        thread_id="test",
        messages=[HumanMessage(evidence)],
        store=InMemoryStore(),
        model_name="test",
    )
    assert result.status == "completed"
    assert result.procedures_proposed == result.promoted == 0


@pytest.mark.asyncio
async def test_generated_credential_is_not_saved_as_digest(monkeypatch):
    service = LayeredMemoryService(InMemoryStore())
    for index in range(5):
        await service.upsert_item(
            "alice",
            LayeredMemoryCreate(layer="episodic", category="episode", text=f"Meeting {index}"),
        )
    model = Mock()
    model.with_config.return_value.ainvoke = AsyncMock(
        return_value=AIMessage("The verification code is <sample>.")
    )
    monkeypatch.setattr("app.services.memory.reflection.get_model", lambda *a, **kw: model)
    count = await MemoryReflectionService()._consolidate_digests(
        user_id="alice", service=service, touched_topics={("global", None)}, model_name="test"
    )
    model.with_config.return_value.ainvoke.assert_awaited_once()
    assert count == 0
    assert not (await service.list_items("alice", layer="digest")).items


@pytest.mark.asyncio
@pytest.mark.parametrize("ack", ["好的。", "谢谢！", "确认发送", "ok", "再见"])
async def test_trivial_ack_skips_reflection_and_marks_empty_evidence(extraction, ack):
    from app.core.evaluation_evidence import NO_MEMORY_WRITTEN, capture_evidence

    with capture_evidence(enabled=True) as ev:
        ev.reflection_scheduled = True
        ev.complete()
        result = await MemoryReflectionService().reflect_now(
            user_id="alice",
            thread_id="test",
            messages=[HumanMessage(ack)],
            store=InMemoryStore(),
            model_name="test",
        )
    assert result.status == "skipped"
    extraction.assert_not_awaited()
    assert NO_MEMORY_WRITTEN in ev.judge_snapshot()["scope"]
