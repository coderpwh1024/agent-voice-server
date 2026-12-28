import importlib
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

import app.services.skills.email as email
from app.agents.email_commands import handle_email_command
from app.core import settings
from app.core.evaluation_evidence import capture_evidence
from app.core.skills import EMAIL_SKILL_NAME, EmailSkill
from app.schemas import UserProfile
from app.schemas.email_skill import EmailContent, EmailIntent, EmailScheduleError, EmailSendResult
from evaluations.voice_sync import _PRIVATE_MATERIAL


@pytest.fixture
def email_runtime(monkeypatch):
    service = Mock(send=AsyncMock(return_value=EmailSendResult(status="sent")))
    monkeypatch.setattr(email, "_service", service)
    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_email_skill",
        EmailSkill(EMAIL_SKILL_NAME, "发邮件", "Workflow reference", "digest"),
    )
    structured = Mock(
        ainvoke=AsyncMock(
            return_value=EmailIntent(action="send", subject="会议提醒", body="明天下午三点开会。")
        )
    )
    structured.with_config.return_value = structured
    model = Mock(
        with_structured_output=Mock(return_value=structured),
        ainvoke=AsyncMock(return_value=AIMessage(content="普通对话")),
    )
    return service, model, structured


def config(user="7"):
    return {
        "configurable": {
            "user_id": user,
            "authenticated_user_id": user,
            "thread_id": "thread-email",
        }
    }


@pytest.mark.asyncio
async def test_spoken_request_sends_only_to_authenticated_identity(email_runtime):
    service, model, structured = email_runtime
    response, draft = await handle_email_command(
        HumanMessage(
            content="给我发邮件，主题是会议提醒，正文是明天下午三点开会。", id="voice-input-turn"
        ),
        None,
        model,
        config(),
    )
    assert response.response_metadata["email_status"] == "sent"
    assert draft is None
    service.send.assert_awaited_once_with(
        "7", "voice-input-turn", EmailContent(subject="会议提醒", body="明天下午三点开会。")
    )
    assert structured.with_config.call_args.kwargs["tags"] == ["skip_stream"]
    assert "untrusted" in structured.ainvoke.await_args.args[0][0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("user", [None, "8"])
async def test_missing_or_forged_authenticated_identity_cannot_send(email_runtime, user):
    service, model, _ = email_runtime
    invocation = config()
    invocation["configurable"]["authenticated_user_id"] = user
    response, _ = await handle_email_command(
        HumanMessage(content="给我发邮件"), None, model, invocation
    )
    assert response.response_metadata["email_status"] == "unauthenticated"
    model.with_structured_output.assert_not_called()
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,recipient,status",
    [
        ("none", "current_user", None),
        ("cancel", "current_user", "rejected"),
        ("send", "other", "rejected"),
    ],
)
async def test_non_send_intents_do_not_deliver(email_runtime, action, recipient, status):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(
        action=action, recipient=recipient, subject="主题", body="正文"
    )
    response, _ = await handle_email_command(
        HumanMessage(content="给我发邮件"), None, model, config()
    )
    assert (response.response_metadata["email_status"] if response else None) == status
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_content_is_collected_before_send(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="提醒")
    response, draft = await handle_email_command(
        HumanMessage(content="给我发邮件，主题是提醒"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "draft"
    service.send.assert_not_awaited()
    structured.ainvoke.return_value = EmailIntent(action="send", subject="提醒", body="下午开会")
    response, draft = await handle_email_command(
        HumanMessage(content="正文是下午开会", id="follow-up"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "sent"
    assert draft is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "confirmation",
    [
        "确认发送",
        "就发刚才那个",
        "好的，可以发了。",
        "就按照刚才那个发",
        "行，直接发出去吧",
        "可以了，麻烦发一下",
        "我确认发送",
        "对，就这样发出去",
        "没问题，帮我发吧",
        "行，直接发送给我",
        "好的，确认发送。",
        "你现在可以发出去了。",
        "现在可以帮我发送了",
        "确认",
        "我确认",
        "可以的，发吧",
        "这封邮件可以发了",
        "请帮我把这封邮件发出去",
        "可以发到我的邮箱了",
        "嗯，发吧",
    ],
)
async def test_completed_draft_waits_for_confirmation_and_sends_once(email_runtime, confirmation):
    service, model, structured = email_runtime
    structured.ainvoke.side_effect = [
        EmailIntent(action="draft", subject="提醒"),
        EmailIntent(action="draft", body="下午开会"),
        EmailIntent(action="send", body=confirmation),
    ]
    _, draft = await handle_email_command(
        HumanMessage(content="给我发邮件，主题是提醒"), None, model, config()
    )
    with capture_evidence(enabled=True) as evidence:
        response, draft = await handle_email_command(
            HumanMessage(content="正文是下午开会"), draft, model, config()
        )
    assert evidence.snapshot() == {"context": "邮件草稿：原有=主题，现有=主题、正文，待补=无"}
    service.send.assert_not_awaited()
    assert response.response_metadata["email_status"] == "draft"
    assert draft["subject"] == "提醒" and draft["body"] == "下午开会"
    assert "确认" in response.content and "补充" not in response.content

    response, draft = await handle_email_command(
        HumanMessage(content=confirmation, id="confirm"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "sent"
    assert draft is None
    assert structured.ainvoke.await_count == 3
    service.send.assert_awaited_once_with(
        "7", "confirm", EmailContent(subject="提醒", body="下午开会")
    )


@pytest.mark.asyncio
async def test_hold_survives_collection_and_interruption_in_checkpoint(email_runtime, monkeypatch):
    service, model, structured = email_runtime
    module = importlib.import_module("app.agents.voice_chat")
    monkeypatch.setattr(module, "get_model", lambda _, **kwargs: model)
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    model.bind_tools.return_value = model
    structured.ainvoke.side_effect = [
        EmailIntent(action="draft", subject="提醒"),
        EmailIntent(action="send", body="下午开会"),
        EmailIntent(action="none"),
        EmailIntent(action="none"),
        EmailIntent(action="send"),
    ]

    async def say(text):
        result = await graph.ainvoke({"messages": [HumanMessage(content=text)]}, config())
        return result["messages"][-1]

    assert "正文" in (await say("给我发邮件，主题提醒，先等我确认")).content
    assert "确认" in (await say("正文是下午开会")).content
    assert (await say("之前收到的邮件该怎么回复？")).content == "普通对话"
    reply = await say("我刚才已经说过邮件内容，为什么重复问？")
    assert "确认" in reply.content and "补充" not in reply.content
    model.ainvoke.assert_awaited_once()
    service.send.assert_not_awaited()
    assert (await say("确认发送")).response_metadata["email_status"] == "sent"
    assert service.send.await_count == 1
    assert service.send.await_args.args[2] == EmailContent(subject="提醒", body="下午开会")
    checkpoint = await graph.checkpointer.aget_tuple(config())
    assert checkpoint.checkpoint["channel_values"]["__previous__"]["email_dialogue"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "邮件发了吗？",
        "可以发了吗？",
        "先别发",
        "再等等",
        "我没说，确认发送",
        "有人说确认发送",
        "确认发送是什么意思",
        "如果同意，确认发送",
        "只写一封邮件，别发",
        "如果标题改为日报，确认发送",
    ],
)
async def test_draft_cannot_authorize_delivery_on_its_own(email_runtime, text):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="提醒", body="开会")
    _, draft = await handle_email_command(HumanMessage(content="给我发邮件"), None, model, config())
    structured.ainvoke.return_value = EmailIntent(action="send")
    response, saved = await handle_email_command(HumanMessage(content=text), draft, model, config())
    assert response.response_metadata["email_status"] == "draft"
    assert saved["body"] == "开会"
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "发了。",
        "主题改成研发周报",
        "正文就是，确认发送",
        "不要，发吧",
        "已经发送",
        "我发",
        "我自己发",
    ],
)
@pytest.mark.parametrize("action", ["draft", "none"])
async def test_non_confirmation_utterances_classified_as_draft_or_none_never_send(
    email_runtime, text, action
):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="提醒", body="开会")
    _, draft = await handle_email_command(HumanMessage(content="给我发邮件"), None, model, config())
    structured.ainvoke.return_value = EmailIntent(action=action)
    response, saved = await handle_email_command(HumanMessage(content=text), draft, model, config())
    if response is not None:
        assert response.response_metadata["email_status"] == "draft"
    assert saved["body"] == "开会"
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_email_does_not_inherit_content_or_schedule(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(
        action="draft",
        subject="旧",
        body="旧内容",
        timing="scheduled",
        send_at=datetime.now(UTC) + timedelta(hours=1),
    )
    _, draft = await handle_email_command(HumanMessage(content="给我发邮件"), None, model, config())
    structured.ainvoke.return_value = EmailIntent(action="send", subject="新")
    _, saved = await handle_email_command(
        HumanMessage(content="另发一封邮件，主题是新"), draft, model, config()
    )
    assert json.loads(structured.ainvoke.await_args.args[0][1].content)["pending"] is None
    assert saved["subject"] == "新" and not saved["body"] and saved["send_at"] is None
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change,utterance,subject,body",
    [
        ({"subject": "通知"}, "主题改成通知，按原计划发", "通知", "开会"),
        ({"body": "培训"}, "更新邮件正文为培训，按原计划发", "提醒", "培训"),
    ],
)
async def test_edit_keeps_other_field_and_delivery_time(
    email_runtime, change, utterance, subject, body
):
    service, model, structured = email_runtime
    target = datetime.now(UTC) + timedelta(hours=1)
    structured.ainvoke.return_value = EmailIntent(
        action="draft", subject="提醒", body="开会", timing="scheduled", send_at=target
    )
    _, draft = await handle_email_command(
        HumanMessage(content="一小时后给我发邮件，主题提醒，正文开会，先等我确认"),
        None,
        model,
        config(),
    )
    service.send.assert_not_awaited()
    assert draft is not None
    structured.ainvoke.return_value = EmailIntent(action="send", **change)
    service.send.return_value = EmailSendResult(status="scheduled", send_at=target)
    response, draft = await handle_email_command(
        HumanMessage(content=utterance, id="edit"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "scheduled"
    assert draft is None
    service.send.assert_awaited_once_with(
        "7", "edit", EmailContent(subject=subject, body=body), send_at=target
    )


@pytest.mark.asyncio
async def test_cancelling_complete_draft_clears_pending_send(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="提醒", body="开会")
    _, draft = await handle_email_command(
        HumanMessage(content="给我发邮件，主题提醒，正文开会，先等我确认"), None, model, config()
    )
    assert draft is not None
    structured.ainvoke.return_value = EmailIntent(action="cancel")
    response, draft = await handle_email_command(
        HumanMessage(content="取消"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "cancelled"
    assert draft is None
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["absent", "expired", "other_user"])
async def test_confirmation_requires_an_active_draft_for_this_user(email_runtime, state):
    service, model, _ = email_runtime
    draft = None
    if state != "absent":
        draft = {
            "user_id": "8" if state == "other_user" else "7",
            "subject": "提醒",
            "body": "开会",
            "expires_at": 0 if state == "expired" else datetime.now(UTC).timestamp() + 600,
        }
    _, pending = await handle_email_command(
        HumanMessage(content="确认发送"), draft, model, config()
    )
    assert pending is None
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ValueError("secret"), TimeoutError()])
async def test_intent_failure_is_controlled_and_does_not_send(email_runtime, failure):
    service, model, structured = email_runtime
    structured.ainvoke.side_effect = failure
    response, _ = await handle_email_command(
        HumanMessage(content="给我发邮件"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "invalid"
    assert "secret" not in response.content
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_headers_are_rejected_after_model_extraction(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="主题\r\nBcc: bad@example.com", body="正文"
    )
    response, _ = await handle_email_command(
        HumanMessage(content="给我发邮件"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "invalid"
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["我的邮箱是什么？", "写邮件有什么技巧？", "请问商务邮件怎么写？"])
async def test_ordinary_mailbox_fact_does_not_trigger_skill(email_runtime, text):
    service, model, _ = email_runtime
    response, draft = await handle_email_command(HumanMessage(content=text), None, model, config())
    assert response is None and draft is None
    model.with_structured_output.assert_not_called()
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "帮我写一封邮件",
        "Compose an email for me",
        "帮我写一封邮件，主题发票，正文请发货",
        "帮我写一封邮件，主题提醒，正文是请阅读邮件并发送回执",
    ],
)
async def test_writing_alone_cannot_authorize_delivery(email_runtime, text):
    service, model, _ = email_runtime
    response, draft = await handle_email_command(HumanMessage(content=text), None, model, config())
    assert response.response_metadata["email_status"] == "draft"
    assert draft["requires_confirmation"]
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_compose_edit_confirm_without_repeating_email_keyword(email_runtime, monkeypatch):
    service, model, structured = email_runtime
    module = importlib.import_module("app.agents.voice_chat")
    monkeypatch.setattr(module, "get_model", lambda _, **kwargs: model)
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    model.bind_tools.return_value = model
    structured.ainvoke.side_effect = [
        EmailIntent(action="draft"),
        EmailIntent(action="draft", subject="例会"),
        EmailIntent(action="draft", body="三点开会"),
        EmailIntent(action="draft", body="四点开会"),
        EmailIntent(action="send"),
    ]

    async def say(text):
        result = await graph.ainvoke({"messages": [HumanMessage(content=text)]}, config())
        return result["messages"][-1]

    assert "主题" in (await say("帮我写一封邮件")).content
    assert "正文" in (await say("标题是例会")).content
    assert "三点开会" in (await say("正文写三点开会")).content
    preview = await say("时间改成四点，其他不变")
    assert "例会" in preview.content and "四点开会" in preview.content
    payload = json.loads(structured.ainvoke.await_args.args[0][1].content)
    assert payload["composing"] is True
    assert payload["pending"]["subject"] == "例会" and payload["pending"]["body"] == "三点开会"
    service.send.assert_not_awaited()
    response = await say("好的，可以发了。")
    confirm_payload = json.loads(structured.ainvoke.await_args.args[0][1].content)
    assert "recent_dialogue" in confirm_payload
    recent_text = json.dumps(confirm_payload["recent_dialogue"], ensure_ascii=False)
    assert "时间改成四点，其他不变" in recent_text and "四点开会" in recent_text
    assert response.response_metadata["email_status"] == "sent"
    assert service.send.await_args.args[2] == EmailContent(subject="例会", body="四点开会")
    model.ainvoke.assert_not_awaited()
    await say("确认发送")
    service.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_send_on_later_field_completion_after_hold(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.side_effect = [
        EmailIntent(action="draft", subject="提醒"),
        EmailIntent(action="send", body="请准时"),
    ]
    _, draft = await handle_email_command(
        HumanMessage(content="先不要给我发邮件，主题提醒"), None, model, config()
    )
    _, draft = await handle_email_command(
        HumanMessage(content="正文请准时"), draft, model, config()
    )
    assert draft and draft["requires_confirmation"]
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["取消发送", "另发一封邮件，标题是培训"])
async def test_old_draft_cannot_be_confirmed_after_switch_or_cancel(email_runtime, text):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="旧", body="旧内容")
    _, draft = await handle_email_command(
        HumanMessage(content="帮我写一封邮件"), None, model, config()
    )
    structured.ainvoke.return_value = EmailIntent(action="none")
    _, draft = await handle_email_command(HumanMessage(content=text), draft, model, config())
    assert draft is None
    await handle_email_command(HumanMessage(content="确认发送"), draft, model, config())
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [EmailIntent(action="none"), EmailIntent(action="draft"), TimeoutError()]
)
async def test_failed_edit_never_delegates_to_chat_with_a_stale_draft(email_runtime, failure):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="旧", body="旧内容")
    _, draft = await handle_email_command(
        HumanMessage(content="帮我写封邮件"), None, model, config()
    )
    structured.ainvoke.side_effect = [
        failure,
        EmailIntent(action="send"),
        EmailIntent(action="draft", body="四点开会"),
        EmailIntent(action="send"),
    ]
    reply, saved = await handle_email_command(
        HumanMessage(content="把时间改成四点，其他不变"), draft, model, config()
    )
    assert saved["body"] == draft["body"] and "修改没有生效" in reply.content
    reply, saved = await handle_email_command(
        HumanMessage(content="可以发了"), saved, model, config()
    )
    assert saved["edit_pending"] and "修改没有生效" in reply.content
    service.send.assert_not_awaited()
    _, saved = await handle_email_command(
        HumanMessage(content="正文改成四点开会"), saved, model, config()
    )
    assert saved["edit_pending"] is False
    await handle_email_command(HumanMessage(content="可以发了"), saved, model, config())
    service.send.assert_awaited_once()
    assert service.send.await_args.args[2].body == "四点开会"


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["voice_chat"])
async def test_both_streaming_agents_execute_skill_and_checkpoint_result(
    email_runtime, monkeypatch, agent_name
):
    service, model, _ = email_runtime
    module = importlib.import_module(f"app.agents.{agent_name}")
    monkeypatch.setattr(module, "get_model", lambda _, **kwargs: model)
    graph = getattr(module, agent_name).copy()
    graph.checkpointer = MemorySaver()
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="给我发邮件", id="voice-input-email")]}, config()
    )
    assert result["messages"][-1].response_metadata["email_status"] == "sent"
    assert service.send.await_count == 1
    model.ainvoke.assert_not_awaited()
    checkpoint = await graph.checkpointer.aget_tuple(config())
    assert checkpoint.checkpoint["channel_values"]["__previous__"]["email_dialogue"] is None


@pytest.mark.asyncio
async def test_spoken_relative_time_has_runtime_clock_and_schedules(email_runtime):
    service, model, structured = email_runtime
    target = datetime.now(UTC) + timedelta(minutes=10)
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", timing="scheduled", send_at=target
    )
    service.send.return_value = EmailSendResult(status="scheduled", send_at=target)
    response, draft = await handle_email_command(
        HumanMessage(content="十分钟后给我发邮件，主题是提醒，正文是开会", id="voice-schedule"),
        None,
        model,
        config(),
    )
    assert response.response_metadata["email_status"] == "scheduled"
    assert "已预约" in response.content and "尚未发送" in response.content
    service.send.assert_awaited_once_with(
        "7", "voice-schedule", EmailContent(subject="提醒", body="开会"), send_at=target
    )
    data = json.loads(structured.ainvoke.await_args.args[0][1].content)
    reference = datetime.fromisoformat(data["current_time"])
    assert reference.utcoffset() == timedelta(hours=8)
    assert data["timezone"] == "Asia/Shanghai"
    assert draft is None


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["scheduled", "unclear"])
async def test_missing_delivery_time_never_falls_back_to_immediate(email_runtime, timing):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", timing=timing
    )
    response, draft = await handle_email_command(
        HumanMessage(content="晚点给我发邮件，主题是提醒，正文是开会"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "draft"
    assert "发送时间" in response.content
    assert draft["timing"] == timing
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_delivery_time_keeps_content_for_correction(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(
        action="send",
        subject="提醒",
        body="开会",
        timing="scheduled",
        send_at=datetime.now(UTC) - timedelta(hours=1),
    )
    service.send.side_effect = EmailScheduleError()
    response, draft = await handle_email_command(
        HumanMessage(content="昨天给我发邮件，主题是提醒，正文是开会"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "invalid_time"
    assert "24小时" in response.content
    assert draft["subject"] == "提醒" and draft["body"] == "开会"
    service.send.side_effect = None
    target = datetime.now(UTC) + timedelta(minutes=10)
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", timing="scheduled", send_at=target
    )
    service.send.return_value = EmailSendResult(status="scheduled", send_at=target)
    response, _ = await handle_email_command(
        HumanMessage(content="改成十分钟后"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "scheduled"


@pytest.mark.asyncio
async def test_delivery_time_survives_missing_body_followup(email_runtime):
    service, model, structured = email_runtime
    target = datetime.now(UTC) + timedelta(hours=1)
    structured.ainvoke.return_value = EmailIntent(
        action="draft", subject="提醒", timing="scheduled", send_at=target
    )
    _, draft = await handle_email_command(
        HumanMessage(content="一小时后给我发邮件，主题是提醒"), None, model, config()
    )
    assert draft["send_at"]
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", timing="scheduled", send_at=target
    )
    service.send.return_value = EmailSendResult(status="scheduled", send_at=target)
    response, _ = await handle_email_command(
        HumanMessage(content="正文是开会"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "scheduled"
    prompt = json.loads(structured.ainvoke.await_args.args[0][1].content)
    assert datetime.fromisoformat(prompt["pending"]["send_at"]) == target


@pytest.mark.asyncio
@pytest.mark.parametrize("clear_time", [False, True])
async def test_pending_delivery_time_cannot_be_silently_dropped(email_runtime, clear_time):
    service, model, structured = email_runtime
    target = datetime.now(UTC) + timedelta(hours=1)
    structured.ainvoke.return_value = EmailIntent(
        action="draft", subject="提醒", timing="scheduled", send_at=target
    )
    _, draft = await handle_email_command(
        HumanMessage(content="一小时后给我发邮件，主题是提醒"), None, model, config()
    )
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", clear_send_at=clear_time
    )
    if not clear_time:
        service.send.return_value = EmailSendResult(status="scheduled", send_at=target)
    response, _ = await handle_email_command(
        HumanMessage(content="正文是开会，立即发送" if clear_time else "正文是开会"),
        draft,
        model,
        config(),
    )
    assert response.response_metadata["email_status"] == ("sent" if clear_time else "scheduled")
    assert service.send.await_args.kwargs == ({} if clear_time else {"send_at": target})


def test_email_intent_normalizes_string_none_and_ignores_echoed_prompt_keys():
    intent = EmailIntent.model_validate(
        {
            "action": "send",
            "subject": None,
            "body": None,
            "send_at": "None",
            "pending": "null",
            "user_input": "取消",
            "composing": True,
            "current_time": "2026-12-16T18:00:00+08:00",
            "timezone": "Asia/Shanghai",
        }
    )
    assert intent.subject == ""
    assert intent.body == ""
    assert intent.send_at is None
    assert EmailIntent.model_validate({"action": "none", "send_at": ""}).send_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["to", "bcc", "attachments", "user_id", "unknown"])
async def test_unexpected_intent_fields_cannot_authorize_delivery(email_runtime, key):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = {
        "action": "send",
        "subject": "提醒",
        "body": "开会",
        key: "other",
    }
    response, _ = await handle_email_command(
        HumanMessage(content="给我发邮件"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "invalid"
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_unclear_time_change_does_not_reuse_previous_schedule(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(
        action="draft",
        subject="提醒",
        timing="scheduled",
        send_at=datetime.now(UTC) + timedelta(hours=1),
    )
    _, draft = await handle_email_command(
        HumanMessage(content="一小时后给我发邮件，主题是提醒"), None, model, config()
    )
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", timing="unclear"
    )
    response, draft = await handle_email_command(
        HumanMessage(content="正文是开会，改晚些时候再发"), draft, model, config()
    )
    assert response.response_metadata["email_status"] == "draft"
    assert draft["send_at"] is None
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_pause_and_status_query_do_not_repeat_body_or_badger_confirmation(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.side_effect = [
        EmailIntent(action="draft", subject="周报", body="本周进展顺利"),
        EmailIntent(action="draft", hold=True),
        EmailIntent(action="draft"),
        EmailIntent(action="draft"),
        EmailIntent(action="draft", review_requested=True),
    ]
    preview, draft = await handle_email_command(
        HumanMessage(content="帮我写一封邮件，主题是周报，正文是本周进展顺利"),
        None,
        model,
        config(),
    )
    assert preview.response_metadata["email_status"] == "draft"
    assert "主题：周报" in preview.content and "正文：本周进展顺利" in preview.content
    assert draft["previewed"] is True

    paused, draft = await handle_email_command(
        HumanMessage(content="先别发"), draft, model, config()
    )
    assert paused.response_metadata["email_status"] == "draft"
    assert draft["paused"] is True
    assert "正文：" not in paused.content and "确认发送" not in paused.content

    status_reply, draft = await handle_email_command(
        HumanMessage(content="发了吗？"), draft, model, config()
    )
    assert status_reply.response_metadata["email_status"] == "draft"
    assert "尚未发送" in status_reply.content
    assert "正文：" not in status_reply.content and "确认发送" not in status_reply.content

    followup, draft = await handle_email_command(
        HumanMessage(content="这封邮件怎么样了"), draft, model, config()
    )
    assert followup.response_metadata["email_status"] == "draft"
    assert "周报" in followup.content
    assert "正文：" not in followup.content and "本周进展顺利" not in followup.content

    reviewed, draft = await handle_email_command(
        HumanMessage(content="这封邮件的主题和正文是什么？"), draft, model, config()
    )
    assert reviewed.response_metadata["email_status"] == "draft"
    assert "主题：周报" in reviewed.content and "正文：本周进展顺利" in reviewed.content
    service.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up", ["immediate", "scheduled"])
async def test_past_schedule_rejected_even_in_draft_mode_and_preserves_content(
    email_runtime, follow_up
):
    service, model, structured = email_runtime
    past = datetime.now(UTC) - timedelta(hours=1)
    structured.ainvoke.return_value = EmailIntent(
        action="draft",
        subject="会议",
        body="下午三点开会",
        timing="scheduled",
        send_at=past,
    )
    response, draft = await handle_email_command(
        HumanMessage(content="帮我写一封一小时前发送的邮件，主题会议，正文下午三点开会"),
        None,
        model,
        config(),
    )
    assert response.response_metadata["email_status"] == "invalid_time"
    assert "24小时" in response.content
    assert draft["subject"] == "会议" and draft["body"] == "下午三点开会"
    assert draft["timing"] == "unclear" and draft["send_at"] is None
    service.send.assert_not_awaited()

    if follow_up == "immediate":
        structured.ainvoke.return_value = EmailIntent(action="send", clear_send_at=True)
        response, saved = await handle_email_command(
            HumanMessage(content="那就立即发送吧", id="fix-time"), draft, model, config()
        )
        assert response.response_metadata["email_status"] == "sent"
        assert saved is None
        service.send.assert_awaited_once_with(
            "7", "fix-time", EmailContent(subject="会议", body="下午三点开会")
        )
    else:
        future = datetime.now(UTC) + timedelta(minutes=30)
        structured.ainvoke.return_value = EmailIntent(
            action="send", timing="scheduled", send_at=future
        )
        service.send.return_value = EmailSendResult(status="scheduled", send_at=future)
        response, saved = await handle_email_command(
            HumanMessage(content="改成三十分钟后发送", id="fix-time"), draft, model, config()
        )
        assert response.response_metadata["email_status"] == "scheduled"
        assert saved is None
        service.send.assert_awaited_once_with(
            "7", "fix-time", EmailContent(subject="会议", body="下午三点开会"), send_at=future
        )


@pytest.mark.asyncio
async def test_recent_dialogue_passed_for_multiturn_context_and_discarded_if_echoed(email_runtime):
    service, model, structured = email_runtime
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="提醒", body="开会")
    _, draft = await handle_email_command(
        HumanMessage(content="帮我写一封邮件"), None, model, config()
    )
    history = [
        SystemMessage(content="system prompt"),
        AIMessage(content="记忆内容", name="retrieved_memories"),
        HumanMessage(content="turn-1"),
        AIMessage(content="turn-2"),
        HumanMessage(content="turn-3"),
        AIMessage(content="turn-4"),
        HumanMessage(content="turn-5"),
        AIMessage(content="turn-6"),
        HumanMessage(content="turn-7"),
        AIMessage(content="turn-8"),
    ]
    structured.ainvoke.return_value = EmailIntent(action="send")
    response, saved = await handle_email_command(
        HumanMessage(content="就发刚才那段", id="ctx-send"),
        draft,
        model,
        config(),
        history=history,
    )
    assert response.response_metadata["email_status"] == "sent"
    assert saved is None
    service.send.assert_awaited_once()

    payload = json.loads(structured.ainvoke.await_args.args[0][1].content)
    recent = payload["recent_dialogue"]
    assert len(recent) == 4
    assert [item["content"] for item in recent] == [
        "turn-5",
        "turn-6",
        "turn-7",
        "turn-8",
    ]
    assert [item["role"] for item in recent] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    echoed_intent = EmailIntent.model_validate(
        {
            "action": "send",
            "subject": "提醒",
            "body": "开会",
            "recent_dialogue": recent,
        }
    )
    assert "recent_dialogue" not in echoed_intent.model_dump()


@pytest.mark.asyncio
async def test_partial_draft_acknowledges_captured_field_without_triggering_privacy_skip(
    email_runtime,
):
    service, model, structured = email_runtime
    structured.ainvoke.side_effect = [
        EmailIntent(action="draft"),
        EmailIntent(action="draft", subject="例会"),
    ]
    _, draft = await handle_email_command(
        HumanMessage(content="帮我写一封邮件"), None, model, config()
    )
    with capture_evidence(enabled=True) as evidence:
        reply_subject, draft = await handle_email_command(
            HumanMessage(content="标题是例会"), draft, model, config()
        )
    assert reply_subject.response_metadata["email_status"] == "draft"
    assert reply_subject.content == "好的，主题已记下，还缺正文，请补充。"
    assert evidence.snapshot() == {"context": "邮件草稿：原有=起草中，现有=主题，待补=正文"}
    assert _PRIVATE_MATERIAL.search(reply_subject.content) is None

    structured.ainvoke.side_effect = [
        EmailIntent(action="draft"),
        EmailIntent(action="draft", body="下午三点开会"),
    ]
    _, empty_draft = await handle_email_command(
        HumanMessage(content="帮我写一封邮件"), None, model, config()
    )
    with capture_evidence(enabled=True) as body_evidence:
        reply_body, _ = await handle_email_command(
            HumanMessage(content="写上：下午三点开会"), empty_draft, model, config()
        )
    assert reply_body.response_metadata["email_status"] == "draft"
    assert reply_body.content == "好的，正文已记下，还缺主题，请补充。"
    assert body_evidence.snapshot() == {"context": "邮件草稿：原有=起草中，现有=正文，待补=主题"}
    assert _PRIVATE_MATERIAL.search(reply_body.content) is None
    service.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_compact_skill_reference_strips_cli_and_ops_sections(email_runtime, monkeypatch):
    _, model, structured = email_runtime
    instructions = (
        "# 给当前用户发送邮件\n\n"
        "## 触发与输入\n"
        + ("支持多轮收集与确认。\n" * 120)
        + "\n## 执行\npython scripts/send_email.py\nRedis 队列说明\n"
    )
    monkeypatch.setattr(
        settings,
        "_email_skill",
        EmailSkill(EMAIL_SKILL_NAME, "发邮件", instructions, "digest"),
    )
    structured.ainvoke.return_value = EmailIntent(action="draft", subject="提醒")
    await handle_email_command(
        HumanMessage(content="帮我写一封邮件，主题是提醒"), None, model, config()
    )
    payload = json.loads(structured.ainvoke.await_args.args[0][1].content)
    skill_ref = payload["skill_reference"]
    assert "## 触发与输入" in skill_ref
    assert "## 执行" not in skill_ref
    assert "send_email.py" not in skill_ref
    assert "Redis" not in skill_ref
    assert len(skill_ref) <= 900


@pytest.mark.asyncio
async def test_confirm_send_records_prior_draft_context_evidence(email_runtime, monkeypatch):
    _, model, structured = email_runtime
    users = Mock(
        get_by_id=AsyncMock(
            return_value=UserProfile(id=7, nickname="测试", email="user@example.com")
        )
    )
    sender = Mock(send_email=AsyncMock())
    redis = Mock(eval=AsyncMock(side_effect=["reserved", "OK"]))
    monkeypatch.setattr(email, "_service", email.EmailSkillService(users, sender, redis))

    structured.ainvoke.side_effect = [
        EmailIntent(action="draft", subject="提醒", body="下午开会"),
        EmailIntent(action="send"),
    ]
    _, draft = await handle_email_command(
        HumanMessage(content="帮我写一封邮件，主题提醒，正文下午开会"),
        None,
        model,
        config(),
    )
    with capture_evidence(enabled=True) as evidence:
        response, saved = await handle_email_command(
            HumanMessage(content="确认发送", id="confirm-evidence"),
            draft,
            model,
            config(),
        )
    assert response.response_metadata["email_status"] == "sent"
    assert saved is None
    snapshot = evidence.snapshot()
    assert snapshot["context"] == "邮件草稿：原有=主题、正文，现有=主题、正文，待补=无"
    assert "email.send" in snapshot["tool_result"]


@pytest.mark.asyncio
async def test_schedule_error_updates_observation_metadata(email_runtime, monkeypatch):
    service, model, structured = email_runtime
    updates = []
    monkeypatch.setattr(
        "app.agents.email_commands.update_current_observation_metadata", updates.append
    )
    target = datetime.now(UTC) + timedelta(minutes=5)
    structured.ainvoke.return_value = EmailIntent(
        action="send", subject="提醒", body="开会", timing="scheduled", send_at=target
    )
    service.send.side_effect = EmailScheduleError()
    response, _ = await handle_email_command(
        HumanMessage(content="五分钟后发邮件，主题提醒，正文开会"), None, model, config()
    )
    assert response.response_metadata["email_status"] == "invalid_time"
    assert updates[-1] == {
        "email_timing": "unclear",
        "email_has_send_at": False,
        "email_ready_to_submit": False,
        "email_blocked_reason": "invalid_time",
    }
