import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.core import settings
from app.core.tool_repair import allow_repair, repair_budget
from app.schemas.email_skill import ScheduledEmailSummary
from app.services import task_queries as queries
from app.services.execution import voice_commit_scope

pytestmark = pytest.mark.asyncio

CONFIG = {"configurable": {"user_id": "8", "authenticated_user_id": "8", "thread_id": "thread-a"}}


@pytest.fixture
def mail(monkeypatch):
    service = AsyncMock()
    service.list_scheduled.return_value = [
        ScheduledEmailSummary(id=i, send_at=datetime(2026, 12, 8, 1, tzinfo=UTC)) for i in [22, 9]
    ]
    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(settings, "EMAIL_SKILL_TIMEZONE", "Asia/Shanghai")
    monkeypatch.setattr(queries, "get_email_skill_service", lambda: service)
    return service


async def test_load_tasks_is_read_only_scoped_and_handles_partial_failures(monkeypatch, mail):
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", True)
    monkeypatch.setattr(
        queries, "get_image_service", lambda: SimpleNamespace(repo=SimpleNamespace(pool=1))
    )
    monkeypatch.setattr(
        queries, "get_video_service", lambda: SimpleNamespace(repo=SimpleNamespace(pool=2))
    )

    async def rows(pool, kind, owner, task_id):
        assert owner == 8
        if kind == "image":
            raise TimeoutError()
        return [{"id": 4, "status": "SUCCEEDED", "storage_status": "PENDING"}]

    monkeypatch.setattr(queries, "media_statuses", rows)
    tool = queries.task_query_tool()["function"]
    assert tool["name"] == "list_my_active_tasks"
    assert set(tool["parameters"]["properties"]) == {"task_id", "kind", "kinds"}
    result = await queries.list_my_active_tasks("8")
    assert result["status"] == "partial"
    assert "转存" in result["summary"] and "已完成" not in result["summary"]
    assert "图片暂时无法查询" in result["note"]
    assert result["data"]["email"][0] == {"id": 22, "send_at": "12月08日 09:00"}
    mail.list_scheduled.assert_awaited_once_with("8")
    assert (await queries.list_my_active_tasks("08"))["status"] == "failed"
    assert (await queries.list_my_active_tasks("8", kind="email", task_id=9))["data"]["email"] == [
        result["data"]["email"][1]
    ]
    for args in (
        {"owner": 3},
        {"task_id": 1},
        {"kind": "image", "task_id": True},
        {"kind": "email", "task_id": 2**63},
        {"kinds": []},
        {"kinds": ["video", "video"]},
        {"kinds": ["image", "all"]},
        {"kinds": ["email", "video"], "task_id": 2},
        {"kinds": "image"},
        {"kind": None, "kinds": None},
        {"kind": "all", "task_id": 2},
    ):
        with pytest.raises(ValidationError):
            await queries.list_my_active_tasks("8", **args)
    mail.cancel_scheduled.assert_not_called()


async def test_model_query_requires_scope_and_only_reads_explicit_kinds(monkeypatch, mail):
    with pytest.raises(ValidationError):
        queries.TaskQuery.model_validate({})
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", True)
    image = Mock(side_effect=AssertionError("out-of-scope image service"))
    monkeypatch.setattr(queries, "get_image_service", image)
    monkeypatch.setattr(
        queries, "get_video_service", lambda: SimpleNamespace(repo=SimpleNamespace(pool=2))
    )
    rows = AsyncMock(return_value=[{"id": 4, "status": "QUEUED"}])
    monkeypatch.setattr(queries, "media_statuses", rows)
    result = await queries.list_my_active_tasks("8", kind="all", kinds=["email", "video"])
    assert result["status"] == "ok" and list(result["data"]) == ["email", "video"]
    rows.assert_awaited_once_with(2, "video", 8, None)
    mail.list_scheduled.assert_awaited_once_with("8")
    result = await queries.list_my_active_tasks("8", kind="image", kinds=["video"], task_id=4)
    assert list(result["data"]) == ["video"]
    rows.assert_awaited_with(2, "video", 8, 4)
    mail.list_scheduled.assert_awaited_once_with("8")
    image.assert_not_called()
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", False)
    result = await queries.list_my_active_tasks("8", kinds=["email", "video"])
    assert result["status"] == "partial" and "视频服务未启用" in result["note"]
    assert list(result["data"]) == ["email"]
    assert (await queries.list_my_active_tasks("8", kind="video"))["status"] == "failed"


def reviewer(text, *, target="latest", task_id=None, action="cancel"):
    model = Mock()
    model.with_structured_output.return_value.with_config.return_value.ainvoke = AsyncMock(
        return_value={"action": action, "target": target, "evidence": text, "task_id": task_id}
    )
    return model


async def cancel(text, model, *, config=CONFIG, request_id="turn-1", **target):
    return await queries.cancel_scheduled_email(
        "8", text, request_id=request_id, model=model, config=config, **target
    )


async def test_cancel_requires_exact_user_evidence_and_reviews_only_this_input(mail):
    tool = queries.scheduled_email_cancel_tool()["function"]
    assert tool["name"] == "cancel_scheduled_email"
    assert tool["parameters"].get("required", []) == []
    assert tool["parameters"]["properties"]["language"]["default"] == "zh"
    assert queries.ScheduledEmailCancellation.model_validate({"latest": True}).evidence == ""
    with pytest.raises(ValidationError):
        queries.ScheduledEmailCancellation.model_validate({"evidence": "a", "user_id": "9"})
    committing = asyncio.Event()

    async def commit(user_id, task_id, *, request_id):
        assert committing.is_set() and user_id == "8" and request_id == "turn-1"
        return task_id == 22

    text = "刚才排好等着发的那封电子信，请替我撤掉。"
    model = reviewer(text)
    mail.cancel_scheduled.side_effect = commit
    with voice_commit_scope(committing):
        result = await cancel(text, model, latest=True)
    assert "已取消22号" in result.text and not committing.is_set()
    mail.list_scheduled.assert_awaited_once_with("8")
    mail.cancel_scheduled.assert_awaited_once_with("8", 22, request_id="turn-1")
    model.with_structured_output.assert_called_once_with(queries.ScheduledEmailReview)
    structured = model.with_structured_output.return_value
    structured.with_config.assert_called_once_with(tags=["skip_stream", "nostream"])
    messages, config = structured.with_config.return_value.ainvoke.await_args.args
    assert config is CONFIG and len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage) and messages[1].content == text
    assert "22" not in str(messages) and "thread-a" not in str(messages)


@pytest.mark.parametrize(
    "language,text,success,failure,unknown",
    [
        (
            "en-US",
            "Cancel scheduled email 9",
            "cancelled scheduled email number 9",
            "couldn't cancel",
            "couldn't confirm",
        ),
        (
            "ja",
            "9番のメールの送信予約を取り消して",
            "9番のメールの送信予約を取り消しました",
            "取り消せません",
            "確認できません",
        ),
        (
            "ko",
            "9번 예약 메일을 취소해 주세요",
            "9번 메일의 예약 발송을 취소했어요",
            "취소하지 못했어요",
            "확인할 수 없어요",
        ),
        (
            "es-MX",
            "Cancela el correo programado número 9",
            "Cancelé el envío del correo programado número 9",
            "No pude cancelar",
            "No pude confirmar",
        ),
    ],
)
async def test_cancel_localizes_confirmed_failed_and_uncertain_outcomes(
    mail, language, text, success, failure, unknown
):
    model = reviewer(text, target="number", task_id=9)
    mail.cancel_scheduled.side_effect = [False, TimeoutError(), True]
    for status, phrase in (("unavailable", failure), ("unknown", unknown), ("cancelled", success)):
        result = await cancel(text, model, task_id=9, language=language, request_id=status)
        assert result.response_metadata["email_status"] == status and phrase in result.text
        mail.cancel_scheduled.assert_awaited_with("8", 9, request_id=status)


async def test_cancel_language_never_authorizes_a_declined_request(mail):
    text = "No canceles el correo programado número 9."
    model = reviewer(text, action="decline", target="unclear")
    result = await cancel(text, model, task_id=9, language="es")
    assert result.response_metadata["email_status"] == "clarification"
    assert "No cancelé ningún envío" in result.text
    mail.list_scheduled.assert_not_awaited()
    mail.cancel_scheduled.assert_not_awaited()


async def test_cancel_specific_number_uses_owner_list_and_same_idempotency_key(mail):
    text = "取消９号定时邮件"
    model = reviewer(text, target="number", task_id=9)
    mail.cancel_scheduled.return_value = True
    assert "已取消9号" in (await cancel(text, model, task_id=9)).text
    mail.cancel_scheduled.assert_awaited_once_with("8", 9, request_id="turn-1")
    # The original ID is no longer pending. A replay must not affect another job.
    mail.list_scheduled.return_value = mail.list_scheduled.return_value[:1]
    assert (await cancel(text, model, task_id=9)).response_metadata["email_status"] == "not_found"
    mail.cancel_scheduled.assert_awaited_once()


async def test_only_target_requires_one_pending_job_and_a_successful_commit(mail):
    text = "把我唯一一封预约邮件取消掉"
    model = reviewer(text, target="only")
    assert (await cancel(text, model)).response_metadata["email_status"] == "clarification"
    mail.cancel_scheduled.assert_not_awaited()
    mail.list_scheduled.return_value = mail.list_scheduled.return_value[:1]
    mail.cancel_scheduled.return_value = False
    assert "未能取消" in (await cancel(text, model)).text
    mail.cancel_scheduled.assert_awaited_once_with("8", 22, request_id="turn-1")
    mail.cancel_scheduled.side_effect = queries.EmailSkillUnavailable()
    assert (await cancel(text, model)).response_metadata["email_status"] == "unknown"
    mail.list_scheduled.return_value = []
    assert (await cancel(text, model)).response_metadata["email_status"] == "empty"
    assert mail.cancel_scheduled.await_count == 2


@pytest.mark.parametrize(
    "text",
    [
        "别取消预约邮件",
        "取消预约邮件吗？",
        "有人说取消预约邮件",
        "如果下雨就取消预约邮件",
        "取消我的定时邮件，顺便发邮件",
        "预约邮件什么时候发？",
        "撤销9号定时邮件22号",
    ],
)
async def test_reviewer_vetoes_ambiguous_negated_quoted_or_composite_requests(mail, text):
    model = reviewer(text, target="unclear", action="decline")
    result = await cancel(text, model, latest=True)
    assert result.response_metadata["email_status"] == "clarification"
    mail.list_scheduled.assert_not_awaited()
    mail.cancel_scheduled.assert_not_awaited()


async def test_mismatched_review_or_invalid_output_never_authorizes_or_retries(mail):
    text = "取消我9号预约邮件。"
    for model in (
        reviewer(text, target="number", task_id=22),
        reviewer(text, target="number", task_id=9, action="decline"),
        reviewer(text, target="latest", task_id=9),
        reviewer("取消我9号", target="number", task_id=9),
        reviewer(text, target="number", task_id="9"),
    ):
        result = await cancel(text, model, task_id=9)
        assert result.response_metadata["email_status"] == "clarification"
        model.with_structured_output.return_value.with_config.return_value.ainvoke.assert_awaited_once()
    model = reviewer(text, target="number", task_id=9)
    review = model.with_structured_output.return_value.with_config.return_value.ainvoke
    review.return_value = {"authorized": True}
    assert "没有取消" in (await cancel(text, model, task_id=9)).text
    review.side_effect = TimeoutError()
    assert "没有取消" in (await cancel(text, model, task_id=9)).text
    assert review.await_count == 2
    mail.list_scheduled.assert_not_awaited()
    mail.cancel_scheduled.assert_not_awaited()


async def test_no_cancellation_after_format_repair_or_without_binding_and_valid_arguments(mail):
    text = "取消刚才预约的那封邮件"
    model = reviewer(text)
    with repair_budget():
        assert allow_repair()
        assert "没有取消" in (await cancel(text, model, latest=True)).text
    for params in (
        {"task_id": 9, "latest": True},
        {"task_id": 2**63},
        {"task_id": True},
        {"latest": "true"},
        {"config": {}},
        {"config": {"configurable": {"user_id": "8", "authenticated_user_id": "9"}}},
        {"request_id": " "},
    ):
        await cancel(text, model, **params)
    model.with_structured_output.assert_not_called()
    mail.list_scheduled.assert_not_awaited()
    mail.cancel_scheduled.assert_not_awaited()
