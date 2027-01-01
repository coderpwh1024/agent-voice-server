import asyncio
import importlib.util
import io
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from psycopg import OperationalError
from pydantic import SecretStr, ValidationError

import app.services.skills.email as email
from app.core import settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.evaluation_evidence import capture_evidence
from app.lifecycle import email_skill_lifespan
from app.repositories.email import EmailQuotaExceeded, EmailRepository
from app.schemas import UserProfile
from app.schemas.email_skill import EmailContent, EmailSendResult
from app.services.auth import create_access_token
from app.services.email_auth import SMTPEmailSender


@pytest.fixture
def delivery(monkeypatch):
    breaker = CircuitBreaker()
    monkeypatch.setattr(email, "get_breaker", lambda _: breaker)
    users = Mock(
        get_by_id=AsyncMock(
            return_value=UserProfile(id=7, nickname="测试", email="user@example.com")
        )
    )
    sender = Mock(send_email=AsyncMock())
    tasks = AsyncMock(spec=EmailRepository)
    tasks.reserve.return_value = None
    tasks.mark_sent.return_value = True
    return email.EmailSkillService(users, sender, tasks), users, sender, tasks


@pytest.mark.asyncio
async def test_delivery_uses_registered_address_and_logs_no_content(delivery, caplog):
    service, users, sender, tasks = delivery
    with caplog.at_level(logging.INFO), capture_evidence(enabled=True) as evidence:
        result = await service.send(
            "7", "request", EmailContent(subject="私人主题", body="私人正文")
        )
    assert result.status == "sent"
    assert evidence.snapshot() == {
        "tool_result": "email.send，仅核实参数名(subject,body)，已向注册邮箱提交发送，未经收件确认"
    }
    assert all(
        value not in str(evidence.snapshot())
        for value in ["私人主题", "私人正文", "user@example.com"]
    )
    users.get_by_id.assert_awaited_once_with(7)
    sender.send_email.assert_awaited_once_with("user@example.com", "私人主题", "私人正文")
    assert tasks.reserve.await_count == tasks.mark_sent.await_count == 1
    assert "sent" in caplog.text
    assert all(value not in caplog.text for value in ["私人主题", "私人正文", "user@example.com"])


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", ["duplicate", "unknown"])
async def test_replays_never_send_again(delivery, expected):
    service, _, sender, tasks = delivery
    tasks.reserve.return_value = EmailSendResult(status=expected)
    assert (
        await service.send("7", "request", EmailContent(subject="你好", body="正文"))
    ).status == expected
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", ["alice", "0", "-1", str(2**63), "７"])
async def test_unregistered_identity_cannot_send(delivery, user_id):
    service, users, sender, tasks = delivery
    with pytest.raises(email.EmailSkillUnavailable):
        await service.send(user_id, "request", EmailContent(subject="你好", body="正文"))
    users.get_by_id.assert_not_awaited()
    sender.send_email.assert_not_awaited()
    tasks.reserve.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_user_cannot_send(delivery):
    service, users, sender, _ = delivery
    users.get_by_id.return_value = None
    with pytest.raises(email.EmailSkillUnavailable):
        await service.send("7", "request", EmailContent(subject="你好", body="正文"))
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [email.EmailDeliveryError(), OperationalError()])
async def test_delivery_failures_return_unknown_without_retry(delivery, failure):
    service, _, sender, tasks = delivery
    if isinstance(failure, email.EmailDeliveryError):
        sender.send_email.side_effect = failure
    else:
        tasks.mark_sent.side_effect = failure
    result = await service.send("7", "request", EmailContent(subject="你好", body="正文"))
    assert result.status == "unknown"
    assert sender.send_email.await_count == 1


@pytest.mark.asyncio
async def test_cancellation_preserves_unknown_reservation(delivery):
    service, _, sender, tasks = delivery
    sender.send_email.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await service.send("7", "request", EmailContent(subject="你好", body="正文"))
    tasks.reserve.assert_awaited_once()
    tasks.mark_sent.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [EmailQuotaExceeded(), OperationalError()])
async def test_limit_or_reservation_failure_prevents_smtp(delivery, state):
    service, _, sender, tasks = delivery
    tasks.reserve.side_effect = state
    with pytest.raises((email.EmailSkillRateLimited, email.EmailSkillUnavailable)):
        await service.send("7", "request", EmailContent(subject="你好", body="正文"))
    sender.send_email.assert_not_awaited()


@pytest.mark.parametrize(
    "subject,body",
    [
        ("", "正文"),
        ("主题", " "),
        ("主题\r\nBcc: x@example.com", "正文"),
        ("x" * 201, "正文"),
        ("主题", "\0"),
    ],
)
def test_content_validation(subject, body):
    with pytest.raises(ValidationError):
        EmailContent(subject=subject, body=body)


@pytest.mark.asyncio
async def test_smtp_message_is_valid_utf8_with_required_headers(monkeypatch):
    sender = SMTPEmailSender(
        SimpleNamespace(
            SMTP_HOST="smtp.qq.com",
            SMTP_PORT=465,
            SMTP_USERNAME="sender@example.com",
            SMTP_PASSWORD=SecretStr("placeholder"),
            SMTP_FROM_EMAIL="sender@example.com",
            SMTP_USE_TLS=False,
            SMTP_USE_SSL=True,
        )
    )
    send = Mock()
    monkeypatch.setattr(sender, "_send", send)
    await sender.send_email("user@example.com", "会议提醒", "你好，\n明天下午三点开会。")
    message = send.call_args.args[0]
    assert str(message["Subject"]) == "会议提醒"
    assert message["To"] == "user@example.com"
    assert message["From"] == "sender@example.com"
    assert message["Date"] and message["Message-ID"]
    assert message.get_content_charset() == "utf-8"
    assert "明天下午三点开会。" in message.get_content()
    assert message["Bcc"] is None


def test_endpoint_binds_token_user_and_rejects_spoofed_recipient(
    test_client, monkeypatch, delivery
):
    service, _, sender, _ = delivery
    monkeypatch.setattr(email, "_service", service)
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("admin"))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    token, _ = create_access_token("7")
    headers = {"Authorization": "Bearer " + token}
    payload = {"request_id": str(uuid4()), "subject": "主题", "body": "正文"}
    assert test_client.post("/skills/email/send", json=payload).status_code == 401
    assert (
        test_client.post(
            "/skills/email/send", json=payload, headers={"Authorization": "Bearer admin"}
        ).status_code
        == 403
    )
    assert (
        test_client.post(
            "/skills/email/send", json={**payload, "to": "other@example.com"}, headers=headers
        ).status_code
        == 422
    )
    assert (
        test_client.post(
            "/skills/email/send", json={**payload, "user_id": "8"}, headers=headers
        ).status_code
        == 422
    )
    response = test_client.post("/skills/email/send", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["data"]["status"] == "sent"
    sender.send_email.assert_awaited_once_with("user@example.com", "主题", "正文")


@pytest.mark.parametrize("status", ["sent", "scheduled"])
def test_bundled_script_calls_authenticated_endpoint_without_recipient(monkeypatch, capsys, status):
    path = Path("skills/send-current-user-email/scripts/send_email.py")
    spec = importlib.util.spec_from_file_location("skill_send_email", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("AGENT_SERVICE_URL", "https://service.example.com")
    monkeypatch.setenv("AGENT_USER_ACCESS_TOKEN", "signed-in-token")
    send_at = "2030-01-01T09:00:00+08:00"
    scheduled_input = ',"send_at":"' + send_at + '"' if status == "scheduled" else ""
    monkeypatch.setattr(
        module.sys,
        "stdin",
        io.StringIO(
            '{"request_id":"'
            + str(uuid4())
            + '","subject":"主题","body":"正文"'
            + scheduled_input
            + "}"
        ),
    )
    response = io.StringIO('{"data":{"status":"' + status + '","send_at":"' + send_at + '"}}')
    opener = Mock(open=Mock(return_value=response))
    monkeypatch.setattr(module, "build_opener", Mock(return_value=opener))
    assert module.main() == 0
    request = opener.open.call_args.args[0]
    assert request.full_url == "https://service.example.com/skills/email/send"
    assert request.get_header("Authorization") == "Bearer signed-in-token"
    assert status in capsys.readouterr().out


def test_client_cannot_forge_skill_identity(test_client, mock_agent, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("admin"))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", None)
    response = test_client.post(
        "/invoke",
        headers={"Authorization": "Bearer admin"},
        json={"message": "给我发邮件", "agent_config": {"authenticated_user_id": "7"}},
    )
    assert response.status_code == 422
    mock_agent.ainvoke.assert_not_awaited()


@pytest.mark.parametrize("dependency", ["user_lookup", "tasks"])
def test_infrastructure_failure_returns_service_unavailable(
    test_client, monkeypatch, delivery, dependency
):
    service, users, sender, tasks = delivery
    monkeypatch.setattr(email, "_service", service)
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("admin"))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    if dependency == "user_lookup":
        users.get_by_id.side_effect = OperationalError("private infrastructure details")
    else:
        tasks.reserve.side_effect = OperationalError("private infrastructure details")
    token, _ = create_access_token("7")
    response = test_client.post(
        "/skills/email/send",
        headers={"Authorization": "Bearer " + token},
        json={"request_id": str(uuid4()), "subject": "主题", "body": "正文"},
    )
    assert response.status_code == 503
    assert "private infrastructure details" not in response.text
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("nacos_enabled,encrypted", [(False, True), (True, False)])
async def test_lifespan_rejects_missing_nacos_or_unencrypted_smtp(
    monkeypatch, nacos_enabled, encrypted
):
    from app.core.skills import EMAIL_SKILL_NAME, EmailSkill

    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(settings, "NACOS_ENABLED", nacos_enabled)
    monkeypatch.setattr(
        settings, "_email_skill", EmailSkill(EMAIL_SKILL_NAME, "邮件", "workflow", "digest")
    )
    monkeypatch.setattr(settings, "SMTP_USE_SSL", encrypted)
    monkeypatch.setattr(settings, "SMTP_USE_TLS", False)
    app = FastAPI()
    app.state.email_auth_service = Mock()
    with pytest.raises(ValueError):
        async with email_skill_lifespan(app):
            pytest.fail("Invalid email runtime must not start")
    assert email.get_email_skill_service() is None


@pytest.mark.asyncio
async def test_lifespan_shares_existing_resources_and_clears_service(monkeypatch):
    from app.core.skills import EMAIL_SKILL_NAME, EmailSkill

    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(settings, "NACOS_ENABLED", True)
    monkeypatch.setattr(
        settings, "_email_skill", EmailSkill(EMAIL_SKILL_NAME, "邮件", "workflow", "digest")
    )
    monkeypatch.setattr(settings, "SMTP_USE_SSL", True)
    monkeypatch.setattr(settings, "SMTP_USERNAME", "sender@example.com")
    monkeypatch.setattr(settings, "SMTP_PASSWORD", SecretStr("placeholder"))
    app = FastAPI()
    auth = Mock()
    auth.codes.redis.zcard = AsyncMock(return_value=0)
    setup = AsyncMock()
    monkeypatch.setattr(EmailRepository, "setup", setup)
    app.state.email_auth_service = auth
    auth.codes.redis.zcard.return_value = 1
    with pytest.raises(ValueError, match="legacy emails"):
        async with email_skill_lifespan(app):
            pytest.fail("Unmigrated jobs must not be stranded")
    setup.assert_not_awaited()
    auth.codes.redis.zcard.return_value = 0
    async with email_skill_lifespan(app):
        service = email.get_email_skill_service()
        assert service.users is auth.users
        assert service.sender is auth.sender
        assert service.tasks.pool is auth.users.pool
        setup.assert_awaited_once()
    assert email.get_email_skill_service() is None


@pytest.mark.asyncio
async def test_spoken_confirmation_submits_registered_email_once_on_replay(delivery, monkeypatch):
    from contextlib import nullcontext

    from langchain_core.messages import HumanMessage

    from app.agents.email_commands import handle_email_command
    from app.core.skills import EMAIL_SKILL_NAME, EmailSkill
    from app.schemas.email_skill import EmailIntent

    service, users, _, tasks = delivery
    tasks.reserve.side_effect = [None, EmailSendResult(status="duplicate")]
    service.sender = SMTPEmailSender(
        SimpleNamespace(
            SMTP_HOST="smtp.invalid",
            SMTP_PORT=587,
            SMTP_USERNAME="sender@example.com",
            SMTP_PASSWORD=SecretStr("placeholder"),
            SMTP_FROM_EMAIL="sender@example.com",
            SMTP_USE_TLS=True,
            SMTP_USE_SSL=False,
        )
    )
    smtp = Mock()
    monkeypatch.setattr(service.sender, "_connect", lambda: nullcontext(smtp))
    monkeypatch.setattr("app.services.email_auth.make_msgid", lambda: "<test@example.com>")
    monkeypatch.setattr(email, "_service", service)
    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings, "_email_skill", EmailSkill(EMAIL_SKILL_NAME, "邮件", "workflow", "digest")
    )
    model = Mock()
    model.with_structured_output.return_value.with_config.return_value.ainvoke = AsyncMock(
        side_effect=[
            EmailIntent(action="draft", subject="会议提醒", body="下午三点开会"),
            EmailIntent(action="confirm", direct_request=True, evidence="好的，可以发了"),
            EmailIntent(action="confirm", direct_request=True, evidence="好的，可以发了"),
        ]
    )
    config = {"configurable": {"user_id": "7", "authenticated_user_id": "7"}}
    request = HumanMessage(content="给我发邮件，主题会议提醒，正文下午三点开会，等我确认")
    _, draft = await handle_email_command(request, None, model, config)
    assert draft and draft["requires_confirmation"]
    smtp.send_message.assert_not_called()

    # Replay the same input against the checkpoint from before the first submission.
    confirmation = HumanMessage(content="好的，可以发了", id="voice-input-confirm")
    for status in ("sent", "duplicate"):
        reply, saved = await handle_email_command(
            confirmation, draft, model, config, operation="confirm"
        )
        assert reply.response_metadata["email_status"] == status
        assert saved is None
    users.get_by_id.assert_awaited_with(7)
    first, replay = tasks.reserve.await_args_list
    assert first == replay
    tasks.mark_sent.assert_awaited_once_with(7, first.args[1])
    assert [call[0] for call in smtp.method_calls] == ["starttls", "login", "send_message"]
    message = smtp.send_message.call_args.args[0]
    assert message.get_all("To") == ["user@example.com"]
    assert message["Cc"] is None and message["Bcc"] is None
    assert message["Subject"] == "会议提醒"
    assert message.get_content().strip() == "下午三点开会"
