import asyncio
import hashlib
import logging
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from psycopg import OperationalError
from pydantic import SecretStr, ValidationError

import app.services.skills.email as email
from app.core import settings
from app.core.circuit_breaker import CircuitBreaker
from app.repositories.email import EmailRepository
from app.schemas import UserProfile
from app.schemas.email_skill import (
    EmailContent,
    EmailScheduleError,
    EmailSendRequest,
    EmailSendResult,
    RecentEmailSummary,
    ScheduledEmailSummary,
    validate_send_at,
)
from app.services.auth import create_access_token

NOW = datetime(2026, 10, 19, 8, tzinfo=UTC)
CONTENT = EmailContent(subject="会议提醒", body="明天下午三点开会。")


@pytest.fixture
def scheduled_delivery(monkeypatch):
    breaker = CircuitBreaker()
    monkeypatch.setattr(email, "get_breaker", lambda _: breaker)
    users = Mock(
        get_by_id=AsyncMock(
            return_value=UserProfile(id=7, nickname="测试", email="user@example.com")
        )
    )
    sender = Mock(send_email=AsyncMock())
    tasks = AsyncMock(spec=EmailRepository)
    tasks.claim_due.return_value = None
    tasks.mark_sent.return_value = True
    tasks.reserve.side_effect = lambda user, key, digest, content, at: (
        EmailSendResult(status="scheduled", send_at=at) if at else None
    )
    clock = Mock(return_value=NOW)
    service = email.EmailSkillService(users, sender, tasks, clock=clock)
    return service, users, sender, tasks, clock


@pytest.mark.parametrize(
    "offset", [timedelta(0), timedelta(seconds=-1), timedelta(hours=24, microseconds=1)]
)
def test_schedule_rejects_now_past_and_over_24_hours(offset):
    with pytest.raises(EmailScheduleError):
        validate_send_at(NOW + offset, NOW)


@pytest.mark.parametrize("offset", [timedelta(microseconds=1), timedelta(hours=24)])
def test_schedule_accepts_future_and_inclusive_24_hour_boundary(offset):
    assert validate_send_at(NOW + offset, NOW) == NOW + offset


def test_schedule_compares_instants_across_timezones_and_requires_offset():
    shanghai = timezone(timedelta(hours=8))
    assert validate_send_at(datetime(2026, 10, 19, 17, tzinfo=shanghai), NOW) == NOW + timedelta(
        hours=1
    )
    with pytest.raises(EmailScheduleError):
        validate_send_at(datetime(2026, 10, 19, 17), NOW)
    with pytest.raises(ValidationError):
        EmailSendRequest(
            request_id=uuid4(), subject="主题", body="正文", send_at="2026-10-19T17:00:00"
        )


@pytest.mark.asyncio
async def test_scheduling_stores_job_without_calling_smtp(scheduled_delivery, caplog):
    service, _, sender, tasks, _ = scheduled_delivery
    with caplog.at_level(logging.INFO):
        result = await service.send("7", "request", CONTENT, send_at=NOW + timedelta(hours=24))
    assert result.status == "scheduled"
    assert result.send_at == NOW + timedelta(hours=24)
    sender.send_email.assert_not_awaited()
    assert "scheduled" in caplog.text
    assert CONTENT.subject not in caplog.text and CONTENT.body not in caplog.text
    assert "user@example.com" not in caplog.text
    user, key, digest, payload, time = tasks.reserve.await_args.args
    assert user == 7 and payload == CONTENT and time == result.send_at
    assert key == hashlib.sha256(b"7:request").hexdigest()
    assert len(digest) == 64


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [timedelta(seconds=-1), timedelta(hours=25)])
async def test_invalid_schedule_has_no_external_side_effects(scheduled_delivery, offset):
    service, users, sender, tasks, _ = scheduled_delivery
    with pytest.raises(EmailScheduleError):
        await service.send("7", "request", CONTENT, send_at=NOW + offset)
    users.get_by_id.assert_not_awaited()
    sender.send_email.assert_not_awaited()
    tasks.reserve.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_schedule_receipt_cannot_fall_back_to_immediate(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    tasks.reserve.side_effect = [None]
    with pytest.raises(email.EmailSkillUnavailable):
        await service.send("7", "request", CONTENT, send_at=NOW + timedelta(hours=1))
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
async def test_schedule_is_revalidated_after_user_lookup(scheduled_delivery):
    service, _, sender, tasks, clock = scheduled_delivery
    clock.side_effect = [NOW, NOW + timedelta(seconds=2)]
    with pytest.raises(EmailScheduleError):
        await service.send("7", "request", CONTENT, send_at=NOW + timedelta(seconds=1))
    sender.send_email.assert_not_awaited()
    tasks.reserve.assert_not_awaited()


@pytest.mark.asyncio
async def test_replay_of_scheduled_request_never_sends_early(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    original = NOW + timedelta(hours=1)
    replay = EmailSendResult(status="scheduled", send_at=original)
    tasks.reserve.side_effect = [replay, EmailSendResult(status="unknown")]
    assert await service.send("7", "request", CONTENT, send_at=original) == replay
    assert (await service.send("7", "request", CONTENT)).status == "unknown"
    first, second = tasks.reserve.await_args_list
    assert first.args[1] == second.args[1] and first.args[2] != second.args[2]
    sender.send_email.assert_not_awaited()


def due_job(**changes):
    return {
        "user_id": 7,
        "status": "unknown",
        "send_at": NOW,
        "idempotency_key": hashlib.sha256(b"7:request").hexdigest(),
        "email": "updated@example.com",
        **CONTENT.model_dump(),
        **changes,
    }


@pytest.mark.asyncio
async def test_due_job_uses_current_registered_address_after_restart(scheduled_delivery):
    _, users, sender, tasks, clock = scheduled_delivery
    clock.return_value = NOW + timedelta(hours=1)
    tasks.claim_due.side_effect = [due_job(), None]
    restarted = email.EmailSkillService(users, sender, tasks, clock=clock)
    assert await restarted.process_due() == 1
    sender.send_email.assert_awaited_once_with("updated@example.com", CONTENT.subject, CONTENT.body)
    tasks.mark_sent.assert_awaited_once_with(7, due_job()["idempotency_key"])


@pytest.mark.asyncio
async def test_no_claim_does_not_dispatch(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    assert await service.process_due() == 0
    tasks.claim_due.assert_awaited_once_with(NOW)
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"status": "discarded"},
        {"email": None},
        {"subject": "header\nline"},
    ],
)
async def test_discarded_or_invalid_job_never_sent(scheduled_delivery, changes):
    service, _, sender, tasks, _ = scheduled_delivery
    tasks.claim_due.side_effect = [due_job(**changes), None]
    assert await service.process_due() == 1
    sender.send_email.assert_not_awaited()
    tasks.mark_sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_claim_failure_never_dispatches(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    tasks.claim_due.side_effect = OperationalError()
    with pytest.raises(OperationalError):
        await service.process_due()
    tasks.claim_due.assert_awaited_once()
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
async def test_delivery_uncertainty_is_not_retried(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    sender.send_email.side_effect = email.EmailDeliveryError()
    tasks.claim_due.side_effect = [due_job(), None]
    assert await service.process_due() == 1
    assert sender.send_email.await_count == 1
    tasks.mark_sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_smtp_outage_pauses_claims_but_preserves_schedules(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    sender.send_email.side_effect = email.EmailDeliveryError()
    for index in range(3):
        assert (await service.send("7", f"outage{index}", CONTENT)).status == "unknown"
    with pytest.raises(email.EmailSkillUnavailable):
        await service.send("7", "unavailable", CONTENT)
    assert await service.process_due() == 0
    tasks.claim_due.assert_not_awaited()
    result = await service.send("7", "later", CONTENT, send_at=NOW + timedelta(hours=1))
    assert result.status == "scheduled"
    assert sender.send_email.await_count == 3


@pytest.mark.asyncio
async def test_scheduled_list_and_cancel_use_signed_in_user(scheduled_delivery):
    service, _, sender, tasks, _ = scheduled_delivery
    item = ScheduledEmailSummary(id=12, send_at=NOW + timedelta(hours=1))
    tasks.list_scheduled.return_value = [item]
    tasks.cancel_scheduled.return_value = True
    assert await service.list_scheduled("7") == [item]
    tasks.list_scheduled.assert_awaited_once_with(7, 20, NOW)
    recent = RecentEmailSummary(id=13, status="sent", send_at=None, update_time=NOW)
    tasks.list_recent.return_value = [recent]
    assert await service.list_recent("7", limit=99) == [recent]
    tasks.list_recent.assert_awaited_once_with(7, 10, NOW)
    assert await service.cancel_scheduled("7", 12, request_id="cancel")
    tasks.cancel_scheduled.assert_awaited_once_with(7, 12, hashlib.sha256(b"7:cancel").hexdigest())
    with pytest.raises(email.EmailSkillUserUnavailable):
        await service.cancel_scheduled("8", 12, request_id="other")
    assert not await service.cancel_scheduled("7", 2**64, request_id="invalid")
    tasks.cancel_scheduled.assert_awaited_once()
    sender.send_email.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_task_can_be_stopped(scheduled_delivery):
    service, _, _, tasks, _ = scheduled_delivery
    started = asyncio.Event()

    async def peek(*args):
        started.set()
        return None

    tasks.claim_due.side_effect = peek
    task = asyncio.create_task(service.run_scheduler())
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize(
    "offset,expected",
    [
        (None, "sent"),
        (timedelta(hours=1), "scheduled"),
        (timedelta(hours=25), None),
        (timedelta(seconds=-1), None),
    ],
)
def test_api_optional_send_time_and_server_validation(
    test_client, monkeypatch, scheduled_delivery, offset, expected
):
    service, _, sender, tasks, _ = scheduled_delivery
    monkeypatch.setattr(email, "_service", service)
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("admin"))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    token, _ = create_access_token("7")
    payload = {"request_id": str(uuid4()), **CONTENT.model_dump()}
    if offset is not None:
        payload["send_at"] = (NOW + offset).isoformat()
    response = test_client.post(
        "/skills/email/send", json=payload, headers={"Authorization": "Bearer " + token}
    )
    assert response.status_code == (200 if expected else 422), response.text
    if expected:
        assert response.json()["data"]["status"] == expected
    assert sender.send_email.await_count == int(expected == "sent")
