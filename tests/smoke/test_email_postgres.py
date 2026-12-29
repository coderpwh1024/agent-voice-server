"""Queue ownership, replay, concurrency and SMTP uncertainty in an isolated schema."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio
from psycopg.conninfo import make_conninfo
from psycopg.sql import SQL, Identifier

from app.core.circuit_breaker import CircuitBreaker
from app.core.database import get_postgres_connection_string
from app.repositories.email import EmailRepository
from app.repositories.users import UserRepository
from app.schemas.email_skill import EmailContent
from app.services.skills.email import EmailDeliveryError, EmailSkillRateLimited, EmailSkillService

pytestmark = [pytest.mark.docker, pytest.mark.asyncio]
CONTENT = EmailContent(subject="测试", body="请记得带伞。")


@pytest_asyncio.fixture
async def email_queue(monkeypatch):
    breaker = CircuitBreaker()
    monkeypatch.setattr("app.services.skills.email.get_breaker", lambda name: breaker)
    schema = "email_smoke_" + uuid4().hex
    conninfo = get_postgres_connection_string()
    async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute(SQL("CREATE SCHEMA {}").format(Identifier(schema)))
    users = UserRepository(make_conninfo(conninfo, options=f"-csearch_path={schema}"), 0)
    try:
        await users.open()
        tasks = EmailRepository(users.pool, 0)
        await tasks.setup()
        await tasks.setup()
        owner, _ = await users.create_or_get("owner@example.com", "测试", None)
        other, _ = await users.create_or_get("other@example.com", "测试", None)
        clock = Mock(return_value=datetime.now(UTC))
        sender = Mock(send_email=AsyncMock())
        service = EmailSkillService(users, sender, tasks, clock=clock)
        yield service, str(owner.id), str(other.id), sender, clock
    finally:
        await users.close()
        async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
            await conn.execute(SQL("DROP SCHEMA {} CASCADE").format(Identifier(schema)))


async def test_concurrent_reservation_owned_cancel_and_replay(email_queue):
    service, owner, other, sender, clock = email_queue
    when = clock() + timedelta(minutes=5)
    results = await asyncio.gather(
        *(service.send(owner, "same", CONTENT, send_at=when) for _ in range(12))
    )
    assert all(result.status == "scheduled" and result.send_at == when for result in results)
    assert (await service.send(owner, "same", CONTENT)).status == "unknown"
    assert (
        await service.send(owner, "same", CONTENT, send_at=when + timedelta(minutes=1))
    ).status == "unknown"
    sender.send_email.assert_not_awaited()
    assert await service.process_due() == 0
    assert await service.list_scheduled(other) == []
    [item] = await service.list_scheduled(owner)
    assert not await service.cancel_scheduled(other, item.id, request_id="cancel")
    assert not await service.cancel_scheduled(owner, item.id, request_id="same")
    assert await service.cancel_scheduled(owner, item.id, request_id="cancel")
    assert await service.cancel_scheduled(owner, item.id, request_id="cancel")
    assert await service.list_scheduled(owner) == []
    assert (await service.send(owner, "same", CONTENT, send_at=when)).status == "unknown"
    assert (await service.send(owner, "cancel", CONTENT)).status == "unknown"
    await service.send(owner, "next", CONTENT, send_at=when)
    [latest] = await service.list_scheduled(owner)
    assert not await service.cancel_scheduled(owner, latest.id, request_id="cancel")
    assert [latest] == await service.list_scheduled(owner)
    async with service.tasks.pool.connection() as conn:
        cancelled = await (
            await conn.execute(
                """SELECT create_by, update_by, create_time, update_time, subject, body, status
                   FROM email_scheduled_tasks WHERE id = %s AND is_delete = 0""",
                (item.id,),
            )
        ).fetchone()
        assert cancelled["status"] == "cancelled"
        assert cancelled["create_by"] == cancelled["update_by"] == int(owner)
        assert cancelled["create_time"] <= cancelled["update_time"]
        assert cancelled["subject"] is None and cancelled["body"] is None
        await conn.execute(
            """UPDATE app_users SET email = %s, update_by = %s, update_time = CURRENT_TIMESTAMP
               WHERE id = %s AND is_delete = 0""",
            ("new@example.com", int(owner), int(owner)),
        )
    clock.return_value = when
    restarted = EmailSkillService(service.users, sender, service.tasks, clock=clock)
    assert sum(await asyncio.gather(*(restarted.process_due() for _ in range(6)))) == 1
    sender.send_email.assert_awaited_once_with("new@example.com", CONTENT.subject, CONTENT.body)
    assert not await service.cancel_scheduled(owner, latest.id, request_id="late")
    async with service.tasks.pool.connection() as conn:
        sent = await (
            await conn.execute(
                """SELECT update_by, subject, body, status FROM email_scheduled_tasks
                   WHERE id = %s AND is_delete = 0""",
                (latest.id,),
            )
        ).fetchone()
    assert sent == {"update_by": 0, "subject": None, "body": None, "status": "sent"}


async def test_quota_shared_with_immediate_and_uncertain_replays_do_not_dispatch(email_queue):
    service, owner, other, sender, clock = email_queue
    sender.send_email.side_effect = EmailDeliveryError
    assert (await service.send(owner, "immediate", CONTENT)).status == "unknown"
    sender.send_email.side_effect = None
    assert (await service.send(owner, "immediate", CONTENT)).status == "unknown"
    sender.send_email.assert_awaited_once()
    assert (await service.send(other, "immediate", CONTENT)).status == "sent"
    assert (await service.send(other, "immediate", CONTENT)).status == "duplicate"
    when = clock() + timedelta(minutes=5)
    results = await asyncio.gather(
        *(service.send(owner, str(i), CONTENT, send_at=when) for i in range(15)),
        return_exceptions=True,
    )
    assert sum(isinstance(result, EmailSkillRateLimited) for result in results) == 6
    assert len(await service.list_scheduled(owner)) == 9
    with pytest.raises(EmailSkillRateLimited):
        await service.send(owner, "another", CONTENT)
    sender.send_email.reset_mock()
    clock.return_value = when + timedelta(hours=24)
    assert await service.process_due() == 9
    assert await service.list_scheduled(owner) == []
    sender.send_email.assert_not_awaited()


async def test_claim_cancel_race_and_disabled_user_never_resends(email_queue):
    service, owner, other, sender, clock = email_queue
    when = clock() + timedelta(seconds=10)
    await service.send(owner, "a", CONTENT, send_at=when)
    await service.send(other, "b", CONTENT, send_at=when)
    [item] = await service.list_scheduled(owner)
    async with service.tasks.pool.connection() as conn:
        await conn.execute(
            """UPDATE app_users SET is_delete = 1, update_by = 0, update_time = CURRENT_TIMESTAMP
               WHERE id = %s AND is_delete = 0""",
            (int(other),),
        )
    clock.return_value = when
    cancelled, claimed = await asyncio.gather(
        service.cancel_scheduled(owner, item.id, request_id="cancel"),
        service.process_due(),
    )
    assert claimed == 2 - int(cancelled)
    assert sender.send_email.await_count == int(not cancelled)
    if not cancelled:
        sender.send_email.assert_awaited_once_with(
            "owner@example.com", CONTENT.subject, CONTENT.body
        )
    assert await service.process_due() == 0
