"""Atomic reservations, cancellation and at-most-once SMTP dispatch."""

import asyncio
import hashlib
from datetime import datetime
from typing import Any, LiteralString, cast

from psycopg import AsyncConnection
from psycopg.sql import SQL
from psycopg_pool import AsyncConnectionPool

from app.models import SQL_DIRECTORY
from app.schemas.email_skill import (
    EmailContent,
    EmailSendResult,
    RecentEmailSummary,
    ScheduledEmailSummary,
)


class EmailQuotaExceeded(Exception):
    pass


class EmailRepository:
    def __init__(
        self,
        pool: AsyncConnectionPool[AsyncConnection[dict[str, Any]]],
        service_account_id: int,
    ) -> None:
        self.pool = pool
        self.service_account_id = service_account_id

    async def setup(self) -> None:
        ddl = await asyncio.to_thread(
            (SQL_DIRECTORY / "create_email_scheduled_tasks.sql").read_text, encoding="utf-8"
        )
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("SET LOCAL lock_timeout = '10s'")
            await conn.execute("SELECT pg_advisory_xact_lock(824567129)")
            await conn.execute(SQL(cast(LiteralString, ddl)))

    @staticmethod
    async def _replay(
        conn: AsyncConnection[dict[str, Any]], user_id: int, key: str
    ) -> dict[str, Any] | None:
        # Serialize email send/cancel per user with a transaction advisory lock instead of
        # locking the shared app_users row (which would block profile/auth writes).
        lock_id = int.from_bytes(
            hashlib.sha256(f"email-user:{user_id}".encode()).digest()[:8], "big", signed=True
        )
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_id,))
        owner = await (
            await conn.execute(
                "SELECT id FROM app_users WHERE id = %s AND is_delete = 0",
                (user_id,),
            )
        ).fetchone()
        if not owner:
            raise LookupError("Email account unavailable")
        return await (
            await conn.execute(
                """SELECT id, status, send_at, request_hash, cancellation_key
                   FROM email_scheduled_tasks
                   WHERE user_id = %s AND is_delete = 0
                     AND (idempotency_key = %s OR cancellation_key = %s)""",
                (user_id, key, key),
            )
        ).fetchone()

    async def reserve(
        self,
        user_id: int,
        key: str,
        request_hash: str,
        content: EmailContent,
        send_at: datetime | None,
    ) -> EmailSendResult | None:
        """Only a new immediate reservation returns None and may initiate SMTP."""
        async with self.pool.connection() as conn, conn.transaction():
            existing = await self._replay(conn, user_id, key)
            if existing:
                if existing["request_hash"] == request_hash:
                    if existing["status"] == "scheduled":
                        return EmailSendResult(status="scheduled", send_at=existing["send_at"])
                    if existing["status"] == "sent":
                        return EmailSendResult(status="duplicate")
                return EmailSendResult(status="unknown")
            count = await (
                await conn.execute(
                    """SELECT COUNT(*) AS total FROM email_scheduled_tasks
                       WHERE user_id = %s AND is_delete = 0
                         AND create_time > CURRENT_TIMESTAMP - INTERVAL '24 hours'""",
                    (user_id,),
                )
            ).fetchone()
            if not count or count["total"] >= 10:
                raise EmailQuotaExceeded
            await conn.execute(
                """INSERT INTO email_scheduled_tasks (
                       user_id, idempotency_key, request_hash, send_at, subject, body,
                       status, create_by, update_by
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    user_id,
                    key,
                    request_hash,
                    send_at,
                    content.subject if send_at else None,
                    content.body if send_at else None,
                    "scheduled" if send_at else "unknown",
                    user_id,
                    user_id,
                ),
            )
            return EmailSendResult(status="scheduled", send_at=send_at) if send_at else None

    async def list_scheduled(
        self, user_id: int, limit: int, now: datetime
    ) -> list[ScheduledEmailSummary]:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """SELECT id, send_at FROM email_scheduled_tasks
                       WHERE user_id = %s AND is_delete = 0 AND status = 'scheduled'
                         AND send_at > %s - INTERVAL '24 hours'
                       ORDER BY create_time DESC, id DESC LIMIT %s""",
                    (user_id, now, limit),
                )
            ).fetchall()
        return [ScheduledEmailSummary.model_validate(row) for row in rows]

    async def list_recent(
        self, user_id: int, limit: int, now: datetime
    ) -> list[RecentEmailSummary]:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """SELECT id, status, send_at, update_time FROM email_scheduled_tasks
                       WHERE user_id = %s AND is_delete = 0
                         AND create_time > %s - INTERVAL '24 hours'
                       ORDER BY create_time DESC, id DESC LIMIT %s""",
                    (user_id, now, limit),
                )
            ).fetchall()
        return [RecentEmailSummary.model_validate(row) for row in rows]

    async def cancel_scheduled(self, user_id: int, task_id: int, key: str) -> bool:
        async with self.pool.connection() as conn, conn.transaction():
            existing = await self._replay(conn, user_id, key)
            if existing:
                return existing["id"] == task_id and existing["cancellation_key"] == key
            result = await conn.execute(
                """UPDATE email_scheduled_tasks
                   SET status = 'cancelled', cancellation_key = %s, subject = NULL, body = NULL,
                       update_by = %s, update_time = CURRENT_TIMESTAMP
                   WHERE id = %s AND user_id = %s AND is_delete = 0 AND status = 'scheduled'""",
                (key, user_id, task_id, user_id),
            )
            return result.rowcount == 1

    async def claim_due(self, now: datetime) -> dict[str, Any] | None:
        # Claim and clear the payload before SMTP. A crash after commit must never resend it.
        async with self.pool.connection() as conn:
            return await (
                await conn.execute(
                    """WITH due AS (
                           SELECT t.id, t.subject, t.body, u.email
                           FROM email_scheduled_tasks t
                           LEFT JOIN app_users u ON u.id = t.user_id AND u.is_delete = 0
                           WHERE t.is_delete = 0 AND t.status = 'scheduled' AND t.send_at <= %s
                           ORDER BY t.send_at, t.id LIMIT 1 FOR UPDATE OF t SKIP LOCKED
                       )
                       UPDATE email_scheduled_tasks t
                       SET status = CASE WHEN due.email IS NULL
                           OR t.send_at <= %s - INTERVAL '24 hours' THEN 'discarded'
                           ELSE 'unknown' END,
                           subject = NULL, body = NULL, update_by = %s,
                           update_time = CURRENT_TIMESTAMP
                       FROM due WHERE t.id = due.id AND t.is_delete = 0
                       RETURNING t.user_id, t.idempotency_key, t.send_at, t.status,
                                 due.email, due.subject, due.body""",
                    (now, now, self.service_account_id),
                )
            ).fetchone()

    async def mark_sent(self, user_id: int, key: str) -> bool:
        async with self.pool.connection() as conn:
            result = await conn.execute(
                """UPDATE email_scheduled_tasks
                   SET status = 'sent', update_by = %s, update_time = CURRENT_TIMESTAMP
                   WHERE user_id = %s AND idempotency_key = %s
                     AND is_delete = 0 AND status = 'unknown'""",
                (self.service_account_id, user_id, key),
            )
            return result.rowcount == 1
