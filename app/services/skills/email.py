"""Email skill delivery and replay protection independent of HTTP transport."""

import asyncio
import hashlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from psycopg import Error as PostgresError
from pydantic import EmailStr, TypeAdapter, ValidationError

from app.core.circuit_breaker import get_breaker
from app.core.evaluation_evidence import current_evidence
from app.core.observability import langfuse_observation
from app.core.settings import settings
from app.repositories.email import EmailQuotaExceeded, EmailRepository
from app.schemas import UserProfile
from app.schemas.email_skill import (
    EmailContent,
    EmailSendResult,
    RecentEmailSummary,
    ScheduledEmailSummary,
    validate_send_at,
)

logger = logging.getLogger(__name__)
_EMAIL_ADDRESS = TypeAdapter(EmailStr)


class EmailDeliveryError(Exception):
    pass


def _key(user_id: int, request_id: str) -> str:
    if not request_id.strip():
        raise ValueError("Missing email request ID")
    return hashlib.sha256(f"{user_id}:{request_id}".encode()).hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC)


class EmailSkillUnavailable(RuntimeError):
    pass


class EmailSkillUserUnavailable(EmailSkillUnavailable):
    pass


class EmailSkillRateLimited(RuntimeError):
    pass


class EmailUsers(Protocol):
    async def get_by_id(self, user_id: int) -> UserProfile | None: ...


class EmailSender(Protocol):
    async def send_email(self, email: str, subject: str, body: str) -> None: ...


class EmailSkillService:
    def __init__(
        self,
        users: EmailUsers,
        sender: EmailSender,
        tasks: EmailRepository,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.users = users
        self.sender = sender
        self.tasks = tasks
        self.clock = clock

    async def _user(self, user_id: str) -> UserProfile:
        if (
            not user_id.isascii()
            or not user_id.isdigit()
            or len(user_id) > 19
            or not 0 < int(user_id) < 2**63
        ):
            raise EmailSkillUserUnavailable("A registered signed-in user is required")
        try:
            user = await self.users.get_by_id(int(user_id))
        except (PostgresError, OSError) as exc:
            logger.warning("Email skill user lookup unavailable error_type=%s", type(exc).__name__)
            raise EmailSkillUnavailable("User lookup is unavailable") from None
        if user is None or user.id != int(user_id):
            raise EmailSkillUserUnavailable("The signed-in user is unavailable")
        return user

    async def list_scheduled(self, user_id: str, limit: int = 20) -> list[ScheduledEmailSummary]:
        user = await self._user(user_id)
        try:
            return await self.tasks.list_scheduled(user.id, max(1, min(limit, 20)), self.clock())
        except (PostgresError, OSError):
            raise EmailSkillUnavailable("Email queue unavailable") from None

    async def list_recent(self, user_id: str, limit: int = 5) -> list[RecentEmailSummary]:
        user = await self._user(user_id)
        try:
            return await self.tasks.list_recent(user.id, max(1, min(limit, 10)), self.clock())
        except (PostgresError, OSError):
            raise EmailSkillUnavailable("Email queue unavailable") from None

    async def cancel_scheduled(self, user_id: str, task_id: int, *, request_id: str) -> bool:
        if not 0 < task_id < 2**63:
            return False
        user = await self._user(user_id)
        try:
            return await self.tasks.cancel_scheduled(user.id, task_id, _key(user.id, request_id))
        except (LookupError, PostgresError, OSError):
            raise EmailSkillUnavailable("Email cancellation unavailable") from None

    async def send(
        self,
        user_id: str,
        request_id: str,
        content: EmailContent,
        *,
        send_at: datetime | None = None,
    ) -> EmailSendResult:
        with langfuse_observation(
            "email.send",
            as_type="tool",
            enabled=settings.LANGFUSE_TRACE_ASYNC_JOBS,
            user_id=user_id,
            tags=["skill:email", "email:scheduled" if send_at is not None else "email:immediate"],
            input={
                "scheduled": send_at is not None,
                "subject_chars": len(content.subject),
                "body_chars": len(content.body),
            },
        ) as obs:
            result = await self._send(user_id, request_id, content, send_at=send_at)
            if evidence := current_evidence():
                fields = [
                    key
                    for key, present in (
                        ("subject", bool(content.subject.strip())),
                        ("body", bool(content.body.strip())),
                        ("send_at", send_at is not None),
                    )
                    if present
                ]
                evidence.email(result.status, fields=fields)
            obs.update(
                output={
                    "status": result.status,
                    "send_at": result.send_at.isoformat() if result.send_at else None,
                },
                level="WARNING" if result.status == "unknown" else "DEFAULT",
            )
            obs.online_score(
                "email_job_ok", result.status in {"sent", "scheduled"}, trace_level=True
            )
            return result

    async def _send(
        self,
        user_id: str,
        request_id: str,
        content: EmailContent,
        *,
        send_at: datetime | None = None,
    ) -> EmailSendResult:
        if send_at is not None:
            send_at = validate_send_at(send_at, self.clock())
        user = await self._user(user_id)
        if send_at is not None:
            send_at = validate_send_at(send_at, self.clock())
        key = _key(user.id, request_id)
        canonical = content.model_dump_json() + (send_at.isoformat() if send_at else "")
        request_hash = hashlib.sha256(canonical.encode()).hexdigest()
        breaker = get_breaker("smtp")
        if send_at is None and not breaker.allow():
            raise EmailSkillUnavailable("Email delivery temporarily unavailable")
        try:
            try:
                result = await self.tasks.reserve(user.id, key, request_hash, content, send_at)
            except EmailQuotaExceeded:
                raise EmailSkillRateLimited("Daily email limit reached") from None
            except (PostgresError, LookupError, OSError) as exc:
                logger.warning("Email reservation unavailable error_type=%s", type(exc).__name__)
                raise EmailSkillUnavailable("Email replay protection unavailable") from None
            if result is not None:
                logger.info("Email reservation trace=%s status=%s", key[:12], result.status)
                return result
            if send_at is not None:
                raise EmailSkillUnavailable("Missing email scheduling receipt")
            return await self._deliver(user.id, str(user.email), content, key)
        finally:
            if send_at is None:
                breaker.release()

    async def _deliver(
        self,
        user_id: int,
        recipient: str,
        content: EmailContent,
        key: str,
    ) -> EmailSendResult:
        trace = key[:12]
        breaker = get_breaker("smtp")
        logger.info("Email skill sending trace=%s", trace)
        with langfuse_observation(
            "email.deliver",
            as_type="tool",
            enabled=settings.LANGFUSE_TRACE_ASYNC_JOBS,
            tags=["skill:email", "email:smtp"],
            metadata={
                "trace_key": trace,
                "subject_chars": len(content.subject),
                "body_chars": len(content.body),
            },
        ) as obs:
            try:
                try:
                    await self.sender.send_email(recipient, content.subject, content.body)
                except (EmailDeliveryError, OSError):
                    breaker.failure()
                    raise
                breaker.success()
                if not await self.tasks.mark_sent(user_id, key):
                    obs.update(output={"status": "unknown"}, level="WARNING")
                    return EmailSendResult(status="unknown")
            except asyncio.CancelledError:
                logger.warning("Email skill cancelled; delivery may have completed trace=%s", trace)
                raise
            except (EmailDeliveryError, PostgresError, OSError) as exc:
                logger.warning(
                    "Email skill delivery uncertain trace=%s error_type=%s",
                    trace,
                    type(exc).__name__,
                )
                obs.update(output={"status": "unknown"}, level="WARNING")
                return EmailSendResult(status="unknown")
            logger.info("Email skill sent trace=%s", trace)
            obs.update(output={"status": "sent"})
            return EmailSendResult(status="sent")

    async def process_due(self) -> int:
        processed = 0
        breaker = get_breaker("smtp")
        for _ in range(10):
            if not breaker.allow():
                break
            try:
                row = await self.tasks.claim_due(self.clock())
                if row is None:
                    break
                processed += 1
                if row["status"] == "discarded":
                    continue
                try:
                    content = EmailContent(subject=row["subject"], body=row["body"])
                    recipient = _EMAIL_ADDRESS.validate_python(row["email"])
                except ValidationError:
                    logger.warning("Invalid scheduled email, delivery suppressed")
                    continue
                key = row["idempotency_key"]
                with langfuse_observation(
                    "email.scheduled_due",
                    as_type="tool",
                    enabled=settings.LANGFUSE_TRACE_ASYNC_JOBS,
                    user_id=str(row["user_id"]),
                    tags=["skill:email", "email:scheduler"],
                    metadata={"trace_key": key[:12], "send_at": row["send_at"].isoformat()},
                ) as obs:
                    result = await self._deliver(row["user_id"], recipient, content, key)
                    obs.update(output={"status": result.status})
            finally:
                breaker.release()
        return processed

    async def run_scheduler(self) -> None:
        logger.info("Email scheduler started")
        try:
            while True:
                try:
                    await self.process_due()
                except Exception as exc:
                    logger.warning(
                        "Email scheduler iteration failed error_type=%s", type(exc).__name__
                    )
                await asyncio.sleep(1)
        finally:
            logger.info("Email scheduler stopped")


_service: EmailSkillService | None = None


def get_email_skill_service() -> EmailSkillService | None:
    return _service


def set_email_skill_service(service: EmailSkillService | None) -> None:
    global _service
    _service = service
