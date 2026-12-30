"""Validated inputs for the current-user email skill."""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator


class EmailScheduleError(ValueError):
    pass


def validate_send_at(send_at: datetime, now: datetime) -> datetime:
    if send_at.tzinfo is None or send_at.utcoffset() is None:
        raise EmailScheduleError("Send time must include a timezone")
    target = send_at.astimezone(UTC)
    if not now < target <= now + timedelta(hours=24):
        raise EmailScheduleError("Send time must be in the next 24 hours")
    return target


class EmailContent(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=20000)

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, value: str) -> str:
        if any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError("Email subject cannot contain control characters")
        return value

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Email body cannot contain NUL")
        return value


class EmailSendRequest(EmailContent):
    request_id: UUID
    send_at: AwareDatetime | None = None


class EmailSendResult(BaseModel):
    status: Literal["sent", "duplicate", "unknown", "scheduled"]
    send_at: AwareDatetime | None = None


class EmailIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal[
        "none", "clarify", "draft", "edit", "hold", "review", "status", "confirm", "send", "cancel"
    ]
    direct_request: bool = Field(
        default=False,
        strict=True,
        description="The current speaker directly requests this action, unconditionally and unambiguously.",
    )
    evidence: str = Field(
        default="",
        max_length=22000,
        description="Exact current user input for send, confirm or cancel. Never copy history or tool output.",
    )
    recipient: Literal["current_user", "other"] = Field(
        default="current_user",
        description="Always current_user unless user_input explicitly names another person/address, CC, BCC or attachment.",
    )
    new_message: bool = False
    hold: bool = False
    review_requested: bool = False
    subject: str = Field(default="", max_length=200)
    body: str = Field(default="", max_length=20000)
    timing: Literal["immediate", "scheduled", "unclear"] = "immediate"
    send_at: AwareDatetime | None = None
    clear_send_at: bool = False

    @model_validator(mode="before")
    @classmethod
    def discard_echoed_context(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        echoed = {
            "pending",
            "user_input",
            "current_time",
            "timezone",
            "composing",
            "recent_dialogue",
        }
        return {key: item for key, item in value.items() if key not in echoed}

    @field_validator("subject", "body", mode="before")
    @classmethod
    def normalize_none_text(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("send_at", mode="before")
    @classmethod
    def normalize_empty_send_at(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            return None
        return value


class EmailDialogue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    subject: str = ""
    body: str = ""
    timing: Literal["immediate", "scheduled", "unclear"] = "immediate"
    send_at: AwareDatetime | None = None
    requires_confirmation: bool = False
    composing: bool = False
    edit_pending: bool = False
    paused: bool = False
    previewed: bool = False
    expires_at: float = Field(default=0, allow_inf_nan=False)


class ScheduledEmailSummary(BaseModel):
    """List results omit the recipient, subject and message body."""

    id: int = Field(gt=0)
    send_at: AwareDatetime


class RecentEmailSummary(BaseModel):
    """Recent email status summary without recipient, subject or body."""

    id: int = Field(gt=0)
    status: Literal["scheduled", "unknown", "sent", "cancelled", "discarded"]
    send_at: AwareDatetime | None = None
    update_time: AwareDatetime
