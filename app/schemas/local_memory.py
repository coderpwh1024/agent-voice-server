"""Bounded device-owned memory references and stateless extraction proposals."""

from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

LocalMemoryText = Annotated[
    str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=1000)
]
LayeredMemoryCategory = Literal["profile", "person", "project", "episode", "procedure"]
MemoryFactKey = Literal[
    "preferred_name", "response_style", "home_city", "preference", "status", "decision"
]
MemoryTopic = Literal["image", "video", "email", "project", "other"]
MemoryProcedureDomain = Literal["image", "video", "email", "chat", "general"]
MemoryProcedure = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_]{0,63}$",
    ),
]
IMAGE_REVIEW_FIRST_TEXT = "生成图片前先给我看画面方案，明确要求直接生成时再提交。"


class LocalMemoryReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    category: LayeredMemoryCategory
    text: LocalMemoryText
    procedure_key: MemoryProcedure | None = None
    procedure_domain: MemoryProcedureDomain | None = None
    fact_key: MemoryFactKey | None = None
    subject: str | None = Field(default=None, min_length=1, max_length=60)
    scope: str | None = Field(default=None, min_length=1, max_length=64)
    topic: MemoryTopic | None = None
    event_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_procedure(self) -> "LocalMemoryReference":
        if (self.category == "procedure") != (self.procedure_key is not None):
            raise ValueError("Memory procedure does not match the category")
        if self.procedure_domain is not None and self.category != "procedure":
            raise ValueError("Only procedures have a procedure domain")
        if self.event_at is not None and self.category != "episode":
            raise ValueError("Only episodes have an event date")
        return self


class LocalMemoryContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(default=0, ge=0)
    epoch: int = Field(default=0, ge=0)
    epoch_known: bool = True
    context_status: Literal["ok", "timeout", "unavailable"] = "ok"
    total_count: int = Field(default=0, ge=0)
    memories: list[LocalMemoryReference] = Field(default_factory=list, max_length=8)
    core_memories: list[LocalMemoryReference] = Field(default_factory=list, max_length=6)
    active_procedures: list[LocalMemoryReference] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def validate_budget(self) -> "LocalMemoryContext":
        if sum(len(item.text) for item in self.memories) > 3000:
            raise ValueError("Local memory context exceeds 3000 characters")
        if sum(len(item.text) for item in self.core_memories) > 1500:
            raise ValueError("Local core memories exceed 1500 characters")
        if sum(len(item.text) for item in self.active_procedures) > 1500:
            raise ValueError("Local active procedures exceed 1500 characters")
        if len({item.id for item in self.memories}) != len(self.memories):
            raise ValueError("Local memory references must be distinct")
        if len({item.id for item in self.core_memories}) != len(self.core_memories):
            raise ValueError("Local core memory references must be distinct")
        if len({item.id for item in self.active_procedures}) != len(self.active_procedures):
            raise ValueError("Local active procedure references must be distinct")
        for item in self.core_memories:
            if item.category not in {"profile", "person", "project"}:
                raise ValueError("Core memory slot accepts semantic items only")
        for item in self.active_procedures:
            if item.category != "procedure":
                raise ValueError("Procedure slot accepts procedure items only")
        return self

    def all_references(self) -> list[LocalMemoryReference]:
        """Merge dedicated core/procedure slots and recalled references without duplicates."""
        merged: dict[UUID, LocalMemoryReference] = {}
        for item in (*self.core_memories, *self.active_procedures, *self.memories):
            merged.setdefault(item.id, item)
        return list(merged.values())

    def all_procedures(self) -> list[LocalMemoryReference]:
        return [item for item in self.all_references() if item.category == "procedure"]


class LocalMemoryExtractionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: UUID
    text: str = Field(min_length=1, max_length=6000)
    occurred_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    utc_offset_minutes: int = Field(default=0, ge=-840, le=840)
    context: LocalMemoryContext = Field(default_factory=LocalMemoryContext)
    version: Literal[1, 2, 3] = 1


class LocalMemoryProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["add", "update", "delete", "clear"]
    category: LayeredMemoryCategory
    text: str = Field(default="", max_length=1000)
    evidence: str = Field(min_length=1, max_length=6000)
    target_id: UUID | None = None
    requires_confirmation: bool = True
    fact_key: MemoryFactKey | None = Field(default=None, exclude_if=lambda value: value is None)
    subject: str | None = Field(
        default=None, min_length=1, max_length=60, exclude_if=lambda value: value is None
    )
    scope: str | None = Field(
        default=None, min_length=1, max_length=64, exclude_if=lambda value: value is None
    )
    aliases: list[str] = Field(
        default_factory=list, max_length=5, exclude_if=lambda value: not value
    )
    topic: MemoryTopic | None = Field(default=None, exclude_if=lambda value: value is None)
    event_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    valid_from: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    procedure_key: MemoryProcedure | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    procedure_domain: MemoryProcedureDomain | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_action(self) -> "LocalMemoryProposal":
        if self.action in {"add", "update"} and not self.text.strip():
            raise ValueError("Memory text is required")
        if (self.action in {"update", "delete"}) != (self.target_id is not None):
            raise ValueError("Memory target does not match the operation")
        if self.action in {"delete", "clear"}:
            self.requires_confirmation = True
        if self.category == "procedure":
            if self.action not in {"add", "update"} or self.procedure_key is None:
                raise ValueError("A procedure must specify a valid action and procedure key")
        elif self.procedure_key is not None or self.procedure_domain is not None:
            raise ValueError("Memory procedure does not match the category")
        if self.fact_key is not None and self.category in {"episode", "procedure"}:
            raise ValueError("Only facts have stable fact keys")
        if self.event_at is not None and self.category != "episode":
            raise ValueError("Only episodes have an event date")
        return self


class LocalMemoryProposals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposals: list[LocalMemoryProposal] = Field(default_factory=list, max_length=6)


class LocalMemoryExtractionResult(LocalMemoryProposals):
    source_id: UUID
    revision: int
    epoch: int
    status: Literal["proposed", "no_change"]
