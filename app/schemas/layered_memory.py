"""Schemas for cloud hierarchical long-term memory, procedures, recall and reflection."""

import logging
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

MemoryLayer = Literal["core_profile", "semantic_entity", "episodic", "procedural", "digest"]
LayeredCategory = Literal["profile", "person", "project", "episode", "procedure", "digest"]
MemoryAttribution = Literal[
    "user_explicit",
    "user_implied",
    "assistant_observed",
    "external_tool",
    "reflection",
]
ProcedureDomain = Literal["image", "video", "email", "chat", "general"]
MemoryFactKey = Literal[
    "preferred_name", "response_style", "home_city", "preference", "status", "decision"
]
MemoryTopic = Literal["image", "video", "email", "project", "other"]
IntentStatus = Literal["none", "planned", "active", "completed", "cancelled"]
MemoryUserId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
NonEmptyMemoryText = Annotated[
    str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000)
]
ScopeName = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9:_-]+$",
    ),
]


class LayeredMemoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    user_id: str = Field(min_length=1, max_length=128)
    layer: MemoryLayer
    category: LayeredCategory
    scope: ScopeName = "global"
    text: NonEmptyMemoryText
    evidence: str | None = Field(default=None, max_length=2000)
    subject: str | None = Field(default=None, min_length=1, max_length=80)
    aliases: list[str] = Field(default_factory=list, max_length=8)
    fact_key: MemoryFactKey | None = None
    topic: MemoryTopic | None = None
    procedure_key: str | None = Field(default=None, min_length=1, max_length=64)
    procedure_domain: ProcedureDomain | None = None
    enabled: bool = True
    requires_confirmation: bool = False
    attribution: MemoryAttribution = "user_explicit"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reinforcement_count: int = Field(default=1, ge=1)
    intent_status: IntentStatus = "none"
    task_ref: str | None = Field(default=None, max_length=128)
    source_thread_id: str | None = Field(default=None, max_length=128)
    source_turn_id: str | None = Field(default=None, max_length=128)
    event_at: AwareDatetime | None = None
    valid_from: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    valid_to: AwareDatetime | None = None
    superseded_by: UUID | None = None
    ingested_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    revision: int = Field(default=1, ge=1)
    is_deleted: bool = False

    @model_validator(mode="after")
    def validate_layer_fields(self) -> "LayeredMemoryItem":
        if self.layer == "procedural":
            if self.category != "procedure" or not self.procedure_key:
                raise ValueError(
                    "Procedural memory items require category='procedure' and procedure_key"
                )
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to cannot precede valid_from")
        return self

    @property
    def is_active(self) -> bool:
        return not self.is_deleted and self.valid_to is None


class LayeredMemoryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer: MemoryLayer
    category: LayeredCategory
    scope: ScopeName = "global"
    text: NonEmptyMemoryText
    evidence: str | None = Field(default=None, max_length=2000)
    subject: str | None = Field(default=None, min_length=1, max_length=80)
    aliases: list[str] = Field(default_factory=list, max_length=8)
    fact_key: MemoryFactKey | None = None
    topic: MemoryTopic | None = None
    procedure_key: str | None = Field(default=None, min_length=1, max_length=64)
    procedure_domain: ProcedureDomain | None = None
    enabled: bool = True
    requires_confirmation: bool = False
    attribution: MemoryAttribution = "user_explicit"
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    intent_status: IntentStatus = "none"
    task_ref: str | None = Field(default=None, max_length=128)
    source_thread_id: str | None = Field(default=None, max_length=128)
    source_turn_id: str | None = Field(default=None, max_length=128)
    event_at: AwareDatetime | None = None
    valid_from: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_create_fields(self) -> "LayeredMemoryCreate":
        if self.layer == "procedural":
            if self.category != "procedure" or not self.procedure_key:
                raise ValueError(
                    "Procedural memory items require category='procedure' and procedure_key"
                )
        elif self.category == "procedure" or self.procedure_key is not None:
            raise ValueError("Only procedural layer items may specify procedure fields")
        if self.layer == "episodic" and self.category != "episode":
            raise ValueError("Episodic memory items require category='episode'")
        if self.layer == "digest" and self.category != "digest":
            raise ValueError("Digest memory items require category='digest'")
        return self


class LayeredMemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: NonEmptyMemoryText | None = None
    scope: ScopeName | None = None
    subject: str | None = Field(default=None, min_length=1, max_length=80)
    aliases: list[str] | None = Field(default=None, max_length=8)
    fact_key: MemoryFactKey | None = None
    topic: MemoryTopic | None = None
    enabled: bool | None = None
    requires_confirmation: bool | None = None
    intent_status: IntentStatus | None = None
    expected_revision: int | None = Field(default=None, ge=1)


class LayeredMemoryLayerStat(BaseModel):
    layer: MemoryLayer
    active_count: int = Field(ge=0)
    inactive_count: int = Field(ge=0)
    pending_confirmation_count: int = Field(ge=0)
    latest_updated_at: AwareDatetime | None = None


class LayeredMemorySummary(BaseModel):
    total_active: int = Field(ge=0)
    total_inactive: int = Field(ge=0)
    pending_procedures: int = Field(ge=0)
    layers: list[LayeredMemoryLayerStat]
    scopes: list[str]
    reflection_enabled: bool
    archive_recall_enabled: bool
    vector_enabled: bool


class LayeredMemoryList(BaseModel):
    items: list[LayeredMemoryItem]
    total: int = Field(ge=0)
    layer_counts: dict[MemoryLayer, int] = Field(default_factory=dict)


class LayeredMemoryLineage(BaseModel):
    current: LayeredMemoryItem
    history: list[LayeredMemoryItem]


class LayeredMemoryDeleteResult(BaseModel):
    deleted_count: int = Field(ge=0)


class LayeredMemoryRecallContext(BaseModel):
    """Turn-scoped bounded memories retrieved from the hierarchical cloud store."""

    core_profile: list[LayeredMemoryItem] = Field(default_factory=list)
    entities: list[LayeredMemoryItem] = Field(default_factory=list)
    episodes: list[LayeredMemoryItem] = Field(default_factory=list)
    digests: list[LayeredMemoryItem] = Field(default_factory=list)
    procedures: list[LayeredMemoryItem] = Field(default_factory=list)
    superseded_facts: list[LayeredMemoryItem] = Field(default_factory=list)
    status: Literal["available", "disabled", "timeout", "failed"] = "available"
    cache_hit: bool = False
    duration_ms: int = 0

    def has_context(self) -> bool:
        return bool(
            self.core_profile
            or self.entities
            or self.episodes
            or self.digests
            or self.superseded_facts
        )


class ArchiveRecallHit(BaseModel):
    source_kind: Literal["episode", "digest", "superseded_fact", "chat_record"]
    source_id: str
    content: str
    scope: str | None = None
    subject: str | None = None
    event_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    source_thread_id: str | None = None
    score: float | None = None


class ArchiveRecallResult(BaseModel):
    status: Literal["found", "empty", "restricted", "timeout", "failed"]
    query: str
    hits: list[ArchiveRecallHit] = Field(default_factory=list)
    duration_ms: int = 0
    note: str | None = None


class ReflectionCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer: Literal["core_profile", "semantic_entity", "episodic", "procedural", "digest"]
    category: LayeredCategory
    scope: ScopeName = "global"
    text: NonEmptyMemoryText
    evidence: str = Field(min_length=1, max_length=1000)
    subject: str | None = Field(default=None, min_length=1, max_length=80)
    aliases: list[str] = Field(default_factory=list, max_length=6)
    fact_key: MemoryFactKey | None = None
    topic: MemoryTopic | None = None
    procedure_key: str | None = Field(default=None, min_length=1, max_length=64)
    procedure_domain: ProcedureDomain | None = None
    intent_status: IntentStatus = "none"
    event_at: AwareDatetime | None = None
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    durable: bool = True

    @field_validator(
        "subject", "procedure_key", "fact_key", "topic", "procedure_domain", mode="before"
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            return None
        return value

    @field_validator("aliases", mode="before")
    @classmethod
    def _normalize_aliases(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, list):
            return [item.strip() for item in value if isinstance(item, str) and item.strip()][:6]
        return value

    @field_validator("scope", mode="before")
    @classmethod
    def _normalize_scope(cls, value: Any) -> Any:
        if value is None or (
            isinstance(value, str) and value.strip().lower() in {"", "none", "null"}
        ):
            return "global"
        return value

    @field_validator("intent_status", mode="before")
    @classmethod
    def _normalize_intent_status(cls, value: Any) -> Any:
        if value is None or (
            isinstance(value, str) and value.strip().lower() in {"", "none", "null"}
        ):
            return "none"
        return value

    @field_validator("event_at", mode="before")
    @classmethod
    def _normalize_event_at(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        if isinstance(value, str):
            text = value.strip()
            if not text or text.lower() in {"none", "null"}:
                return None
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError:
                return None
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
        return value


class ReflectionProposalBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[ReflectionCandidate] = Field(default_factory=list, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def _isolate_invalid_candidates(cls, raw: Any) -> Any:
        """Keep valid reflection candidates when a single LLM row fails schema checks."""
        if not isinstance(raw, dict):
            return raw
        items = raw.get("candidates")
        if items is None:
            return {**raw, "candidates": []}
        if not isinstance(items, list):
            return raw
        valid: list[ReflectionCandidate] = []
        for item in items:
            if len(valid) >= 8:
                break
            if isinstance(item, ReflectionCandidate):
                valid.append(item)
                continue
            try:
                valid.append(ReflectionCandidate.model_validate(item))
            except ValidationError as exc:
                logger.debug(
                    "Skipped invalid reflection candidate error_count=%d", exc.error_count()
                )
        return {**raw, "candidates": valid}


class ReflectionRunResult(BaseModel):
    status: Literal["completed", "skipped", "disabled", "failed"]
    promoted: int = 0
    superseded: int = 0
    episodes_added: int = 0
    procedures_proposed: int = 0
    digests_updated: int = 0
    duration_ms: int = 0
