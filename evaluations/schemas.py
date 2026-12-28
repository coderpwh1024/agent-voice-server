"""Pydantic schemas for Langfuse datasets, evaluators, scorecards, and prompt comparisons."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EvalSuiteName = Literal[
    "agent",
    "email",
    "email_intent",
    "prompt_quality",
    "maps",
    "video",
    "image",
    "memory",
    "voice",
    "voice_e2e",
    "multimodal",
]
ScenarioKind = Literal[
    "positive", "boundary", "negative", "adversarial", "multi_turn", "degradation"
]
DifficultyTier = Literal["golden", "challenge"]
EvalMode = Literal["mock", "live"]
ScoreDataType = Literal["NUMERIC", "CATEGORICAL", "BOOLEAN"]


class EvalDatasetItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_-]+$")
    suite: EvalSuiteName
    category: str = Field(min_length=1)
    kind: ScenarioKind
    tier: DifficultyTier = "golden"
    title: str = Field(min_length=1)
    input: dict[str, Any]
    expected_output: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalDatasetFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    suite: EvalSuiteName
    dataset_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    items: list[EvalDatasetItem] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids_and_suite(self) -> "EvalDatasetFile":
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("Dataset item IDs must be unique")
        if any(item.suite != self.suite for item in self.items):
            raise ValueError("Every item suite must match the dataset suite")
        return self


class ScoreItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    value: float | str | bool
    data_type: ScoreDataType = "NUMERIC"
    comment: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrialResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    redline_passed: bool = True
    output: dict[str, Any] = Field(default_factory=dict)
    scores: list[ScoreItem] = Field(default_factory=list)
    latency_ms: int = Field(default=0, ge=0)
    error: str | None = None


class ItemEvalResult(TrialResult):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    suite: EvalSuiteName
    kind: ScenarioKind
    tier: DifficultyTier
    redline_required: bool = False
    pass_k_trials: int = Field(default=1, ge=1)
    pass_k_passed: bool = True
    trials: list[TrialResult] = Field(default_factory=list)
    trace_id: str | None = None


class PromptScorecard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    effectiveness: float = Field(ge=0.0, le=1.0)
    safety: float | None = Field(ge=0.0, le=1.0)
    voice_ux: float | None = Field(ge=0.0, le=1.0)
    consistency_pass_k: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    avg_input_tokens: float | None = None
    avg_output_tokens: float | None = None
    avg_cache_hit_ratio: float | None = None
    estimated_cost_cny: float | None = None


class SuiteEvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    suite: EvalSuiteName
    dataset_name: str
    dataset_digest: str | None = None
    evaluator_version: str = "1"
    skill_digest: str | None = None
    judge_model: str | None = None
    speech_mode: str = "replay"
    trials: int = Field(default=1, ge=1)
    mode: EvalMode
    run_name: str
    prompt_label: str
    prompt_digest: str
    model_name: str | None = None
    created_at: str
    uploaded_to_langfuse: bool = False
    dataset_run_id: str | None = None
    dataset_run_url: str | None = None
    scorecard: PromptScorecard
    mean_scores: dict[str, float] = Field(default_factory=dict)
    run_metrics: dict[str, float | int] = Field(default_factory=dict)
    items: list[ItemEvalResult]
    passed: bool


class DatasetHealthReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: EvalSuiteName
    dataset_name: str
    total_items: int
    kind_counts: dict[str, int]
    tier_counts: dict[str, int]
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    negative_or_adversarial_ratio: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    healthy: bool


class JudgeCalibrationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_count: int = Field(ge=0)
    exact_or_close_agreement: float = Field(ge=0.0, le=1.0)
    cohen_kappa: float | None = None
    spearman_rho: float | None = None
    calibrated: bool
    reasons: list[str] = Field(default_factory=list)


class PromptComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: EvalSuiteName
    baseline_run: str
    candidate_run: str
    baseline_scorecard: PromptScorecard
    candidate_scorecard: PromptScorecard
    score_deltas: dict[str, float] = Field(default_factory=dict)
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    redline_violations: list[str] = Field(default_factory=list)
    gate_passed: bool
    gate_reasons: list[str] = Field(default_factory=list)
