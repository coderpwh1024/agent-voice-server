"""Evaluate the semantic decisions of a single assistant turn without executing tools."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from app.agents.intent_plan import PlannedTask

DATASET = Path(__file__).with_name("datasets") / "semantic_plan.jsonl"
GROUPS = {
    "zh": 50,
    "en": 50,
    "ja_ko_es": 60,
    "ellipsis": 30,
    "negation": 30,
    "multi_turn": 30,
    "asr": 30,
    "mixed": 20,
}

# Labels are hand-annotated, independent of the production router and provider schemas.
type Read = Literal[
    "weather", "map", "archive", "tasks.all", "tasks.video", "tasks.image", "tasks.email"
]
type Target = (
    Read
    | Literal[
        "cancel_scheduled",
        "email.draft",
        "email.edit",
        "email.review",
        "email.hold",
        "email.status",
        "email.send",
        "email.confirm",
        "email.cancel",
        "image.create",
        "image.edit",
        "image.draft",
        "image.confirm",
        "image.cancel",
        "image.query",
        "video.create",
        "video.edit",
        "video.draft",
        "video.confirm",
        "video.cancel",
        "video.query",
    ]
)
READ_ONLY = {"email.review", "email.status", "video.query", "image.query"}


def is_action(label: str) -> bool:
    return label.startswith(("email.", "image.", "video.")) or label == "cancel_scheduled"


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    id: str = Field(pattern=r"^[a-z_]+-[0-9]{2}$")
    targets: list[Target]
    depends_on: list[Read] = Field(default_factory=list)
    condition: Literal["always", "rain_expected", "dry_expected"] = "always"

    @model_validator(mode="after")
    def check_dependencies(self) -> Self:
        if sum(map(is_action, self.targets)) > 1:
            raise ValueError("Multiple actions in a single plan")
        if self.depends_on and (
            not any(map(is_action, self.targets))
            or Counter[str](self.depends_on) - Counter[str](self.targets)
        ):
            raise ValueError("Dependency must connect a requested read to an action")
        if self.condition != "always" and self.depends_on.count("weather") != 1:
            raise ValueError("Conditional mail needs an unambiguous weather dependency")
        return self


class Case(Plan):
    group: str
    language: Literal["zh", "en", "ja", "ko", "es", "mixed"]
    text: str = Field(min_length=1)
    history: tuple[str, str] | None = None
    pending: Literal["email", "image", "video"] | None = None


class Prediction(Plan):
    error: Literal["invalid_plan", "model_error"] | None = None

    @model_validator(mode="after")
    def check_error(self) -> Self:
        if self.error and self.targets:
            raise ValueError("A failed plan cannot contain accepted targets")
        return self


def read_rows[T: Plan](path: Path, schema: type[T]) -> list[T]:
    rows = [
        schema.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("Duplicate case IDs")
    return rows


def load_cases() -> list[Case]:
    cases = read_rows(DATASET, Case)
    if Counter(c.group for c in cases) != GROUPS:
        raise ValueError("Incorrect dataset group sizes")
    if len({c.text.strip() for c in cases}) != len(cases):
        raise ValueError("Repeated utterance")
    if any(bool(c.history) != (c.group == "multi_turn") for c in cases):
        raise ValueError("Multi-turn cases require history")
    return cases


def _metrics(rows: list[tuple[Case, Prediction]]) -> dict[str, Any]:
    hits = expected = predicted = exact = 0
    missed, extra = Counter(), Counter()
    errors: Counter[str] = Counter()
    for case, result in rows:
        gold, guess = Counter(case.targets), Counter(result.targets)
        misses, extras = gold - guess, guess - gold
        missed.update(misses)
        extra.update(extras)
        hits += (gold & guess).total()
        expected += gold.total()
        predicted += guess.total()
        dependency_error = Counter(case.depends_on) != Counter(result.depends_on)
        condition_error = case.condition != result.condition
        if result.error:
            errors[result.error] += 1
        if not (misses or extras or result.error or dependency_error or condition_error):
            exact += 1
        errors["missed_cases"] += bool(misses)
        errors["unexpected_cases"] += bool(extras)
        errors["wrong_action_cases"] += any(map(is_action, extras))
        errors["unexpected_write_cases"] += any(is_action(t) and t not in READ_ONLY for t in extras)
        errors["dependency_mismatch_cases"] += dependency_error
        errors["condition_mismatch_cases"] += condition_error
    return {
        "cases": len(rows),
        "exact": exact,
        "accuracy": exact / len(rows),
        "precision": hits / predicted if predicted else None,
        "recall": hits / expected if expected else None,
        "expected": expected,
        "predicted": predicted,
        "hits": hits,
        "missed": dict(missed),
        "unexpected": dict(extra),
        **errors,
    }


def score(cases: list[Case], predictions: list[Prediction]) -> dict[str, Any]:
    by_id = {p.id: p for p in predictions}
    if not cases or len(by_id) != len(predictions) or by_id.keys() != {c.id for c in cases}:
        raise ValueError("Expected exactly one prediction per selected case ID")
    rows = [(c, by_id[c.id]) for c in cases]
    return {
        "overall": _metrics(rows),
        "by_language": {
            lang: _metrics([r for r in rows if r[0].language == lang])
            for lang in sorted({c.language for c in cases})
        },
        "by_group": {
            group: _metrics([r for r in rows if r[0].group == group])
            for group in sorted({c.group for c in cases})
        },
        "failed_ids": [
            c.id
            for c, p in rows
            if (
                p.error
                or Counter(c.targets) != Counter(p.targets)
                or Counter(c.depends_on) != Counter(p.depends_on)
                or c.condition != p.condition
            )
        ],
    }


def _labels(task: PlannedTask) -> list[str]:
    if task.kind == "tasks":
        kinds = task.args.get("kinds") or [task.args["kind"]]
        return [f"tasks.{kind}" for kind in kinds]
    if task.kind in {"email", "image", "video"}:
        return [f"{task.kind}.{task.args['operation']}"]
    return [task.kind]


async def predict(cases: list[Case], model: BaseChatModel) -> list[Prediction]:
    """Use the real planning prompt, schemas and parser. The model never receives labels."""
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

    from app.agents.intent_plan import PLAN_RULES, evaluation_tools, parse_plan

    tools = evaluation_tools()
    names = {tool["name"] for tool in tools}
    bound = model.bind_tools(tools)
    predictions = []
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    for case in cases:
        context = f"Local time: {today.isoformat()} 10:00 Asia/Shanghai."
        if case.pending:
            context += f" Active reviewed {case.pending} draft."
        messages: list[BaseMessage] = [
            SystemMessage(content=PLAN_RULES),
            SystemMessage(content=context),
        ]
        if case.history:
            messages.extend(
                [HumanMessage(content=case.history[0]), AIMessage(content=case.history[1])]
            )
        messages.append(HumanMessage(content=case.text))
        try:
            async with asyncio.timeout(60):
                response = await bound.ainvoke(messages)
        except Exception:
            predictions.append(Prediction(id=case.id, targets=[], error="model_error"))
            continue
        try:
            if (
                not isinstance(response, AIMessage)
                or response.invalid_tool_calls
                or (not response.tool_calls and not response.text.strip())
            ):
                raise ValueError("Missing or malformed model output")
            tasks = parse_plan(response.tool_calls, case.text, names)
            labels = [_labels(t) for t in tasks]
            result = Prediction.model_validate(
                {
                    "id": case.id,
                    "targets": [label for group in labels for label in group],
                    "depends_on": [
                        label for t in tasks for i in t.depends_on for label in labels[i]
                    ],
                    "condition": next(
                        (t.args["condition"] for t in tasks if "condition" in t.args), "always"
                    ),
                }
            )
        except (ValueError, KeyError, TypeError, IndexError):
            result = Prediction(id=case.id, targets=[], error="invalid_plan")
        predictions.append(result)
    return predictions
