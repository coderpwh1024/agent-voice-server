"""Turn-local, opt-in evidence. Only allowlisted facts may outlive the current call."""

import json
import logging
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from app.core.observability import record_online_score, update_current_observation_metadata

logger = logging.getLogger(__name__)

_STYLES = {
    "表达偏好为精简": r"(?:简短|简洁|简明)(?:地?回答|地?回复)?|(?:回答|回复)(?:尽量|要)?(?:简短|简洁)",
    "表达偏好为详细": r"详细(?:地?回答|地?回复)?|(?:回答|回复)(?:尽量|要)?详细",
    "答复语言为中文": r"(?:用|使用)?中文(?:回答|回复)|说中文",
    "答复语言为英文": r"(?:用|使用)?英文(?:回答|回复)|说英语",
    "格式偏好为分点列举": r"(?:分点|分条)(?:回答|回复|列出)",
}
_EMAIL = {
    "sent": "已向注册邮箱提交发送，未经收件确认",
    "scheduled": "已登记定时发送，尚未证实投递",
    "duplicate": "已识别重复请求，本次未重复发送",
    "unknown": "未能确认发送结果",
}
EMAIL_DRAFT_PREFIX = "邮件草稿："
_MAP_TOOLS = {
    "maps_weather",
    "maps_geo",
    "maps_regeocode",
    "maps_text_search",
    "maps_around_search",
    "maps_search_detail",
    "maps_distance",
    "maps_direction_driving",
    "maps_direction_walking",
    "maps_direction_bicycling",
    "maps_bicycling",
    "maps_direction_transit_integrated",
}
_MAP_ARGS = ("city", "address", "keywords", "location", "origin", "origins", "destination")
_ARCHIVE_ARGS = ("query", "topic", "scope", "layer", "limit")
_EMAIL_FIELDS = ("subject", "body", "send_at")
_WEATHER = {"晴", "多云", "阴", "晴转多云", "小雨", "中雨", "大雨", "雷阵雨", "雪", "雾"}

DIRECT_REPLY = "主回答未选择应用工具（不含平台内置搜索）"
MAP_AVAILABLE = "地图工具可选"
FIRST_TURN = "提示词无前一轮"
HAS_HISTORY = "提示词有前文"
NO_MEMORY = "提示词未提供长期记忆"
NO_WRITE = "本轮未安排记忆写入"
NO_MEMORY_WRITTEN = "后台反思已完成且本轮未写入记忆"
SCOPE_LABELS = {
    DIRECT_REPLY,
    MAP_AVAILABLE,
    FIRST_TURN,
    HAS_HISTORY,
    NO_MEMORY,
    NO_WRITE,
    NO_MEMORY_WRITTEN,
}


def _style(text: object) -> str | None:
    if not isinstance(text, str) or len(text) > 80:
        return None
    phrase = re.sub(
        r"^(?:请)?(?:记住[，, ]*)?(?:用户|我)?(?:更)?(?:偏好|喜欢|希望)?(?:以后|今后)?",
        "",
        text.strip(" 。！!"),
    )
    return next((key for key, pattern in _STYLES.items() if re.fullmatch(pattern, phrase)), None)


def _object(text: object) -> dict[str, Any]:
    if not isinstance(text, str) or len(text) > 32_000:
        return {}
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _weather_facts(body: dict) -> list[str]:
    facts = []
    day = body.get("date")
    prefix = ""
    if isinstance(day, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
        try:
            prefix = f"{date.fromisoformat(day)}@"
        except ValueError:
            return []
    for key in ("weather", "dayweather", "nightweather"):
        weather = body.get(key)
        if isinstance(weather, str) and weather in _WEATHER:
            facts.append(f"{prefix}{key}={weather}")
    for key in ("temperature", "daytemp", "nighttemp"):
        value = body.get(key)
        if isinstance(value, str | int) and re.fullmatch(r"-?[0-9]{1,2}", str(value)):
            facts.append(f"{prefix}{key}={int(value)}℃")
    return facts


def _map_facts(name: str, body: dict) -> list[str]:
    if name == "maps_weather":
        rows = body.get("forecasts")
        if isinstance(rows, list):
            if len(rows) != 1 or not isinstance(rows[0], dict):
                return []
            body = rows[0]
        casts = body.get("casts")
        if not isinstance(casts, list):
            return _weather_facts(body)
        return [
            fact
            for row in casts[:7]
            if isinstance(row, dict)
            for fact in _weather_facts(row)
            if "@" in fact
        ]
    if name == "maps_distance" or name.startswith("maps_direction_") or name == "maps_bicycling":
        return [
            f"{key}={value}"
            for key in ("distance_m", "duration_s")
            if type(value := body.get(key)) is int and 0 <= value <= 10_000_000
        ]
    return []


_Index = Annotated[int, Field(ge=0, lt=4, strict=True)]


class _TaskResult(BaseModel):
    """No provider arguments, user text, record IDs or model explanations."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    index: _Index
    kind: Literal[
        "weather", "map", "archive", "tasks", "image", "video", "email", "cancel_scheduled"
    ]
    status: Literal[
        "completed",
        "condition_unmet",
        "pending_confirmation",
        "failed",
        "partial",
        "invalid",
        "blocked",
        "omitted",
        "pending",
    ]
    depends_on: tuple[_Index, ...] = Field(max_length=3)
    order: _Index | None


_PLAN = TypeAdapter(Annotated[list[_TaskResult], Field(min_length=1, max_length=4)])


def plan_diagnostics(plan: str) -> dict[str, int]:
    """Report observed execution gaps only. A consistent plan does not prove intent recall."""
    try:
        steps = _PLAN.validate_json(plan)
    except ValidationError:
        raise ValueError("Invalid task execution record") from None
    by_index = {step.index: step for step in steps}
    missing = set(by_index) != set(range(len(steps)))
    unverified = False
    out_of_order = False
    for step in steps:
        if step.status in {"pending", "pending_confirmation"}:
            unverified = True
        if step.status == "completed" and step.order is None:
            unverified = True
        for index in step.depends_on:
            prior = by_index.get(index)
            if prior is None:
                missing = True
            elif step.status == "completed" and prior.status != "completed":
                out_of_order = True
            elif prior.order is None:
                unverified = True
            elif step.order is not None and step.order <= prior.order:
                out_of_order = True
    statuses = [step.status for step in steps]
    return {
        "plan_task_count": len(steps),
        "plan_incomplete": int(
            missing
            or out_of_order
            or any(
                status in {"failed", "partial", "invalid", "blocked", "omitted"}
                for status in statuses
            )
        ),
        "plan_dependency_error": int(out_of_order),
        "plan_unverified": int(unverified),
        "plan_invalid_calls": statuses.count("invalid"),
    }


class EvaluationEvidence:
    """One context per turn. Background reflection inherits this object via copy_context."""

    def __init__(
        self,
        on_finish: Callable[[str, "EvaluationEvidence"], None] | None = None,
        on_saved: Callable[["EvaluationEvidence"], None] | None = None,
    ) -> None:
        self.executor_model: str | None = None
        self._facts: dict[str, list[str]] = {}
        self._scope: list[str] = []
        self._plan: list[_TaskResult] = []
        self._complete = False
        self.reflection_scheduled = False
        self.reflection_completed_empty = False
        self._on_finish = on_finish
        self._on_saved = on_saved

    def plan(
        self,
        kind: str,
        status: str,
        *,
        index: int,
        depends_on: Sequence[int] = (),
        order: int | None = None,
    ) -> None:
        if len(self._plan) >= 4:
            return
        try:
            row = _TaskResult.model_validate(
                {
                    "index": index,
                    "kind": kind,
                    "status": "completed" if status == "succeeded" else status,
                    "depends_on": tuple(depends_on),
                    "order": order,
                }
            )
        except (TypeError, ValidationError):
            logger.warning("Skipped invalid task evaluation evidence")
            return
        self._plan.append(row)

    @property
    def plan_results(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            step.model_dump(mode="json") for step in sorted(self._plan, key=lambda s: s.index)
        )

    def snapshot(self) -> dict[str, str]:
        data = {key: "；".join(values) for key, values in self._facts.items()}
        if self._plan:
            data["plan"] = json.dumps(self.plan_results, separators=(",", ":"))
        return data

    def direct_reply(self, *, maps_available: bool) -> None:
        # This callback belongs only to the initial agent decision, never its tool follow-up.
        self._scope.append(DIRECT_REPLY)
        if maps_available:
            self._scope.append(MAP_AVAILABLE)

    def complete(self) -> None:
        self._complete = True

    def reflection_finished(self, *, wrote: bool) -> None:
        if not wrote and "memory_saved" not in self._facts:
            self.reflection_completed_empty = True

    def judge_snapshot(self) -> dict[str, str]:
        result = self.snapshot()
        if self._complete:
            labels = list(self._scope)
            if not self.reflection_scheduled and "memory_saved" not in result:
                labels.append(NO_WRITE)
            elif self.reflection_completed_empty and "memory_saved" not in result:
                labels.append(NO_MEMORY_WRITTEN)
            if labels:
                result["scope"] = "；".join(labels)
        return result

    def on_late_save(self, user: str, callback: Callable[["EvaluationEvidence"], None]) -> None:
        # Retain no follow-up callback unless this turn can produce a matching preference.
        if "memory_saved" not in self._facts and _style(user) and self._on_saved is None:
            self._on_saved = callback

    def prompt(
        self, previous: object, facts: Iterable[str], *, has_other_memory: bool = False
    ) -> None:
        self._scope.append(FIRST_TURN if previous is None else HAS_HISTORY)
        if not facts and not has_other_memory:
            self._scope.append(NO_MEMORY)
        if style := _style(previous):
            self._facts["context"] = [f"前一轮要求，{style}"]
        styles = dict.fromkeys(style for text in facts if (style := _style(text)))
        if styles:
            self._facts["memory"] = [f"已提供的记忆，{style}" for style in styles]

    def archive(self, output: object, *, args: dict[str, Any] | None = None) -> None:
        # A later archive read supersedes the initial prompt's negative evidence.
        if NO_MEMORY in self._scope:
            self._scope.remove(NO_MEMORY)
        result = _object(output)
        status = result.get("status")
        hits = result.get("hits")
        if args is not None and status in {"found", "empty"}:
            fields = ",".join(
                key
                for key in _ARCHIVE_ARGS
                if (isinstance(args.get(key), str) and args[key].strip())
                or (type(args.get(key)) is int and args[key] > 0)
            )
            hit_count = min(len(hits), 20) if status == "found" and isinstance(hits, list) else 0
            self._facts.setdefault("tool_result", []).append(
                f"recall_memory_archive，仅核实参数名({fields})，未核实检索内容，status={status}，hits={hit_count}"
            )
        if status != "found" or not isinstance(hits, list):
            return
        for hit in hits[:8]:
            if isinstance(hit, dict) and (style := _style(hit.get("content"))):
                self._facts.setdefault("memory", []).append(f"历史记录，未确认仍有效，{style}")

    def saved(self, text: str, latest_user: str) -> None:
        # Reflection may promote facts from up to twelve messages before this turn.
        style = _style(text)
        if style and style == _style(latest_user):
            self._facts["memory_saved"] = [f"已写入当前用户的有效偏好，{style}"]
            callback, self._on_saved = self._on_saved, None
            if callback:
                try:
                    callback(self)
                except Exception:
                    logger.warning("Skipped memory evaluation notification")

    def email(self, status: str, *, fields: Sequence[str] = ()) -> None:
        if status not in _EMAIL:
            return
        valid = [key for key in _EMAIL_FIELDS if key in fields]
        if valid:
            self._facts.setdefault("tool_result", []).append(
                f"email.send，仅核实参数名({','.join(valid)})，{_EMAIL[status]}"
            )
        else:
            self._facts.setdefault("tool_result", []).append(f"email.send，{_EMAIL[status]}")

    def email_draft(
        self,
        *,
        had_subject: bool,
        had_body: bool,
        has_subject: bool,
        has_body: bool,
        needs_time: bool,
        had_draft: bool = False,
    ) -> None:
        flags = (had_subject, had_body, has_subject, has_body, needs_time, had_draft)
        if any(type(flag) is not bool for flag in flags):
            return
        before = (("主题", had_subject), ("正文", had_body))
        after = (("主题", has_subject), ("正文", has_body))
        missing = (("主题", not has_subject), ("正文", not has_body), ("发送时间", needs_time))
        prior = "、".join(name for name, present in before if present)
        if not prior and had_draft:
            prior = "起草中"
        present = "、".join(name for name, exists in after if exists)
        needed = "、".join(name for name, required in missing if required) or "无"
        # A draft records field presence only. It is never a send result or authorization.
        parts: list[str] = []
        if prior:
            parts.append(f"原有={prior}")
        if present:
            parts.append(f"现有={present}")
        parts.append(f"待补={needed}")
        self._facts["context"] = [f"{EMAIL_DRAFT_PREFIX}{'，'.join(parts)}"]

    def map_result(self, name: str, args: dict, content: object) -> None:
        if name not in _MAP_TOOLS:
            return
        body = _object(_object(content).get("untrusted_map_result"))
        fields = ",".join(
            key for key in _MAP_ARGS if isinstance(args.get(key), str) and args[key].strip()
        )
        summary = [name, f"仅核实参数名({fields})，未核实地点或参数值"]
        if name == "maps_weather":
            today = datetime.now(UTC).astimezone(timezone(timedelta(hours=8))).date()
            summary.append(f"查询当天={today}")
        summary.extend(_map_facts(name, body))
        self._facts.setdefault("tool_result", []).append("，".join(summary))

    def finish(self, reply: str) -> None:
        callback, self._on_finish = self._on_finish, None
        if callback and reply:
            try:
                callback(reply, self)
            except Exception:
                logger.warning("Skipped turn evaluation notification")


_CURRENT: ContextVar[EvaluationEvidence | None] = ContextVar("evaluation_evidence", default=None)


def current_evidence() -> EvaluationEvidence | None:
    return _CURRENT.get()


@contextmanager
def plan_evidence() -> Iterator[EvaluationEvidence]:
    # Without an online judge only the bounded execution fields are collected.
    evidence = current_evidence() or EvaluationEvidence()
    yield evidence
    if plan := evidence.snapshot().get("plan"):
        metrics = plan_diagnostics(plan)
        update_current_observation_metadata({"task_execution": evidence.plan_results, **metrics})
        for name, value in metrics.items():
            record_online_score(name, value)


@contextmanager
def capture_evidence(
    *,
    enabled: bool = False,
    on_finish: Callable[[str, EvaluationEvidence], None] | None = None,
    on_saved: Callable[[EvaluationEvidence], None] | None = None,
) -> Iterator[EvaluationEvidence]:
    evidence = EvaluationEvidence(on_finish, on_saved) if enabled else EvaluationEvidence()
    token = _CURRENT.set(evidence if enabled else None)
    try:
        yield evidence
    finally:
        # A cancelled request may have already scheduled a background reflection.
        evidence._on_finish = None
        _CURRENT.reset(token)
