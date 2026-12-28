"""Read filtered Langfuse feedback and reuse configured human review queues."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from logging import getLogger
from math import isfinite
from typing import Any

from langfuse.api.annotation_queues import AnnotationQueueObjectType
from pydantic import Field

from evaluations.schemas import EvalDatasetFile, EvalDatasetItem

logger = getLogger(__name__)
_STARS = "human-feedback-stars"
_SUCCESS = {"turn_succeeded", "email_job_ok", "map_tool_ok", "tts_succeeded"}
_QUALITY = {"voice_ux", "quality", "helpfulness", "correctness", "feedback"}
_LEVELS = {"DEBUG": 0, "DEFAULT": 1, "WARNING": 2, "ERROR": 3}


class HarvestedCandidates(EvalDatasetFile):
    """A candidate export may be empty. An executable evaluation dataset may not."""

    items: list[EvalDatasetItem]
    matched_count: int = Field(default=0, exclude=True)
    unmatched_trace_count: int = Field(default=0, exclude=True)


def _quality(name: str) -> bool:
    return name in _QUALITY or name.endswith(("_ok", "_succeeded", "_quality", "_score", "_valid"))


def numeric_scores(trace: dict[str, Any]) -> Iterator[tuple[str, float]]:
    for score in trace.get("scores") or ():
        if not isinstance(score, dict):
            continue
        name, value = score.get("name"), score.get("value")
        if not isinstance(name, str) or not isinstance(value, int | float) or not isfinite(value):
            continue
        if name in {_STARS, "user_interrupted"} or _quality(name):
            yield name, float(value)


@dataclass(frozen=True)
class HarvestFilters:
    human_low_stars: bool
    only_failures: bool
    max_score: float | None
    interrupted_only: bool

    def __post_init__(self) -> None:
        if self.max_score is not None:
            if not isfinite(self.max_score):
                raise ValueError("max_score must be finite")
            if self.human_low_stars:
                raise ValueError("Use human_low_stars separately from max_score")

    @property
    def requires_score(self) -> bool:
        return self.human_low_stars or (self.max_score is not None and not self.only_failures)

    def targets_scores(self, scores: list[dict[str, Any]]) -> bool:
        if not (self.requires_score or self.only_failures or self.interrupted_only):
            return False
        return self.matches({"scores": scores})

    def matches(self, trace: dict[str, Any]) -> bool:
        scores = list(numeric_scores(trace))
        if self.human_low_stars and not any(
            name == _STARS and value in (0.2, 0.4) for name, value in scores
        ):
            return False
        interrupted = bool(trace.get("interrupted")) or any(
            name == "user_interrupted" and value >= 1 for name, value in scores
        )
        if self.interrupted_only and not interrupted:
            return False
        low_score = self.human_low_stars or (
            self.max_score is not None
            and any(_quality(name) and value <= self.max_score for name, value in scores)
        )
        if self.only_failures:
            failed = str(trace.get("level")).upper() in {"WARNING", "ERROR"} or any(
                name in _SUCCESS and value == 0 for name, value in scores
            )
            return failed or interrupted or low_score
        return self.max_score is None or low_score


def _cursor_rows(method: Callable[..., Any], **params: Any) -> Iterator[Any]:
    cursor = None
    seen: set[str] = set()
    while True:
        page = method(limit=100, cursor=cursor, **params)
        yield from page.data
        cursor = page.meta.cursor
        if not cursor:
            return
        if not isinstance(cursor, str) or cursor in seen:
            raise RuntimeError("Invalid Langfuse cursor")
        seen.add(cursor)


def _scores_by_trace(
    api: Any, filters: HarvestFilters, start: datetime, end: datetime
) -> tuple[dict[str, list[dict[str, Any]]], set[str], int]:
    params: dict[str, Any] = {"fields": "subject", "from_timestamp": start, "to_timestamp": end}
    if filters.human_low_stars and not filters.interrupted_only:
        params.update(name=_STARS, data_type="NUMERIC", value_min=0.2, value_max=0.4)
    by_trace: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    unresolved = 0
    for score in _cursor_rows(api.scores_v3.get_many_v3, **params):
        subject = score.subject
        if subject is not None and subject.kind not in ("trace", "observation"):
            continue
        if (
            score.id in seen
            or not isinstance(score.value, int | float)
            or not isfinite(score.value)
        ):
            continue
        if score.name not in {_STARS, "user_interrupted"} and not _quality(score.name):
            continue
        seen.add(score.id)
        value = {"name": score.name, "value": score.value}
        trace_id = None
        if subject is not None:
            trace_id = subject.id if subject.kind == "trace" else subject.trace_id
        if trace_id:
            by_trace.setdefault(trace_id, []).append(value)
        elif filters.targets_scores([value]):
            unresolved += 1
    return by_trace, seen, unresolved


def _collect_observations(
    api: Any,
    traces: dict[str, dict[str, Any]],
    *,
    include_redacted_io: bool,
    **query: Any,
) -> None:
    fields = "core,basic,metrics,trace_context"
    if include_redacted_io:
        fields += ",io"
    for obs in _cursor_rows(api.observations.get_many, fields=fields, **query):
        trace_id = obs.trace_id
        if not trace_id or trace_id != query.get("trace_id", trace_id):
            continue
        trace = traces.setdefault(trace_id, {"id": trace_id, "tags": [], "level": "DEFAULT"})
        level = str(obs.level or "DEFAULT")
        if _LEVELS.get(level, 0) > _LEVELS[trace["level"]]:
            trace["level"] = level
        if obs.tags:
            trace["tags"] = list(dict.fromkeys([*trace["tags"], *obs.tags]))
        if getattr(obs, "name", None) == "voice.barge_in":
            trace["interrupted"] = True
        root = not obs.parent_observation_id
        if root or "latency_ms" not in trace:
            latency = obs.latency
            if latency is None and obs.end_time and obs.start_time:
                latency = (obs.end_time - obs.start_time).total_seconds()
            trace["latency_ms"] = round(max(0, latency or 0) * 1000, 1)
        # Child inputs may contain system prompts, tool results or retrieved memories.
        if root and include_redacted_io:
            trace["input"], trace["output"] = obs.input, obs.output


def fetch_traces(
    client: Any,
    filters: HarvestFilters,
    *,
    from_timestamp: datetime | None,
    to_timestamp: datetime | None,
    include_redacted_io: bool,
) -> tuple[list[dict[str, Any]], int]:
    end = to_timestamp or datetime.now(UTC)
    start = from_timestamp or end - timedelta(days=1)
    if start.utcoffset() is None or end.utcoffset() is None or start >= end:
        raise ValueError("Expected an increasing timestamp range with explicit time zones")
    if client is None:
        raise RuntimeError("Langfuse is unavailable for harvesting")
    traces: dict[str, dict[str, Any]] = {}
    try:
        api = client.api
        scores, seen_score_ids, unmatched = _scores_by_trace(api, filters, start, end)
        if not filters.requires_score:
            _collect_observations(
                api,
                traces,
                from_start_time=start,
                to_start_time=end,
                include_redacted_io=include_redacted_io,
            )
        # A user may rate a conversation from before the score window.
        for trace_id, values in scores.items():
            if trace_id not in traces:
                if filters.human_low_stars and filters.interrupted_only:
                    if not any(s["name"] == _STARS and s["value"] in (0.2, 0.4) for s in values):
                        continue
                    if not any(s["name"] == "user_interrupted" and s["value"] >= 1 for s in values):
                        for score in _cursor_rows(
                            api.scores_v3.get_many_v3,
                            fields="subject",
                            trace_id=trace_id,
                            name="user_interrupted",
                        ):
                            subject = score.subject
                            if subject is not None and subject.kind not in ("trace", "observation"):
                                continue
                            subject_trace_id = (
                                subject.id
                                if subject is not None and subject.kind == "trace"
                                else subject.trace_id
                                if subject is not None
                                else None
                            )
                            if (
                                subject_trace_id != trace_id
                                or score.id in seen_score_ids
                                or not isinstance(score.value, int | float)
                                or not isfinite(score.value)
                            ):
                                continue
                            seen_score_ids.add(score.id)
                            values.append({"name": score.name, "value": score.value})
                    _collect_observations(
                        api, traces, trace_id=trace_id, include_redacted_io=include_redacted_io
                    )
                    if trace_id not in traces:
                        if filters.targets_scores(values):
                            unmatched += 1
                        continue
                else:
                    if not filters.targets_scores(values):
                        continue
                    _collect_observations(
                        api, traces, trace_id=trace_id, include_redacted_io=include_redacted_io
                    )
                    if trace_id not in traces:
                        unmatched += 1
                        continue
            traces[trace_id]["scores"] = values
    except Exception as exc:
        raise RuntimeError(f"Langfuse harvest query failed ({type(exc).__name__})") from None
    return list(traces.values()), unmatched


def _queue_rows(method: Callable[..., Any], *args: str) -> Iterator[Any]:
    page = 1
    while True:
        response = method(*args, page=page, limit=50)
        yield from response.data
        if page >= response.meta.total_pages:
            return
        page += 1


def enqueue_traces(client: Any, queue_name: str, trace_ids: list[str]) -> set[str]:
    if not trace_ids:
        return set()
    try:
        api = client.api.annotation_queues
        queues = [
            queue for queue in _queue_rows(api.list_queues) if queue_name in (queue.id, queue.name)
        ]
        if len(queues) != 1 or not queues[0].score_config_ids:
            logger.warning("Expected one existing annotation queue with a scoring configuration")
            return set()
        queue_id = queues[0].id
        existing = {
            item.object_id
            for item in _queue_rows(api.list_queue_items, queue_id)
            if item.object_type == AnnotationQueueObjectType.TRACE
        }
    except Exception as exc:
        logger.warning("Annotation queue lookup failed error_type=%s", type(exc).__name__)
        return set()
    enqueued = existing.intersection(trace_ids)
    for trace_id in trace_ids:
        if trace_id in enqueued:
            continue
        try:
            item = api.create_queue_item(
                queue_id, object_id=trace_id, object_type=AnnotationQueueObjectType.TRACE
            )
            if (
                item.queue_id == queue_id
                and item.object_id == trace_id
                and item.object_type == "TRACE"
            ):
                enqueued.add(trace_id)
        except Exception as exc:
            logger.warning("Annotation queue item failed error_type=%s", type(exc).__name__)
    return enqueued
