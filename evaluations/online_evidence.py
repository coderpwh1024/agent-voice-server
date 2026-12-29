"""Store only bounded verdicts alongside their trace so later rounds can be rescored."""

import json
from itertools import batched
from typing import Any

from app.core.judge_config import ONLINE_JUDGE_MODELS
from evaluations.harvest import _cursor_rows
from evaluations.scorecard import _digest

_KEY = "voice_marks_v1"
_PROOFS = "voice_evidence_v1"
_FIELDS = (
    "user",
    "answer",
    "context",
    "reference",
    "tool_result",
    "memory",
    "memory_saved",
    "scope",
    "plan",
)
_PENDING = "voice_pending_v1"
_DISPUTED = "voice_disputed_v1"
GAP_REASONS = {
    "missing_source": "缺少可核验的参考答案或执行证据",
    "missing_context": "缺少可核验的前文",
    "missing_tool": "缺少可核验的工具调用或参数",
    "missing_memory": "缺少可核验的记忆内容",
    "missing_write": "没有本轮记忆写入结果，可能仍在异步处理",
    "unanswered": "裁判未返回该题结论",
    "insufficient": "裁判认为现有证据不足",
    "invalid_quote": "裁判引用与原始证据不符",
    "unsupported": "证据不足以支撑该项判定",
    "conflict": "判定存在冲突，需人工核对",
    "invalid_mark": "裁判返回的分值与状态不一致",
    "in_progress": "任务尚未完成，等待执行结果",
    "incomplete_plan": "任务存在遗漏、失败或依赖次序问题，无法确认全部交付",
    "unverified_plan": "任务尚待确认或缺少执行证据",
}


def check_task_completion(grades: dict, metrics: dict) -> None:
    """Execution evidence can contradict full delivery but cannot establish it."""
    completion = grades.get("task.result")
    if not completion or completion.get("score") != 1:
        return
    if (
        metrics.get("plan_incomplete")
        or metrics.get("plan_dependency_error")
        or metrics.get("plan_invalid_calls")
        or any(
            grades.get(key, {}).get("status") == "missed"
            or (grades.get(key, {}).get("score") is not None and grades[key]["score"] < 1)
            for key in ("orchestration.order", "orchestration.count", "skill.selection")
        )
    ):
        gap = "incomplete_plan"
    elif metrics.get("plan_unverified"):
        gap = "unverified_plan"
    else:
        return
    grades["task.result"] = {
        "source": completion["source"],
        "status": "pending",
        "score": None,
        "gap": gap,
        "reason": GAP_REASONS[gap],
    }


def _check_completion(grades: dict) -> None:
    """Late evidence can arrive in either order. Keep the disputed grade for review only."""
    completion = grades.get("task.result", {})
    if completion.get("score") == 1 and any(
        grades.get(key, {}).get("score") == 0 or grades.get(key, {}).get("status") == "missed"
        for key in ("quality.correct", "intent.main", "task.honesty", "skill.selection")
    ):
        grades["task.result"] = {
            "source": "llm",
            "status": "pending",
            "score": None,
            "gap": "conflict",
            "reason": GAP_REASONS["conflict"],
            "disputed": completion,
        }
    check_task_completion(grades, {})


def merge_judgments(prior: dict, incoming: dict, expected: set[str]) -> dict:
    """Late evidence fills unanswered questions without regrading settled decisions."""
    result = {tid: dict(grades) for tid, grades in prior.items()}
    for tid, grades in incoming.items():
        if tid not in expected:
            continue
        merged = result.setdefault(tid, {})
        for code, grade in grades.items():
            if code not in merged or (
                merged[code].get("status") == "pending" and "disputed" not in merged[code]
            ):
                merged[code] = grade
        _check_completion(merged)
    return result


def verdict_metadata(mark: dict) -> dict[str, str]:
    """Only stable model identifiers and verified field names may accompany a mark."""
    model = mark.get("judge_model")
    evidence = mark.get("evidence")
    if (
        mark.get("source") != "llm"
        or not isinstance(model, str)
        or model not in ONLINE_JUDGE_MODELS
        or not isinstance(evidence, str)
    ):
        return {}
    fields = evidence.split("、")
    if fields[:2] != ["user", "answer"] or fields != [f for f in _FIELDS if f in fields]:
        return {}
    return {"judge_model": model, "evidence_version": _PROOFS, "evidence_fields": evidence}


def judgment_metadata(card: dict) -> dict[str, str]:
    """No excerpts, messages, provider output or free-form explanations."""
    marks = {}
    gaps = {}
    proofs = {}
    disputed = {}
    for area in card["sections"]:
        if area["id"] not in {"business", "tools"}:
            continue
        for subject in area["subjects"]:
            for q in subject["questions"]:
                mark = q["machine"]
                if mark["source"] != "llm":
                    continue
                if mark["status"] == "pending":
                    gap = mark.get("gap")
                    prior = mark.get("disputed")
                    if isinstance(prior, dict) and prior.get("source") == "llm":
                        score = prior.get("score")
                        if score is not None and type(score) in (int, float) and 0 <= score <= 1:
                            gap = "conflict"
                            held: list[float | str] = [score]
                            if proof := verdict_metadata(prior):
                                held.extend((proof["judge_model"], proof["evidence_fields"]))
                            disputed[q["id"]] = held
                    if isinstance(gap, str) and gap in GAP_REASONS:
                        gaps[q["id"]] = gap
                    continue
                marks[q["id"]] = mark["score"] if mark["status"] == "graded" else mark["status"]
                if proof := verdict_metadata(mark):
                    proofs[q["id"]] = [proof["judge_model"], proof["evidence_fields"]]
    metadata = {}
    if marks or gaps:
        metadata[_KEY] = json.dumps(marks, allow_nan=False, separators=(",", ":"))
    if gaps:
        metadata[_PENDING] = json.dumps(gaps, separators=(",", ":"))
    if disputed:
        metadata[_DISPUTED] = json.dumps(disputed, allow_nan=False, separators=(",", ":"))
    if proofs:
        metadata[_PROOFS] = json.dumps(proofs, ensure_ascii=False, separators=(",", ":"))
    return metadata


def read_judgments(sdk: Any, trace_ids: list[str], config: dict) -> dict:
    """Allow only the application's own per-trace status scores for the active rubric."""
    digest = _digest(config)
    ids = {
        q["id"]
        for area in config["sections"]
        if area["id"] in {"business", "tools"}
        for subject in area["subjects"]
        for q in subject["questions"]
    }
    output = {}
    for group in batched(trace_ids, 30):
        for score in _cursor_rows(
            sdk.api.scores_v3.get_many_v3,
            fields="subject,details",
            name="card_status",
            source="API",
            data_type="CATEGORICAL",
            trace_id=",".join(group),
        ):
            if not score.subject or score.subject.kind != "trace":
                continue
            tid = score.subject.id
            meta = score.metadata or {}
            if (
                tid not in group
                or score.name != "card_status"
                or score.source != "API"
                or score.data_type != "CATEGORICAL"
                or meta.get("scorecard_digest") != digest
                or _KEY not in meta
            ):
                continue
            saved = meta[_KEY]
            marks = json.loads(saved) if isinstance(saved, str) else saved
            if not isinstance(marks, dict) or marks.keys() - ids or tid in output:
                raise ValueError("Incompatible stored judgments")
            saved_proofs = meta.get(_PROOFS, {})
            proofs = json.loads(saved_proofs) if isinstance(saved_proofs, str) else saved_proofs
            if not isinstance(proofs, dict) or proofs.keys() - marks.keys():
                raise ValueError("Incompatible stored evidence")
            saved_gaps = meta.get(_PENDING, {})
            gaps = json.loads(saved_gaps) if isinstance(saved_gaps, str) else saved_gaps
            if not isinstance(gaps, dict) or gaps.keys() - ids or gaps.keys() & marks.keys():
                raise ValueError("Incompatible stored gaps")
            held = meta.get(_DISPUTED, {})
            disputes = json.loads(held) if isinstance(held, str) else held
            if not isinstance(disputes, dict):
                raise ValueError("Invalid stored disputed verdict")
            disputed = {}
            proofs = dict(proofs)
            for code, values in disputes.items():
                if (
                    gaps.get(code) != "conflict"
                    or not isinstance(values, list)
                    or len(values) not in (1, 3)
                    or type(values[0]) not in (float, int)
                    or not 0 <= values[0] <= 1
                ):
                    raise ValueError("Invalid stored disputed verdict")
                disputed[code] = values[0]
                if len(values) == 3:
                    proofs[code] = values[1:]
            result: dict[str, dict] = {}
            for code, gap in gaps.items():
                if not isinstance(gap, str) or gap not in GAP_REASONS:
                    raise ValueError("Unknown evidence gap")
                result[code] = {
                    "source": "llm",
                    "status": "pending",
                    "gap": gap,
                    "reason": GAP_REASONS[gap],
                }
            for code, value in (marks | disputed).items():
                if type(value) in (float, int) and 0 <= value <= 1:
                    entry = {"score": value}
                elif value in ("na", "missed"):
                    entry = {"status": value}
                else:
                    raise ValueError("Invalid stored verdict")
                original = {
                    **entry,
                    "source": "llm",
                    "reason": "同量表的历史模型判定，按原轮次复核",
                }
                if code in proofs:
                    pair = proofs[code]
                    if not isinstance(pair, list) or len(pair) != 2:
                        raise ValueError("Invalid stored evidence")
                    proof = {"judge_model": pair[0], "evidence": pair[1]}
                    if not verdict_metadata({**original, **proof}):
                        raise ValueError("Unsafe stored evidence")
                    original.update(proof)
                if code in disputed:
                    result[code].update(score=None, disputed=original)
                else:
                    result[code] = original
            _check_completion(result)
            output[tid] = result
    return output
