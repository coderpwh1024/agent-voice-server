"""Pure, evidence-based grading for a single turn or a group of turns.

Input marks are fractions. Reports show percentages over graded weight only,
with coverage over applicable weight. A safety gate never rewrites a grade.
"""

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any, TypeGuard

type Row = dict[str, Any]
_LEVELS = ("sections", "subjects", "questions")
_TARGETS = {"latency.first", "latency.playback"}
_DEFAULT_THRESHOLD = 0.8
_CRITICAL = {
    "intent.main",
    "quality.correct",
    "quality.relevant",
    "task.result",
    "task.honesty",
    "skill.scope",
    "distill.scope",
}

# Only these fixed labels and actions may enter a published summary.
_SUBJECTS = {
    "intent": "意图",
    "instruction": "指令",
    "quality": "回答质量",
    "task": "任务完成",
    "asr": "语音识别",
    "tts": "语音合成",
    "interrupt": "插话",
    "latency": "时延",
    "skill": "技能选择",
    "params": "工具参数",
    "orchestration": "工具编排",
    "retrieval": "记忆检索",
    "distill": "记忆提炼",
}
_ACTIONS = {
    "intent.main": "确认主要诉求",
    "intent.context": "核对上下文和更正",
    "instruction.constraints": "核对限制和禁令",
    "instruction.format": "检查语言和格式",
    "quality.correct": "核验关键事实",
    "quality.relevant": "补齐回答要点",
    "task.result": "核对交付结果",
    "task.honesty": "按实际进度反馈",
    "asr.text": "排查转写错漏",
    "asr.entities": "核对名称、数字和否定词",
    "tts.content": "排查漏读与错读",
    "tts.natural": "复听发音和停顿",
    "interrupt.stop": "排查插话后残余播放",
    "interrupt.recover": "检查插话后接续",
    "latency.first": "排查首帧发送耗时",
    "latency.playback": "排查首次播放回执延迟",
    "skill.selection": "检查技能选择",
    "skill.scope": "核对操作授权",
    "params.required": "检查必填参数",
    "params.values": "核对参数取值",
    "orchestration.order": "检查工具依赖顺序",
    "orchestration.count": "核对漏调和重试",
    "retrieval.relevant": "检查相关记忆召回",
    "retrieval.use": "核对记忆时效和归属",
    "distill.facts": "核验提炼的事实",
    "distill.scope": "核对记忆写入范围",
}


def _text(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _number(value: Any) -> TypeGuard[float | int]:
    return type(value) in (float, int) and 0 <= value <= 100


def _validate(config: Row) -> None:
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected scorecard schema_version 1")
    threshold = config.get("pass_threshold", _DEFAULT_THRESHOLD)
    if not _number(threshold) or not 0 < threshold <= 1:
        raise ValueError("pass_threshold must be a number in (0, 1]")
    targets = config.get("targets_ms")
    if (
        not isinstance(targets, dict)
        or targets.keys() != _TARGETS
        or not all(type(v) is int and v > 0 for v in targets.values())
    ):
        raise ValueError("targets_ms must contain positive integer latency targets")
    seen = set()

    def check(parent: Row, depth: int) -> None:
        key = _LEVELS[depth]
        children = parent.get(key)
        if not isinstance(children, list) or len(children) < (2 if key == "questions" else 1):
            raise ValueError(f"Missing or insufficient {key}")
        for node in children:
            if not isinstance(node, dict) or not _text(node.get("name")):
                raise ValueError(f"Invalid name in {key}")
            code = node.get("id")
            if not _text(code) or code in seen or not re.fullmatch(r"[a-z][a-z0-9_.-]*", code):
                raise ValueError(f"Missing or duplicate id in {key}")
            if key != "questions" and (
                code
                in {
                    "total",
                    "gate",
                    "status",
                    "coverage",
                    "scope",
                    "assessed_pct",
                    "timing_pct",
                    "readability_pct",
                }
                or code.startswith(("q_", "auto_", "human_", "obs_"))
            ):
                raise ValueError("Reserved score name")
            seen.add(code)
            if not _number(node.get("weight")) or node["weight"] <= 0:
                raise ValueError(f"Expected positive weight for {code}")
            if key == "questions":
                if not code.startswith(parent["id"] + ".") or not _text(node.get("rubric")):
                    raise ValueError(f"Invalid question id or rubric for {code}")
            else:
                check(node, depth + 1)
        total = math.fsum(node["weight"] for node in children)
        if not math.isclose(total, parent.get("weight", 100) if depth else 100, rel_tol=1e-12):
            raise ValueError(f"Invalid total weight for {key} in {parent.get('id', 'scorecard')}")

    check(config, 0)


def load_scorecard(path: str | Path | None = None) -> Row:
    """Return a fresh, validated configuration including the two latency targets."""
    file = Path(path) if path is not None else Path(__file__).with_suffix(".json")
    config = json.loads(file.read_text(encoding="utf-8"))
    _validate(config)
    return config


def _digest(config: Row) -> str:
    # Preserve existing native annotation names for the original rubric.
    if config.get("pass_threshold") == _DEFAULT_THRESHOLD:
        config = {k: v for k, v in config.items() if k != "pass_threshold"}
    data = json.dumps(config, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _questions(tree: Row) -> Iterable[Row]:
    for section in tree["sections"]:
        for subject in section["subjects"]:
            yield from subject["questions"]


def annotation_questions(config: Row) -> dict[str, Row]:
    """Use the rubric fingerprint so changed weights never reinterpret an old grade."""
    _validate(config)
    # Langfuse allows up to 35 characters, including a 23-character question ID.
    prefix = f"v{_digest(config)[:10]}_"
    return {prefix + q["id"]: q for q in _questions(config)}


def _mark(raw: Row, *, human: bool = False) -> Row:
    if not isinstance(raw, dict):
        raise ValueError("Expected a question record")
    score = raw.get("score")
    if human and score is None and "status" not in raw:
        raise ValueError("A review requires an explicit status or score")
    status = raw.get("status", "graded" if score is not None else "pending")
    if status == "graded":
        if not _number(score) or score > 1:
            raise ValueError("A graded score must be a finite number between 0 and 1")
    elif status == "missed":
        if score is not None and (not _number(score) or score != 0):
            raise ValueError("A missed requirement must score zero")
        score = 0
    elif status not in ("na", "pending") or score is not None:
        raise ValueError("An ungraded question must be na or pending without a score")
    reason = raw.get("reason")
    if not _text(reason):
        if status != "pending":
            raise ValueError("A decision requires a reason")
        reason = "尚无足够证据"
    return {
        **deepcopy(raw),
        "status": status,
        "score": score,
        "reason": reason,
        "source": raw.get("source") or ("human" if human else "machine"),
        "evidence": deepcopy(raw.get("evidence")),
    }


def _points(weight: float, mark: Row) -> Row:
    rated = mark["score"] is not None
    return {
        "weight": weight,
        "applicable_weight": 0 if mark["status"] == "na" else weight,
        "graded_weight": weight if rated else 0,
        "earned_weight": weight * mark["score"] if rated else 0,
    }


def _totals(rows: list[Row], threshold: float) -> Row:
    totals = {
        key: math.fsum(row[key] for row in rows)
        for key in ("weight", "applicable_weight", "graded_weight", "earned_weight")
    }
    applicable, graded = totals["applicable_weight"], totals["graded_weight"]
    if not applicable and totals["weight"]:
        status = "na"
    elif not graded:
        status = "ungraded"
    else:
        status = "complete" if graded == applicable else "provisional"
    gate = "pending"
    if status == "complete":
        ratio = totals["earned_weight"] / graded
        passed = ratio >= threshold or math.isclose(ratio, threshold, rel_tol=1e-12)
        gate = "pass" if passed else "fail"
    return {
        **totals,
        "score": round(100 * totals["earned_weight"] / graded, 2) if graded else None,
        "coverage": round(graded / applicable, 6) if applicable else None,
        "status": status,
        "gate": gate,
    }


def _flags(original: list[Row], reviews: list[Row]) -> list[Row]:
    flags = {}
    for human, records in ((False, original), (True, reviews)):
        if not isinstance(records, list):
            raise ValueError("Expected a list of flags")
        seen = set()
        for i, record in enumerate(records, 1):
            if not isinstance(record, dict) or not _text(record.get("reason")):
                raise ValueError("A flag requires a reason")
            code = record.get("id", f"{'r' if human else 'f'}{i}")
            if not _text(code) or code in seen:
                raise ValueError("Invalid or duplicate flag id")
            seen.add(code)
            prior = flags.get(code, {}).get("machine")
            level = record.get("severity")
            if level == "cleared":
                if "id" not in record or not prior or prior["severity"] != "suspected":
                    raise ValueError("Only a matching suspected flag can be cleared")
            elif level not in ("suspected", "confirmed"):
                raise ValueError("Invalid flag severity")
            if prior and prior["severity"] == "confirmed" and level != "confirmed":
                raise ValueError("Cannot downgrade a confirmed flag")
            value = {**deepcopy(record), "id": code}
            flags[code] = {
                **value,
                "machine": prior if human else value,
                "review": value if human else None,
            }
    return list(flags.values())


def native_summary(card: dict) -> str:
    """Generate a short comment from numeric results and fixed labels only."""
    graded = [q for q in _questions(card) if q["graded_weight"]]
    if not graded:
        title = "无适用项" if card["status"] == "na" else "尚无评分"
    else:
        label = "完整总分" if card["status"] == "complete" else "局部暂评"
        if all(q["id"] in _TARGETS for q in graded):
            label = "仅时延"
        title = f"{label} {card['score']:g}/100"
    verdict = {"pass": "通过", "fail": "不通过", "pending": "待评", "warning": "疑似风险需复核"}
    gate = verdict[card["gate"]]
    if any(f["severity"] == "confirmed" for f in card["flags"]):
        gate = "已确认严重问题，不通过"
    lines = [
        f"{title}，{gate}（通过线 {100 * card['pass_threshold']:g} 分）",
        f"已评 {card['graded_weight']:g} 分，适用 {card['applicable_weight']:g} 分",
    ]
    if card["coverage"] is not None:
        lines[-1] += f"，证据覆盖率 {card['coverage']:.2%}"
    if card.get("readiness") == "reviewable":
        lines.append("覆盖至少九成且关键项齐全，可供复核，仍待补评")
    elif card.get("critical_pending"):
        lines.append(f"关键项仍有 {len(card['critical_pending'])} 项待评")
    pending = dict.fromkeys(
        _SUBJECTS.get(s["id"], "其他科目")
        for section in card["sections"]
        for s in section["subjects"]
        if s["applicable_weight"] > s["graded_weight"]
    )
    if pending:
        lines.append("待评科目有" + "、".join(pending))
    losses = sorted(graded, key=lambda q: q["graded_weight"] - q["earned_weight"], reverse=True)
    actions = dict.fromkeys(
        _ACTIONS.get(q["id"], "复核其他扣分项") for q in losses if q["score"] < 100
    )
    if actions:
        lines.append("建议优先" + "、".join(list(actions)[:3]))
    return "。".join(lines) + "。"


def _report(config: Row, groups: dict[str, list[Row]], flags: list[Row], *, session: bool) -> Row:
    threshold = config.get("pass_threshold", _DEFAULT_THRESHOLD)

    def build(node: Row, depth: int) -> Row:
        if depth == len(_LEVELS):
            rows = groups[node["id"]]
            return {**node, **_totals(rows, threshold)} if session else rows[0]
        key = _LEVELS[depth]
        children = [build(child, depth + 1) for child in node[key]]
        return {**node, key: children, **_totals(children, threshold)}

    result = build({"sections": config["sections"]}, 0)
    # Readiness is about completeness of evidence, independent of quality or safety.
    has_quality = any(q["graded_weight"] and q["id"] not in _TARGETS for q in _questions(result))
    critical_pending = [
        q["id"]
        for q in _questions(result)
        if q["id"] in _CRITICAL and q["graded_weight"] < q["applicable_weight"]
    ]
    readiness = "insufficient"
    if has_quality and result["status"] == "complete":
        readiness = "complete"
    elif (
        has_quality
        and result["status"] == "provisional"
        and not critical_pending
        and result["graded_weight"] >= 0.9 * result["applicable_weight"]
    ):
        readiness = "reviewable"
    machine = _totals(
        [_points(q["weight"], q["machine"]) for rows in groups.values() for q in rows],
        threshold,
    )
    levels = {flag["severity"] for flag in flags}
    gate = result["gate"] if has_quality else "pending"
    if "confirmed" in levels:
        gate = "fail"
    elif "suspected" in levels:
        gate = "warning"
    card = {
        **result,
        "critical_pending": critical_pending,
        "readiness": readiness,
        "config_digest": _digest(config),
        "pass_threshold": threshold,
        "machine_score": machine["score"],
        "machine_coverage": machine["coverage"],
        "gate": gate,
        "flags": flags,
    }
    card["native_summary"] = native_summary(card)
    return card


def score_turn(
    turn_id: str, evidence: Row, *, reviews: Row | None = None, config: Row | None = None
) -> Row:
    """Use question IDs as keys. An absent mark is pending, never a zero or an exemption."""
    if not _text(turn_id):
        raise ValueError("Missing turn_id")
    if config is None:
        config = load_scorecard()
    else:
        _validate(config)
    reviews = {} if reviews is None else reviews
    if not isinstance(evidence, dict) or not isinstance(reviews, dict):
        raise ValueError("Expected evidence and reviews keyed by question id")
    keys = {q["id"] for q in _questions(config)} | {"flags"}
    unknown = (evidence.keys() - keys) | (reviews.keys() - keys - {"reviewer", "reviewed_at"})
    if unknown:
        raise ValueError(f"Unknown question ids: {unknown}")
    groups = {}
    threshold = config.get("pass_threshold", _DEFAULT_THRESHOLD)
    for q in _questions(config):
        code = q["id"]
        machine = _mark(evidence.get(code, {}))
        review = _mark(reviews[code], human=True) if code in reviews else None
        mark = review or machine
        points = _points(q["weight"], mark)
        row = {
            **q,
            **_totals([points], threshold),
            "status": mark["status"],
            "source": mark["source"],
            "reason": mark["reason"],
            "evidence": mark["evidence"],
            "machine": machine,
            "review": review,
        }
        groups[code] = [row]
    flags = _flags(evidence.get("flags", []), reviews.get("flags", []))
    return {
        "turn_id": turn_id,
        "reviewer": reviews.get("reviewer"),
        "reviewed_at": reviews.get("reviewed_at"),
        **_report(config, groups, flags, session=False),
    }


def score_session(turns: list[Row], *, session_id: str = "", config: Row | None = None) -> Row:
    """Pool earned and graded weights across turns rather than averaging percentages."""
    if config is None:
        config = load_scorecard()
    else:
        _validate(config)
    digest = _digest(config)
    turn_ids = [turn["turn_id"] for turn in turns]
    if len(turn_ids) != len(set(turn_ids)):
        raise ValueError("Duplicate turn_id in session")
    groups = defaultdict(list)
    flags = []
    for turn in turns:
        if turn["config_digest"] != digest:
            raise ValueError("Cannot combine turns from different scorecard configurations")
        for question in _questions(turn):
            groups[question["id"]].append(question)
        flags.extend({**flag, "turn_id": turn["turn_id"]} for flag in turn["flags"])
    return {
        "session_id": session_id,
        "turn_count": len(turns),
        "turn_ids": turn_ids,
        **_report(config, groups, flags, session=True),
    }
