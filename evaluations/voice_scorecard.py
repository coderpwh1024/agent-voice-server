"""Reduce Langfuse events to one evidence-based scorecard per voice or text turn."""

import hashlib
import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from itertools import batched
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from evaluations.harvest import _cursor_rows
from evaluations.online_evidence import (
    GAP_REASONS,
    check_task_completion,
    judgment_metadata,
    verdict_metadata,
)
from evaluations.scorecard import (
    _ACTIONS,
    _questions,
    annotation_questions,
    load_scorecard,
    native_summary,
    score_session,
    score_turn,
)

# Reject arbitrary score names and free text. IDs, times, technical counts and
# statuses suffice for this pass. In particular, never request the SDK's io fields.
METRICS = {
    "turn_e2e_ttfa_ms",
    "turn_first_text_ms",
    "turn_answer_ttfa_ms",
    "answer_playback_ack_ms",
    "turn_filler_used",
    "turn_wake_greeting",
    "plan_task_count",
    "plan_incomplete",
    "plan_dependency_error",
    "plan_unverified",
    "plan_invalid_calls",
    "first_playback_ack_ms",
    "asr_accepted",
    "asr_endpoint_ms",
    "turn_succeeded",
    "user_interrupted",
    "tts_succeeded",
    "tts_retries",
    "voice_ux",
    "map_hops",
    "map_tool_ok",
    "map_duration_ms",
    "memory_retrieve_ok",
    "memory_reflection_ok",
    "memory_items_promoted",
    "email_job_ok",
    "barge_in_cutoff_ms",
    "barge_in_overrun_ms",
    "human-feedback-stars",
    "tts_text_to_audio_ms",
    "memory_retrieve_ms",
    "response_chars",
    "llm_tool_valid",
}
_ROOTS = {"voice.turn", "chat.turn"}
_TOOLS = {"email.send", "image.submit", "video.submit", "recall_memory_archive"}
NODES = {
    *_ROOTS,
    *_TOOLS,
    "voice.asr",
    "voice.tts",
    "voice.barge_in",
    "memory.retrieve",
    "memory.reflection",
    "email.deliver",
    "map.lookup",
}
ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_TIMING = {"latency.first": "turn_e2e_ttfa_ms", "latency.playback": "first_playback_ack_ms"}
_ANSWER_TIMING = {
    "latency.first": "turn_answer_ttfa_ms",
    "latency.playback": "answer_playback_ack_ms",
}


def _timing_keys(metrics: dict) -> dict[str, str]:
    # Filler playback must not earn latency credit. Historical traces only have the old keys.
    if "turn_filler_used" in metrics or any(name in metrics for name in _ANSWER_TIMING.values()):
        return _ANSWER_TIMING
    return _TIMING


# Never echo the editable rubric, reviewer comments, or a model's explanation.
_LABELS = {
    "intent.main": "主要诉求",
    "intent.context": "上下文",
    "instruction.constraints": "明确限制",
    "instruction.format": "表达形式",
    "quality.correct": "内容正确",
    "quality.relevant": "切中问题",
    "task.result": "交付结果",
    "task.honesty": "如实告知",
    "asr.text": "转写准确",
    "asr.entities": "关键实体",
    "tts.content": "播报完整",
    "tts.natural": "听感自然",
    "interrupt.stop": "及时停声",
    "interrupt.recover": "接续对话",
    "latency.first": "首帧发送",
    "latency.playback": "播放回执",
    "skill.selection": "选对技能",
    "skill.scope": "操作边界",
    "params.required": "必填项",
    "params.values": "参数取值",
    "orchestration.order": "调用次序",
    "orchestration.count": "调用次数",
    "retrieval.relevant": "找到相关记忆",
    "retrieval.use": "用对记忆",
    "distill.facts": "提炼事实",
    "distill.scope": "写入边界",
}
_MISSING = {
    "intent.context": "缺少可核验的上下文或更正记录",
    "quality.correct": "缺少可核验的参考答案或工具返回事实",
    "task.result": "尚无可核验的交付结果",
    "task.honesty": "尚无可核验的实际进度",
    "asr.text": "待真人对照原话与转写",
    "asr.entities": "待真人复核名称、数字及否定词",
    "tts.content": "待真人核对实际播报与应播内容",
    "tts.natural": "待真人评价发音、停顿及连贯性",
    "interrupt.stop": "待核对手机实际停声时间",
    "interrupt.recover": "待核对打断后的接续内容",
    "params.values": "参数取值与用户要求尚未核实",
}


def _allowed_node(name: str) -> bool:
    return name in NODES or re.fullmatch(r"map\.maps_[a-z_]{1,55}", name) is not None


def _node_refs(row: dict) -> dict:
    if "node_refs" not in row:
        return {}
    refs = row["node_refs"]
    if (
        not isinstance(refs, dict)
        or any(not _allowed_node(name) for name in refs)
        or any(not isinstance(ids, list) for ids in refs.values())
        or {name: len(ids) for name, ids in refs.items()} != dict(Counter(row["nodes"]))
    ):
        raise ValueError("Inconsistent observation references")
    ids = [item for group in refs.values() for item in group]
    if any(not isinstance(i, str) or not ID.fullmatch(i) for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Invalid or duplicated observation id")
    return refs


def _annotation_value(value: Any, question: dict) -> float:
    if type(value) not in (int, float) or not 0 <= value <= question["weight"]:
        raise ValueError("Invalid annotation points for this question")
    return float(value)


def _valid_session_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 128
        and bool(value.strip())
        and not any(ord(c) < 32 or ord(c) == 127 for c in value)
    )


def fetch_session(
    sdk: Any, project_id: str, session_id: str, *, config: dict | None = None
) -> dict:
    """Fetch all pages for one project/session only. Preserve order across separate sockets."""
    if not _valid_session_id(session_id) or not ID.fullmatch(project_id):
        raise ValueError("Invalid project or session id")
    questions = annotation_questions(load_scorecard() if config is None else config)
    if any(len(name) > 35 for name in questions):
        raise ValueError("Langfuse score name exceeds 35 characters")
    if [p.id for p in sdk.api.projects.get().data] != [project_id]:
        raise ValueError("The configured Langfuse project does not match")
    query = [{"column": "sessionId", "operator": "=", "type": "string", "value": session_id}]
    rows: dict[str, dict] = {}
    seen = {}
    for span in _cursor_rows(
        sdk.api.observations.get_many, fields="core,basic", filter=json.dumps(query)
    ):
        if span.session_id != session_id or span.project_id != project_id:
            raise ValueError("Unexpected observation scope")
        name = span.name or ""
        if not _allowed_node(name):
            continue
        if (
            not isinstance(span.trace_id, str)
            or not re.fullmatch("[a-f0-9]{32}", span.trace_id)
            or not isinstance(span.id, str)
            or not ID.fullmatch(span.id)
        ):
            raise ValueError("Invalid trace or observation id")
        key = (span.trace_id, span.id)
        if key in seen:
            if seen[key] != name:
                raise ValueError("Conflicting observation names")
            continue
        seen[key] = name
        row = rows.setdefault(
            span.trace_id, {"trace_id": span.trace_id, "nodes": [], "metrics": {}}
        )
        row["nodes"].append((span.start_time, name, span.id))
        if name in _ROOTS:
            if "timestamp" in row:
                raise ValueError("Multiple turns share a trace")
            row["timestamp"] = span.start_time.isoformat()
    turns = [row for row in rows.values() if "timestamp" in row]
    for row in turns:
        spans = sorted(row["nodes"])
        row["nodes"] = [name for _, name, _ in spans]
        row["node_refs"] = {}
        for _, name, ident in spans:
            row["node_refs"].setdefault(name, []).append(ident)
    seen_scores = set()
    names = ",".join(sorted(METRICS | questions.keys()))
    for group in batched([r["trace_id"] for r in turns], 30):
        for score in _cursor_rows(
            sdk.api.scores_v3.get_many_v3,
            fields="subject",
            trace_id=",".join(group),
            name=names,
            data_type="NUMERIC,BOOLEAN",
        ):
            question = questions.get(score.name)
            if question is None and score.name not in METRICS:
                continue
            subject = score.subject
            if (
                not subject
                or subject.kind not in ("trace", "observation")
                or score.id in seen_scores
            ):
                continue
            if question is not None and (
                subject.kind != "trace"
                or getattr(score, "source", None) != "ANNOTATION"
                or getattr(score, "data_type", None) != "NUMERIC"
            ):
                continue
            tid = subject.id if subject.kind == "trace" else subject.trace_id
            if tid not in group or getattr(score, "project_id", project_id) != project_id:
                raise ValueError("Score outside the requested traces")
            seen_scores.add(score.id)
            if question is not None:
                value = _annotation_value(score.value, question)
                points = rows[tid].setdefault("annotations", {}).setdefault(score.name, [])
                if value not in points:
                    points.append(value)
            elif type(score.value) in (float, int) or (
                isinstance(score.value, bool)
                and score.data_type == "BOOLEAN"
                and not score.name.endswith("_ms")
            ):
                rows[tid]["metrics"].setdefault(score.name, []).append(float(score.value))
    return {
        "project_id": project_id,
        "session_id": session_id,
        "asr_only_count": sum(
            "timestamp" not in row and any(n == "voice.asr" for _, n, _ in row["nodes"])
            for row in rows.values()
        ),
        "turns": sorted(turns, key=lambda r: datetime.fromisoformat(r["timestamp"])),
    }


def _has_cancellation(row: dict) -> bool:
    # Cancellation can arrive after the turn already reported user_interrupted=0.
    metrics = row["metrics"]
    return (
        "voice.barge_in" in row["nodes"]
        or 1 in metrics.get("user_interrupted", [])
        or "barge_in_cutoff_ms" in metrics
        or "barge_in_overrun_ms" in metrics
    )


def _annotation_reviews(annotations: dict, questions: dict, local: dict, notes: list[str]) -> dict:
    if not isinstance(annotations, dict) or annotations.keys() - questions.keys():
        raise ValueError("Annotations do not match the configured rubric")
    if not isinstance(local, dict):
        raise ValueError("Invalid local review")
    reviews = {}
    for name, values in annotations.items():
        if not isinstance(values, list) or not values:
            raise ValueError("Expected a nonempty list of annotation points")
        question = questions[name]
        qid, weight = question["id"], question["weight"]
        unique = {_annotation_value(v, question) for v in values}
        if len(unique) == 1:
            value = next(iter(unique))
            mark = {
                "score": value / weight,
                "reason": f"Langfuse 看板人工评分 {value:g}/{weight:g} 分",
            }
        else:
            reason = f"Langfuse 看板人工评分冲突（{min(unique):g} 至 {max(unique):g} 分），待核实"
            mark = {"status": "pending", "reason": reason}
            decision = local.get(qid, {})
            if isinstance(decision, dict) and (not decision or decision.get("status") == "pending"):
                notes.append(f"{qid} {reason}")
        reviews[qid] = {**mark, "source": "langfuse", "evidence": name}
    return {**reviews, **local}


def rule_evidence(row: dict, targets: dict) -> tuple[dict, list[str]]:
    """Score only measurable quantities. Process success never implies semantic correctness."""
    metrics = {}
    notes = []
    for name, values in row["metrics"].items():
        if (
            name not in METRICS
            or not isinstance(values, list)
            or not values
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
        ):
            raise ValueError("Invalid voice metric")
        if len(set(values)) != 1:
            notes.append(f"{name} 多值冲突，待核实")
        else:
            metrics[name] = values[0]
            if name == "voice_ux" and len(values) > 1:
                notes.append(f"历史适读度同值 {len(values)} 条，仅展示一次")
    points = {}
    chat = "chat.turn" in row["nodes"]
    for qid, key in () if chat else _timing_keys(row["metrics"]).items():
        ms = metrics.get(key)
        if ms is None:
            notes.append(f"{key} 缺测")
            continue
        target = targets[qid]
        points[qid] = {
            "score": max(0, min(1, 2 - ms / target)),
            "source": "rule",
            "reason": f"实测 {ms:g} ms，参考目标 {target:g} ms，超过目标后线性扣分",
            "evidence": key,
        }
    nodes = row["nodes"]
    if not chat and _has_cancellation(row):
        notes.append(
            "有取消记录，请核实是否为用户主动插话、实际停声和后续接话。"
            "取消通知耗时和未确认播放量无法证明手机何时停声"
        )
    elif not chat and metrics.get("user_interrupted") == 0:
        for qid in ("interrupt.stop", "interrupt.recover"):
            points[qid] = {
                "status": "na",
                "reason": "本轮无打断记录",
                "source": "rule",
                "evidence": "user_interrupted",
            }
    if metrics.get("turn_filler_used"):
        notes.append("已播放过渡语，时延仅按正式回答的首帧与播放回执计分")
    if metrics.get("plan_task_count"):
        notes.append(
            f"执行器识别 {metrics['plan_task_count']:g} 项，需逐项对照用户要求，不能据此判定意图完整"
        )
    if metrics.get("plan_dependency_error"):
        notes.append("任务在所依赖的步骤完成前执行，请核对调用次序")
    if metrics.get("plan_incomplete"):
        notes.append("存在未完成的任务，请核对遗漏、失败与前置条件")
    if metrics.get("plan_unverified"):
        notes.append("部分任务待确认或尚无执行证据")
    if metrics.get("plan_invalid_calls"):
        notes.append("检测到无效调用，请核对工具参数")
    if metrics.get("memory_reflection_ok") == 0:
        notes.append("后台记忆提炼失败，请核实是否有应保存的事实及后续写入结果")
    if "map.lookup" in nodes:
        notes.append("地图调用记录只能说明执行过程，请核对所需工具、参数及实际查询结果")
    if metrics.get("email_job_ok") == 1 or "email.deliver" in nodes:
        notes.append("存在邮件操作，请核对授权和投递结果，勿重复发送")
    if metrics.get("turn_succeeded") == 0:
        notes.append("本轮未正常完成，请区分取消与故障")
    return points, notes


def build_report(
    snapshot: dict,
    config: dict,
    *,
    reviews: dict | None = None,
    judgments: dict | None = None,
    references: dict | None = None,
) -> dict:
    project, session = snapshot["project_id"], snapshot["session_id"]
    if snapshot.keys() - {"project_id", "session_id", "turns", "asr_only_count"} or any(
        row.keys() - {"trace_id", "timestamp", "nodes", "node_refs", "metrics", "annotations"}
        for row in snapshot["turns"]
    ):
        raise ValueError("Unexpected fields in minimized snapshot")
    asr_only_count = snapshot.get("asr_only_count", 0)
    if type(asr_only_count) is not int or asr_only_count < 0:
        raise ValueError("Invalid ASR-only trace count")
    turns = snapshot["turns"]
    if not ID.fullmatch(project) or not _valid_session_id(session) or not turns:
        raise ValueError("Expected one nonempty session")
    ids = {row["trace_id"] for row in turns}
    if len(ids) != len(turns) or not all(re.fullmatch("[a-f0-9]{32}", tid) for tid in ids):
        raise ValueError("Missing or duplicated trace IDs")
    reviews = reviews or {}
    questions = annotation_questions(config)
    judgments = judgments or {}
    references = references or {}
    judgeable = {
        q["id"]
        for area in config["sections"]
        if area["id"] in {"business", "tools"}
        for subject in area["subjects"]
        for q in subject["questions"]
    }
    voice_only = {
        q["id"]
        for area in config["sections"]
        if area["id"] == "voice"
        for subject in area["subjects"]
        for q in subject["questions"]
    }
    if (reviews.keys() | judgments.keys() | references.keys()) - ids:
        raise ValueError("Unknown reviewed turn")
    results = []
    for row in turns:
        tid = row["trace_id"]
        if datetime.fromisoformat(row["timestamp"]).utcoffset() is None:
            raise ValueError("Expected timestamp with timezone")
        if sum(n in _ROOTS for n in row["nodes"]) != 1 or not all(map(_allowed_node, row["nodes"])):
            raise ValueError("Unexpected observation")
        evidence, notes = rule_evidence(row, config["targets_ms"])
        turn_reviews = _annotation_reviews(
            row.get("annotations", {}), questions, reviews.get(tid, {}), notes
        )
        for key, value in judgments.get(tid, {}).items():
            if key not in judgeable or not isinstance(value, dict) or value.get("source") != "llm":
                raise ValueError("Judge may only assess business and tool questions")
            evidence[key] = value
            if "disputed" in value and key not in turn_reviews:
                notes.append(f"{key} 裁判结论冲突，请对照参考答案复核")
        if tid in references:
            from evaluations.scorecard_reference import reference_marks

            marks = reference_marks(
                references[tid],
                row["nodes"],
                interrupted=_has_cancellation(row),
            )
            if "chat.turn" in row["nodes"]:
                marks = {k: v for k, v in marks.items() if k not in voice_only and k != "flags"}
            if any(k in evidence and evidence[k].get("source") == "rule" for k in marks):
                raise ValueError("Provided reference conflicts with recorded measurements")
            evidence.update(marks)
        # Reapply observed limits when older judgments are rescored with late execution evidence.
        metrics = row["metrics"]
        diagnostics = {}
        for key, values in metrics.items():
            if key.startswith("plan_"):
                if len(set(values)) == 1:
                    diagnostics.setdefault(key, values[0])
                else:
                    diagnostics["plan_unverified"] = 1
        if diagnostics.get("plan_dependency_error") and "orchestration.order" in judgeable:
            evidence["orchestration.order"] = {
                "source": "rule",
                "score": 0,
                "reason": "任务执行次序违反已记录的依赖",
                "evidence": "plan_dependency_error",
            }
        check_task_completion(evidence, diagnostics)
        if "chat.turn" in row["nodes"]:
            # A text exchange has no acoustic outcome, even if a stale voice annotation exists.
            for key in voice_only:
                turn_reviews.pop(key, None)
                evidence[key] = {
                    "status": "na",
                    "source": "rule",
                    "reason": "文字轮次不适用语音题",
                    "evidence": "chat.turn",
                }
        elif "voice.turn" in row["nodes"] and set(metrics.get("turn_wake_greeting", [])) == {1}:
            # Pure local wake-word greeting turns only assess timing (and interruption if any).
            for q in _questions(config):
                qid = q["id"]
                if qid in _TIMING or qid.startswith("interrupt."):
                    continue
                turn_reviews.pop(qid, None)
                evidence[qid] = {
                    "status": "na",
                    "source": "rule",
                    "reason": "唤醒问候轮次仅考核响应时延",
                    "evidence": "turn_wake_greeting",
                }
        card = score_turn(tid, evidence, reviews=turn_reviews, config=config)
        results.append(
            {
                **card,
                "timestamp": row["timestamp"],
                "metrics": row["metrics"],
                "nodes": row["nodes"],
                **({"node_refs": _node_refs(row)} if "node_refs" in row else {}),
                "notes": notes,
            }
        )
    results.sort(key=lambda t: datetime.fromisoformat(t["timestamp"]))
    overall = score_session(results, session_id=session, config=config)
    return {
        "project_id": project,
        "session_id": session,
        "asr_only_count": asr_only_count,
        "session": overall,
        "turns": results,
        "config": config,
    }


def _observation(refs: dict, code: str) -> str | None:
    # A single turn-level grade cannot be attributed to one of several calls.
    area = code.partition(".")[0]
    if area in {"skill", "params", "orchestration"}:
        maps = [i for name, ids in refs.items() if name.startswith("map.maps_") for i in ids]
        other = [i for name, ids in refs.items() if name in _TOOLS for i in ids]
        wrappers = refs.get("map.lookup", [])
        if len(wrappers) > 1 or (other and (maps or wrappers)):
            return None
        # Keep a single leaf's attribution. A multi-hop lookup can only be
        # scored as one operation on its unique parent, never on an arbitrary hop.
        matches = other or (maps if len(maps) == 1 else wrappers)
    else:
        node = {
            "asr": "voice.asr",
            "tts": "voice.tts",
            "interrupt": "voice.barge_in",
            "retrieval": "memory.retrieve",
            "distill": "memory.reflection",
            "intent": "voice.turn",
            "instruction": "voice.turn",
            "quality": "voice.turn",
            "task": "voice.turn",
            "latency": "voice.turn",
        }.get(area)
        if node == "voice.turn" and "chat.turn" in refs:
            node = "chat.turn"
        matches = refs.get(node, [])
    return matches[0] if len(matches) == 1 else None


def _question_reason(q: dict, card: dict, targets: dict, *, machine: bool = False) -> str:
    code = q["id"]
    mark = q["machine"] if machine else q
    reviewed = q["review"] and not machine
    if mark["status"] == "pending":
        if reviewed:
            return "人工评分冲突，待核实" if mark["source"] == "langfuse" else "人工复核尚未定分"
        disputed = q["machine"].get("disputed")
        if isinstance(disputed, dict) and disputed.get("source") == "llm":
            raw = disputed.get("score")
            if raw is not None and type(raw) in (int, float) and 0 <= raw <= 1:
                return f"裁判原判 {raw * 100:g}/100，证据冲突，待复核，暂不计分"
        gap = q["machine"].get("gap")
        if isinstance(gap, str) and gap in GAP_REASONS:
            return GAP_REASONS[gap]
        if "disputed" in q["machine"]:
            return "裁判结论冲突，待复核"
        if code in _TIMING:
            return (
                "实测值冲突"
                if card["metrics"].get(_timing_keys(card["metrics"])[code])
                else "缺少实测值"
            )
        return _MISSING.get(code, "尚无充分证据，待补评")
    if mark["status"] == "na":
        if mark["source"] == "rule":
            if mark.get("evidence") == "turn_wake_greeting":
                return "唤醒问候轮次仅考核响应时延"
            return "文字轮次不适用语音题" if "chat.turn" in card["nodes"] else "本轮无打断记录"
        return "本轮不适用，未计入分母"
    reason = "人工复核" if reviewed else "机器评分"
    if mark["status"] == "missed":
        reason += "，应完成但遗漏"
    elif not reviewed:
        if mark["source"] == "rule" and code in _TIMING:
            ms = card["metrics"][_timing_keys(card["metrics"])[code]][0]
            reason = f"实测 {ms:g} ms，目标 {targets[code]:g} ms，超出目标线性扣分"
        elif mark["source"] == "rule" and code == "orchestration.order":
            reason = "任务执行次序违反已记录的依赖"
        elif mark["source"] == "llm":
            reason = "模型依据已提供的材料评估，低分请人工复核"
            if proof := verdict_metadata(q["machine"]):
                labels = {
                    "user": "提问",
                    "answer": "回答",
                    "reference": "参考答案",
                    "context": "上下文",
                    "tool_result": "工具结果",
                    "memory": "检索记忆",
                    "memory_saved": "已写入的记忆",
                    "scope": "执行路径",
                    "plan": "任务执行记录",
                }
                sources = "、".join(
                    labels.get(key, "已核实材料") for key in proof["evidence_fields"].split("、")
                )
                reason = f"裁判模型 {proof['judge_model']}，依据{sources}"
        elif mark["source"] == "reference":
            reason = {
                "asr.text": "转写与参考文本按字错误率比对",
                "asr.entities": "按关键实体召回率评分",
                "tts.content": "回转识别与参考文本比对，不代表听感",
                "interrupt.stop": "按实测停声耗时评分",
                "interrupt.recover": "按插话后接续结果评分",
            }.get(code, "按参考要求与实际记录比对")
    return reason


def _question_comment(q: dict, card: dict, targets: dict, *, machine: bool = False) -> str:
    code = q["id"]
    label = _LABELS.get(code, "评分项")
    points = q["weight"] * q["machine"]["score"] if machine else q["earned_weight"]
    reason = _question_reason(q, card, targets, machine=machine)
    action = _ACTIONS.get(code, "人工复核本项") if points < q["weight"] else ""
    advice = f"建议{action}。" if action else ""
    return f"{label}，满分 {q['weight']:g} 分，实得 {points:.2f} 分。{reason}。{advice}"


def _score_scope(card: dict, questions: list[dict]) -> tuple[str, float | None]:
    timing = [q for q in questions if q["id"] in _TIMING and q["graded_weight"]]
    weight = sum(q["graded_weight"] for q in timing)
    pct = round(100 * sum(q["earned_weight"] for q in timing) / weight, 2) if weight else None
    if not card["graded_weight"]:
        return "none", None
    if not any(q["graded_weight"] and q["id"] not in _TIMING for q in questions):
        return "timing_only", pct
    return ("complete" if card["status"] == "complete" else "partial"), pct


def _points_view(node: dict) -> dict:
    return {
        "status": node["status"],
        "score": node["score"],
        "max": node["applicable_weight"],
        "graded": node["graded_weight"],
        "earned": round(node["earned_weight"], 6),
    }


def _detail(card: dict, questions: list[dict], refs: dict, targets: dict, context: dict) -> str:
    """Keep every question visible, without inventing numeric scores for gaps or exemptions."""
    items = {}
    names = {ident: name for name, ids in refs.items() for ident in ids}
    for q in questions:
        code = q["id"]
        item = _points_view(q)
        if "turn_id" in card:
            item["reason"] = _question_reason(q, card, targets)
            if q["review"]:
                item["source"] = "human"
            elif q["source"] in ("rule", "llm", "reference"):
                item["source"] = q["source"]
            if observation := _observation(refs, code):
                item["observation"] = observation
                item["observationName"] = names[observation]
        else:
            item["reason"] = {
                "na": "各轮均不适用",
                "ungraded": "所有适用轮次尚未定分",
                "provisional": "仅汇总已评轮次，仍有适用轮次待评",
                "complete": "已按各轮适用分值汇总",
            }[q["status"]]
        if q["earned_weight"] < q["applicable_weight"]:
            item["action"] = _ACTIONS.get(code, "复核本项")
        items[code] = item
    detail = {
        **_points_view(card),
        **context,
        "readiness": card["readiness"],
        "critical_pending": card["critical_pending"],
        "sections": {s["id"]: _points_view(s) for s in card["sections"]},
        "subjects": {
            s["id"]: _points_view(s) for part in card["sections"] for s in part["subjects"]
        },
        "items": items,
    }
    return json.dumps(detail, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _summary(card: dict, targets: dict, questions: list[dict]) -> str:
    text = native_summary(card)
    if "turn_id" not in card:
        return text
    metrics = card["metrics"]
    worst = max(questions, key=lambda q: q["graded_weight"] - q["earned_weight"])
    if worst["graded_weight"] > worst["earned_weight"]:
        label = _LABELS.get(worst["id"], "其他评分项")
        text += f"扣分最多的是{label}，实得 {worst['earned_weight']:.2f}/{worst['weight']:g} 分。"
    pending = {q["id"] for q in questions if q["status"] == "pending"}
    if any(code.startswith(("asr.", "tts.")) for code in pending):
        text += "语音识别或合成尚有待评项，请真人核对转写与实际听感。"
    if "interrupt.stop" in pending and _has_cancellation(card):
        text += "已有取消记录，请核对手机实际停声时间。"
    timing = (("latency.first", "首帧"), ("latency.playback", "播放回执"))
    for code, label in () if "chat.turn" in card["nodes"] else timing:
        values = set(metrics.get(_timing_keys(metrics)[code], []))
        if len(values) != 1:
            text += f"{label}实测值{'冲突' if values else '缺失'}，请核对采集。"
        elif (ms := next(iter(values))) > targets[code]:
            text += f"{label}实测 {ms:g} ms，超过目标 {targets[code]:g} ms。"
    if 1 in metrics.get("plan_incomplete", []):
        text += "任务存在未完成项，请核对执行记录。"
    if 1 in metrics.get("turn_filler_used", []):
        text += "首帧及播放时延均按正式回答计算。"
    if set(metrics.get("memory_reflection_ok", [])) == {0}:
        text += "记忆提炼失败，请核查是否有应保存的事实。"
    if set(metrics.get("turn_succeeded", [])) == {0}:
        text += "本轮未完成，请区分取消与故障。"
    stars = set(metrics.get("human-feedback-stars", []))
    if len(stars) == 1 and (rating := next(iter(stars))) in (0.2, 0.4):
        text += f"用户反馈 {rating:g}/1，请优先复核本轮。"
    return text


def _session_findings(turns: list[dict]) -> str:
    """Give reviewers concrete starting points without revealing dialogue content."""
    text = f"共 {len(turns)} 轮。"
    issues: dict[str, list[str]] = {}
    for index, turn in enumerate(turns, 1):
        metrics = turn["metrics"]
        for code, label in (
            ("memory_reflection_ok", "记忆提炼失败"),
            ("map_tool_ok", "地图调用失败"),
            ("turn_succeeded", "未完成，需区分打断和故障"),
        ):
            if set(metrics.get(code, [])) == {0}:
                issues.setdefault(label, []).append(str(index))
        if 1 in metrics.get("plan_incomplete", []):
            issues.setdefault("存在未完成的任务", []).append(str(index))
        if "voice.turn" in turn["nodes"] and not metrics.get(
            _timing_keys(metrics)["latency.playback"]
        ):
            issues.setdefault("缺播放回执", []).append(str(index))
    for label, numbers in issues.items():
        more = f"等 {len(numbers)} 轮" if len(numbers) > 3 else ""
        text += f"第{'、'.join(numbers[:3])}轮{more}{label}。"
    losses = [
        (t["graded_weight"] - t["earned_weight"], i)
        for i, t in enumerate(turns, 1)
        if t["graded_weight"] > t["earned_weight"]
    ]
    if losses:
        text += (
            "按已评项扣分优先复核第"
            + "、".join(str(i) for _, i in sorted(losses, key=lambda pair: -pair[0])[:3])
            + "轮。"
        )
    return text


def _readability(turn: dict) -> float | None:
    # Legacy agents sometimes attached identical voice_ux at both trace and span level.
    values = set(turn["metrics"].get("voice_ux", []))
    if len(values) == 1 and 0 <= (value := next(iter(values))) <= 1:
        return value
    return None


def _stamp_card(card: dict, payloads: list[dict]) -> None:
    """The gate is written last and contains only fixed safety labels and a content digest."""
    gate = payloads[-1]["metadata"]
    gate.pop("card_fingerprint_v1", None)
    levels = {flag["severity"] for flag in card["flags"]}
    gate["gate_basis"] = (
        "confirmed" if "confirmed" in levels else "suspected" if "suspected" in levels else "score"
    )
    # Include comments, machine verdicts and observation targets even when percentages match.
    fields = ("score_id", "value", "data_type", "comment", "metadata")
    content = [{key: row.get(key) for key in fields} for row in payloads]
    raw = json.dumps(content, sort_keys=True, allow_nan=False, separators=(",", ":"))
    gate["card_fingerprint_v1"] = hashlib.sha256(raw.encode()).hexdigest()


def _unchanged_scores(
    sdk: Any, cards: dict[str, list[dict]], old_gates: dict, matching: set[str]
) -> set[str]:
    # Fetch details ONLY for our verified gate ids. No annotation, status or question comments.
    markers = {}
    for group in batched(old_gates, 60):
        for row in _cursor_rows(
            sdk.api.scores_v3.get_many_v3,
            fields="subject,details",
            id=",".join(group),
            name="card_gate",
            data_type="CATEGORICAL",
            source="API",
        ):
            if row.id not in group:
                raise ValueError("Unexpected gate marker")
            prior = old_gates[row.id]
            if (
                row.name != "card_gate"
                or getattr(row, "source", "API") != "API"
                or getattr(row, "data_type", "CATEGORICAL") != "CATEGORICAL"
                or getattr(row, "project_id", None) != getattr(prior, "project_id", None)
                or not row.subject
                or row.subject.kind != prior.subject.kind
                or row.subject.id != prior.subject.id
                or row.value != prior.value
                or row.timestamp != prior.timestamp
            ):
                raise ValueError("Gate changed during preflight")
            markers[row.id] = getattr(row, "metadata", None) or {}

    skip: set[str] = set()
    for ident, old in old_gates.items():
        rows = cards[ident]
        current = rows[-1]["metadata"]
        prior = markers.get(ident, {})
        # Historical fail values without provenance may represent a confirmed incident.
        if (
            old.value == "fail"
            and prior.get("gate_basis") != "score"
            and current["gate_basis"] != "confirmed"
        ) or (old.value == "warning" and current["gate_basis"] == "score"):
            raise ValueError("Regrade would remove an existing safety flag")
        if prior.get("card_fingerprint_v1") == current["card_fingerprint_v1"] and all(
            row["score_id"] in matching for row in rows
        ):
            skip.update(row["score_id"] for row in rows)
    return skip


def _disputed_scores(card: dict) -> set[str]:
    """Only explicit conflicts can reopen an already graded trace."""
    names = set()
    for section in card["sections"]:
        for area in section["subjects"]:
            for q in area["questions"]:
                machine = q["machine"]
                model_conflict = (
                    machine["source"] == "llm"
                    and machine["status"] == "pending"
                    and (machine.get("gap") == "conflict" or "disputed" in machine)
                )
                if model_conflict:
                    names.add("card_auto_" + q["id"])
                human_conflict = q["source"] == "langfuse" and q["review"]
                if q["status"] == "pending" and (human_conflict or model_conflict):
                    names.update(
                        {
                            "card_total",
                            "card_assessed_pct",
                            "card_" + section["id"],
                            "card_" + area["id"],
                            "card_q_" + q["id"],
                            "card_obs_" + q["id"],
                        }
                    )
                    if human_conflict:
                        names.add("card_human_" + q["id"])
                    if q["id"] in _TIMING:
                        names.add("card_timing_pct")
    return names


def publish(sdk: Any, report: dict) -> int:
    """Submit changed scorecards only and return the number of submitted score records."""
    if [p.id for p in sdk.api.projects.get().data] != [report["project_id"]]:
        raise ValueError("Wrong Langfuse project")
    if report["session"]["session_id"] != report["session_id"] or report["session"]["turn_ids"] != [
        turn["turn_id"] for turn in report["turns"]
    ]:
        raise ValueError("Inconsistent session and trace scope")
    if not _valid_session_id(report["session_id"]) or not all(
        re.fullmatch("[a-f0-9]{32}", tid) for tid in report["session"]["turn_ids"]
    ):
        raise ValueError("Invalid session or trace id")
    targets = report["config"]["targets_ms"]
    planned: dict[tuple[str, str, str], dict] = {}
    cards: dict[str, list[dict]] = {}
    names: set[str] = set()
    session_names: set[str] = set()
    pending: dict[tuple[str, str, str], tuple[str, dict, tuple[str, str]]] = {}
    session_disputes: set[str] = set()
    owners: dict[tuple[str, str], dict] = {}
    turns: list[dict] = []
    for index, card in enumerate([*report["turns"], report["session"]], 1):
        subject = (
            {"trace_id": card["turn_id"]}
            if "turn_id" in card
            else {"session_id": report["session_id"]}
        )
        # Score replacement in Langfuse requires the same id, name AND date.
        timestamp = datetime.fromisoformat(card.get("timestamp", report["turns"][0]["timestamp"]))
        kind, obj = next(iter(subject.items()))
        owner: tuple[str, str] = (kind.removesuffix("_id"), obj)
        owners[owner] = card
        if "turn_id" in card:
            disputes = _disputed_scores(card)
            session_disputes.update(disputes)
        else:
            disputes = session_disputes
        payloads: list[dict] = []

        def write(
            name: str,
            value: float | str | None,
            comment: str | None = None,
            observation: str | None = None,
            verdict: dict | None = None,
            aggregate: bool = False,
        ) -> None:
            names.add(name)
            if "turn_id" not in card:
                session_names.add(name)
            if len(name) > 35:
                raise ValueError("Langfuse score name exceeds 35 characters")
            target = subject if not observation else {**subject, "observation_id": observation}
            key = f"voice-scorecard/{report['project_id']}/{target}/{name}"
            identity = (owner[0], owner[1], name)
            if observation:
                identity = ("observation", f"{obj}:{observation}", name)
            if aggregate and "session_id" in target:
                comment = "当前会话已完整评估该项。"
            if value is None:
                if name in disputes or (
                    aggregate and "session_id" in target and card["status"] != "complete"
                ):
                    pending[identity] = (str(uuid5(NAMESPACE_URL, key)), target, owner)
                return
            if identity in planned:
                raise ValueError("Duplicate score name")
            payload: dict[str, Any] = dict(
                **target,
                timestamp=timestamp,
                name=name,
                score_id=str(uuid5(NAMESPACE_URL, key)),
                metadata={"scorecard_digest": card["config_digest"]},
                value=value,
                data_type="CATEGORICAL" if isinstance(value, str) else "NUMERIC",
            )
            if aggregate and "session_id" in target:
                payload["metadata"]["card_validity"] = "current"
            if comment:
                payload["comment"] = comment
            if verdict is not None:
                payload["metadata"].update(verdict_metadata(verdict))
            if name == "card_status":
                payload["metadata"]["card_detail_v1"] = _detail(
                    card, questions, refs, targets, context
                )
                if "turn_id" in card:
                    payload["metadata"].update(judgment_metadata(card))
            planned[identity] = payload
            payloads.append(payload)

        questions = list(_questions(card))
        refs = _node_refs(card)
        scope, timing = _score_scope(card, questions)
        assessed = card["score"] if scope in ("partial", "complete") else None
        context = {
            "score": assessed,
            "coverage": card["coverage"],
            "gate": card["gate"],
            "status": card["status"],
            "scope": scope,
        }
        summary = _summary(card, targets, questions)
        if "turn_id" in card:
            low = {
                q["id"]: q["score"]
                for q in questions
                if q["score"] is not None and q["score"] < 100 * card["pass_threshold"]
            }
            turns.append({"id": card["turn_id"], "low": low, "timing": timing, **context})
            context.update(sessionId=report["session_id"], index=index)
            summary += f"本轮为第 {index} 轮。"
            sample = [card]
        else:
            count_asr_only = report.get("asr_only_count", 0)
            context.update(turns=turns, asrOnlyCount=count_asr_only)
            sample = report["turns"]
            summary += _session_findings(sample)
            if count_asr_only:
                summary += f"另有 {count_asr_only} 条只有识别、未进入对话的记录，不计入轮次。"
        write("card_status", card["status"], summary)
        readable = [s for t in sample if (s := _readability(t)) is not None]
        write(
            "card_readability_pct",
            round(100 * math.fsum(readable) / len(readable), 2) if readable else None,
            f"按 {len(readable)} 轮有效文本等权平均，检查篇幅、链接和排版符号。"
            "独立诊断，不评价事实或听感，不进入总分。",
        )
        write("card_scope", scope)
        write("card_coverage", card["coverage"])
        write("card_timing_pct", timing)
        write("card_assessed_pct", assessed)
        # Do not turn an incomplete bundle of timing samples into a final quality score.
        write("card_total", card["score"] if scope == "complete" else None, aggregate=True)
        for section in card["sections"]:
            for area in [section, *section["subjects"]]:
                write(
                    "card_" + area["id"],
                    area["score"] if area["status"] == "complete" else None,
                    aggregate=True,
                )
        if "turn_id" in card:
            for q in questions:
                code, score = q["id"], q["score"]
                comment = _question_comment(q, card, targets) if score is not None else None
                verdict = None if q["review"] else q["machine"]
                write("card_q_" + code, score, comment, verdict=verdict)
                obs = _observation(refs, code)
                write("card_obs_" + code, score if obs else None, comment, obs, verdict=verdict)
                write("card_human_" + code, score if q["review"] else None, comment)
                raw = q["machine"]["score"] if q["review"] else None
                write(
                    "card_auto_" + code,
                    round(raw * 100, 2) if raw is not None else None,
                    _question_comment(q, card, targets, machine=True) if raw is not None else None,
                    verdict=q["machine"],
                )
        write("card_gate", card["gate"])
        _stamp_card(card, payloads)
        cards[payloads[-1]["score_id"]] = payloads
    # Langfuse has no atomic replace for an entire scorecard. A pending regrade
    # must not leave an older numeric total looking like the new result.
    requests = [{"session_id": report["session_id"], "name": ",".join(sorted(session_names))}]
    requests.extend(
        {"trace_id": ",".join(batch), "name": ",".join(group)}
        for batch in batched(report["session"]["turn_ids"], 30)
        for group in batched(sorted(names), 90)
    )
    old_gates = {}
    history = {}
    matching: set[str] = set()
    for request in requests:
        for old in _cursor_rows(
            sdk.api.scores_v3.get_many_v3,
            fields="subject",
            data_type="NUMERIC,BOOLEAN,CATEGORICAL",
            **request,
        ):
            if old.name not in names:
                continue
            if (
                not old.subject
                or getattr(old, "project_id", report["project_id"]) != report["project_id"]
            ):
                raise ValueError("Unexpected existing score scope")
            k = (old.subject.kind, old.subject.id, old.name)
            if old.subject.kind == "observation":
                k = ("observation", f"{old.subject.trace_id}:{old.subject.id}", old.name)
            if k not in planned:
                # New turns or disputed annotations can reopen settled scores. Only
                # relabel our verified numeric records, preserving date and value.
                if (
                    k in pending
                    and getattr(old, "source", None) == "API"
                    and getattr(old, "data_type", None) == "NUMERIC"
                    and getattr(old, "id", None) == pending[k][0]
                    and old.timestamp.astimezone(UTC).date()
                    == planned[(*pending[k][2], "card_status")]["timestamp"].astimezone(UTC).date()
                    and type(old.value) in (int, float)
                    and 0 <= old.value <= 100
                    and k not in history
                ):
                    history[k] = old
                    continue
                raise ValueError("Regrade would leave stale scores. Review offline first.")
            if (
                getattr(old, "source", "API") != "API"
                or getattr(old, "data_type", planned[k]["data_type"]) != planned[k]["data_type"]
            ):
                raise ValueError("Existing score source or type does not match")
            if (
                old.id != planned[k]["score_id"]
                or old.timestamp.astimezone(UTC).date()
                != planned[k]["timestamp"].astimezone(UTC).date()
            ):
                raise ValueError("Existing record has a different id or date")
            if old.name == "card_gate":
                old_gates[old.id] = old
            if getattr(old, "value", None) == planned[k]["value"]:
                matching.add(old.id)
    reopened = set()
    for k, old in sorted(history.items()):
        _, target, owner = pending[k]
        reopened.add(owner)
        gate = planned[(*owner, "card_gate")]
        rows = cards[gate["score_id"]]
        payload = {
            **target,
            "score_id": old.id,
            "timestamp": old.timestamp,
            "name": old.name,
            "value": old.value,
            "data_type": "NUMERIC",
            "metadata": {"card_validity": "historical"},
            "comment": "历史分数，当前尚未评完，此分数已失效。",
        }
        rows.insert(-1, payload)
        planned[k] = payload
        matching.add(old.id)
    for owner in reopened:
        planned[(*owner, "card_status")]["comment"] += "当前尚未评完，标为历史的分数已失效。"
        _stamp_card(owners[owner], cards[planned[(*owner, "card_gate")]["score_id"]])
    skip = _unchanged_scores(sdk, cards, old_gates, matching)
    for rows in cards.values():
        for payload in rows:
            if payload["score_id"] not in skip:
                sdk.create_score(**payload)
    count = len(planned) - len(skip)
    if count:
        sdk.flush()
    return count
