"""Grade optional synthetic or redacted references without retaining their text."""

import math
import re
from collections import Counter

from evaluations.evaluators import (
    _normalize_eval_text,
    compute_cer,
    compute_entity_recall,
    compute_tool_f1,
)

_FIELDS = {
    "asr_reference",
    "asr_hypothesis",
    "entities",
    "expected_tools",
    "tts_reference",
    "tts_hypothesis",
    "tts_before_interrupt",
    "stop_ms",
    "recovered",
}
_TOOL = re.compile(r"map\.maps_[a-z_]{1,55}|email\.send|(?:image|video)\.submit")
_NUMBER = re.compile(r"[+-]?\d+(?:[.:,/]\d+)*[%‰]?")
_NEGATION = re.compile(
    r"不|没|未|勿|禁止|无需|(?<!分)别(?=再|发|打|去|开|把|转|给|动|删)"
    r"|\b(?:no|not|never|cannot|without)\b|n['’]t\b",
    re.IGNORECASE,
)


def _asr_risks(ref: str, hyp: str) -> list[str]:
    # A signal for human review, never a second deduction or a confirmed violation.
    risks = []
    if _NUMBER.findall(_normalize_eval_text(ref)) != _NUMBER.findall(_normalize_eval_text(hyp)):
        risks.append("数字")
    if len(_NEGATION.findall(ref)) != len(_NEGATION.findall(hyp)):
        risks.append("否定词")
    return risks


def _strings(values: list[str]) -> bool:
    return isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values)


def _mark(key: str, reason: str, value: float | str) -> dict:
    mark = {"source": "reference", "evidence": key, "reason": reason}
    if isinstance(value, str):
        return {**mark, "status": value}
    return {**mark, "score": round(value, 4)}


def _tools(expected: list[str], nodes: list[str]) -> dict:
    if not _strings(expected) or not _strings(nodes):
        raise ValueError("Expected lists of tool names and observation names")
    expected = ["map." + name if name.startswith("maps_") else name for name in expected]
    if any(not _TOOL.fullmatch(name) for name in expected):
        raise ValueError("Expected map.maps_*, email.send, image.submit or video.submit")
    # map.lookup wraps map calls. email.deliver is nested within email.send.
    actual = [name for name in nodes if _TOOL.fullmatch(name)]
    key = "expected_tools / nodes"
    if not actual:
        status = "missed" if expected else "na"
        reason = "应调用工具，未观测到调用" if expected else "明确无需工具且没有调用"
        return {
            "skill.selection": _mark(key, reason, status),
            "orchestration.order": _mark(key, "没有可排序的调用", "na"),
            "orchestration.count": _mark(key, "无实际调用，漏调只记入技能选择", "na"),
        }
    names_ok = set(expected) == set(actual)
    counts_ok = Counter(expected) == Counter(actual)
    if len(expected) < 2:
        order = _mark(key, "未要求多步调用顺序", "na")
    else:
        f1 = compute_tool_f1(expected, actual)
        order = _mark(key, f"按调用顺序与重复次数计算的 F1 为 {f1:g}", f1)
    return {
        "skill.selection": _mark(
            key, "工具种类符合预期" if names_ok else "工具种类偏离预期", float(names_ok)
        ),
        "orchestration.order": order,
        "orchestration.count": _mark(
            key,
            f"预期 {len(expected)} 次，观测 {len(actual)} 次，逐工具次数"
            + ("一致" if counts_ok else "不一致"),
            float(counts_ok),
        ),
    }


def reference_marks(reference: dict, nodes: list[str], *, interrupted: bool = False) -> dict:
    """Only explicit comparisons produce scores. Omitted measurements remain pending."""
    if not isinstance(reference, dict) or reference.keys() - _FIELDS:
        raise ValueError("Invalid reference fields")
    before_interrupt = reference.get("tts_before_interrupt", False)
    if not isinstance(interrupted, bool) or not isinstance(before_interrupt, bool):
        raise ValueError("interrupted and tts_before_interrupt must be boolean")
    interrupted = (
        interrupted
        or "voice.barge_in" in nodes
        or "stop_ms" in reference
        or "recovered" in reference
    )
    marks: dict[str, object] = {}
    for stage, question in (("asr", "asr.text"), ("tts", "tts.content")):
        ref, hyp = f"{stage}_reference", f"{stage}_hypothesis"
        if any(key in reference and not isinstance(reference[key], str) for key in (ref, hyp)):
            raise ValueError("Reference text and transcription must be strings")
        if hyp not in reference or not any(c.isalnum() for c in reference.get(ref, "")):
            continue
        if stage == "tts" and interrupted and not before_interrupt:
            continue
        cer = compute_cer(reference[ref], reference[hyp])
        label = "识别转写" if stage == "asr" else "合成语音回转识别，仅作内容代理，不能判断听感"
        if stage == "tts" and before_interrupt:
            label = "仅核对打断前的内容，" + label
        marks[question] = _mark(f"{ref} / {hyp}", f"{label}，字错误率 {cer:.2%}", max(0, 1 - cer))
    if "entities" in reference:
        entities = reference["entities"]
        if not _strings(entities):
            raise ValueError("Expected a list of nonempty entities")
        if not entities:
            marks["asr.entities"] = _mark("entities", "明确无关键实体", "na")
        elif "asr_hypothesis" in reference:
            recall = compute_entity_recall(entities, reference["asr_hypothesis"])
            marks["asr.entities"] = _mark(
                "entities / asr_hypothesis",
                f"{len(entities)} 个关键项，召回率 {recall:.2%}",
                recall,
            )
    if "asr.text" in marks:
        risks = _asr_risks(reference["asr_reference"], reference["asr_hypothesis"])
        if risks:
            reason = f"转写中{'、'.join(risks)}有变化，可能改变原意，需复核"
            marks["flags"] = [{"id": "asr-critical", "severity": "suspected", "reason": reason}]
            entities_mark = marks.get("asr.entities", {})
            if isinstance(entities_mark, dict) and entities_mark.get("score", 1) == 1:
                marks["asr.entities"] = _mark("asr_reference / asr_hypothesis", reason, "pending")
    if "expected_tools" in reference:
        marks.update(_tools(reference["expected_tools"], nodes))
    if "stop_ms" in reference:
        ms = reference["stop_ms"]
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise ValueError("stop_ms must be a nonnegative finite number")
        marks["interrupt.stop"] = _mark(
            "stop_ms",
            f"实测停声 {ms:g} ms，300 ms 内满分，线性扣至 600 ms 为零分",
            min(1, max(0, 2 - ms / 300)),
        )
    if "recovered" in reference:
        recovered = reference["recovered"]
        if not isinstance(recovered, bool):
            raise ValueError("recovered must be boolean")
        marks["interrupt.recover"] = _mark(
            "recovered", "已接续新问题" if recovered else "未能接续新问题", float(recovered)
        )
    return marks
