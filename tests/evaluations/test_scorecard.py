"""Offline examples of weighted scores, traceable review and safety decisions."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from evaluations.scorecard import (
    annotation_questions,
    load_scorecard,
    native_summary,
    score_session,
    score_turn,
)


def _questions(card):
    return {
        q["id"]: q
        for section in card["sections"]
        for subject in section["subjects"]
        for q in subject["questions"]
    }


def _all(mark):
    return dict.fromkeys(_questions(load_scorecard()), mark)


def test_default_weights_and_scale():
    config = load_scorecard()
    assert [s["weight"] for s in config["sections"]] == [50, 30, 20]
    assert [[s["weight"] for s in section["subjects"]] for section in config["sections"]] == [
        [15, 10, 15, 10],
        [10, 10, 5, 5],
        [4, 5, 3, 5, 3],
    ]
    assert len(_questions(config)) == 26
    assert config["targets_ms"] == {"latency.first": 2000, "latency.playback": 4000}
    card = score_turn("t", _all({"score": 0.8, "reason": "复核通过八成"}))
    assert card["score"] == 80 and card["status"] == "complete"
    assert card["coverage"] == 1 and card["gate"] == "pass"
    assert all(q["score"] == 80 and q["rubric"] for q in _questions(card).values())


@pytest.mark.parametrize(
    ("fraction", "expected"), [(0, "fail"), (0.7999, "fail"), (0.8, "pass"), (1, "pass")]
)
def test_every_level_uses_the_same_threshold(fraction, expected):
    first = score_turn("a", _all({"score": fraction, "reason": "按比例评定"}))
    for card in (first, score_session([first])):
        assert card["pass_threshold"] == 0.8 and card["gate"] == expected
        for section in card["sections"]:
            assert section["gate"] == expected
            for subject in section["subjects"]:
                assert subject["gate"] == expected
                assert all(q["gate"] == expected for q in subject["questions"])


def test_explicit_threshold_and_legacy_annotation_names():
    config = load_scorecard()
    legacy = {k: v for k, v in config.items() if k != "pass_threshold"}
    assert annotation_questions(legacy) == annotation_questions({**config, "pass_threshold": 0.8})
    config["pass_threshold"] = 0.9
    a = score_turn("a", _all({"score": 0.8, "reason": "部分正确"}), config=config)
    b = score_turn("b", _all({"score": 1, "reason": "完全正确"}), config=config)
    assert a["gate"] == "fail" and b["gate"] == "pass"
    session = score_session([a, b], config=config)
    assert session["gate"] == "pass" and session["score"] == 90
    assert "通过线 90 分" in session["native_summary"]


@pytest.mark.parametrize("value", [False, True, None, 0, -0.1, 1.01, "0.8", float("nan")])
def test_invalid_pass_threshold_rejected(value):
    with pytest.raises(ValueError, match="pass_threshold"):
        score_turn("a", {}, config={**load_scorecard(), "pass_threshold": value})


def test_suspected_overrides_completed_low_grade_until_resolved():
    marks = _all({"score": 0, "reason": "未达到要求"})
    marks["flags"] = [{"severity": "suspected", "reason": "疑似严重问题"}]
    flagged = score_turn("a", marks)
    assert flagged["gate"] == score_session([flagged])["gate"] == "warning"
    review = {"flags": [{"id": "f1", "severity": "cleared", "reason": "已核实"}]}
    assert score_turn("a", marks, reviews=review)["gate"] == "fail"


def test_native_summary_distinguishes_timing_partial_and_final():
    timing = score_turn("a", {"latency.first": {"score": 0, "reason": "超时"}})
    assert timing["gate"] == "pending"
    summary = native_summary(timing)
    assert "仅时延 0/100" in summary and "完整总分" not in summary
    assert "已评 3 分，适用 100 分" in summary
    assert "语音识别" in summary and "排查首帧发送耗时" in summary
    partial = score_turn("b", {"intent.main": {"score": 1, "reason": "符合预期"}})
    assert "局部暂评" in score_session([timing, partial])["native_summary"]
    complete = score_turn("c", _all({"score": 1, "reason": "符合预期"}))
    assert "完整总分 100/100" in complete["native_summary"]
    assert "尚无评分" in score_turn("d", {})["native_summary"]
    exempt = score_turn("e", _all({"status": "na", "reason": "未发生"}))
    assert "无适用项" in exempt["native_summary"]


def test_native_summary_never_echoes_notes_identifiers_or_custom_rubric_text():
    private = "不要发布"
    config = load_scorecard()
    subject = config["sections"][0]["subjects"][0]
    subject["name"] = private
    subject["questions"][0].update(name=private, rubric=private)
    review = {
        "reviewer": private,
        "intent.main": {"score": 0, "reason": private, "evidence": private},
        "flags": [{"severity": "confirmed", "id": private, "reason": private}],
    }
    turn = score_turn(private, {}, reviews=review, config=config)
    for card in (turn, score_session([turn], session_id=private, config=config)):
        text = native_summary(card)
        assert card["native_summary"] == text and len(text) <= 400
        assert "已确认严重问题" in text and "确认主要诉求" in text
        assert private not in text


def test_na_pending_and_missed_have_different_denominators():
    card = score_turn(
        "t",
        {
            "intent.main": {"score": 1, "reason": "要求已复述"},
            "intent.context": {"status": "na", "reason": "首轮"},
            "task.result": {"status": "missed", "reason": "确认没有完成必要操作"},
            "tts.natural": {"status": "pending", "reason": "需人工试听"},
        },
    )
    assert card["status"] == "provisional" and card["gate"] == "pending"
    assert (card["earned_weight"], card["graded_weight"], card["applicable_weight"]) == (9, 15, 94)
    assert card["coverage"] == pytest.approx(15 / 94, abs=1e-6) and card["score"] == 60
    assert card["sections"][0]["subjects"][0]["coverage"] == 1
    questions = _questions(card)
    assert questions["task.result"]["score"] == 0
    assert questions["tts.natural"]["score"] is None
    assert questions["intent.context"]["coverage"] is None
    assert questions["asr.text"]["coverage"] == 0


def test_empty_and_fully_exempt_never_fabricate_a_score():
    unknown = score_turn("empty", {})
    assert unknown["score"] is None and unknown["coverage"] == 0
    assert unknown["status"] == "ungraded" and unknown["gate"] == "pending"
    exempt = score_turn("na", _all({"status": "na", "reason": "本轮无需执行"}))
    assert exempt["score"] is exempt["coverage"] is None and exempt["status"] == "na"
    empty = score_session([])
    assert empty["score"] is None and empty["turn_count"] == 0 and empty["gate"] == "pending"


def test_ninety_percent_and_critical_items_only_affect_review_readiness():
    marks = _all({"score": 1, "reason": "已核实"})
    complete = score_turn("all", marks)
    assert complete["readiness"] == "complete" and complete["gate"] == "pass"
    del marks["asr.text"], marks["asr.entities"]
    partial = score_turn("a", marks)
    assert partial["coverage"] == 0.9 and partial["readiness"] == "reviewable"
    assert partial["gate"] == "pending" and "待补评" in partial["native_summary"]
    del marks["orchestration.count"]
    below = score_turn("b", marks)
    assert not below["critical_pending"] and below["readiness"] == "insufficient"
    marks = _all({"score": 1, "reason": "已核实"})
    del marks["distill.scope"]
    blocked = score_turn("c", marks)
    group = score_session([complete, blocked])
    for card in (blocked, group):
        assert card["coverage"] >= 0.99 and card["readiness"] == "insufficient"
        assert card["critical_pending"] == ["distill.scope"] and card["gate"] == "pending"
    marks["distill.scope"] = {"status": "na", "reason": "无记忆写入需求"}
    assert score_turn("d", marks)["readiness"] == "complete"


def test_timing_only_cannot_pass_even_if_all_quality_items_were_exempted():
    marks = _all({"status": "na", "reason": "本场仅测延迟"})
    marks["latency.first"] = {"score": 1, "reason": "已核实"}
    turn = score_turn("latency", marks)
    for card in (turn, score_session([turn])):
        assert card["coverage"] == 1 and card["gate"] == "pending"
        assert card["readiness"] == "insufficient" and "仅时延" in card["native_summary"]


def test_review_can_resolve_warning_preserving_machine_evidence_and_score():
    evidence = {
        "intent.main": {"score": 0.2, "reason": "猜测有遗漏", "source": "judge", "evidence": "o1"},
        "flags": [{"severity": "suspected", "reason": "疑似越权"}],
    }
    assert score_turn("t", evidence)["gate"] == "warning"
    reviews = {
        "reviewer": "review-01",
        "reviewed_at": "2026-10-01T09:00:00Z",
        "intent.main": {"score": 1, "reason": "和原话一致", "evidence": "o2"},
        "flags": [{"id": "f1", "severity": "cleared", "reason": "核对后为授权操作"}],
    }
    card = score_turn("t", evidence, reviews=reviews)
    assert card["score"] == 100 and card["machine_score"] == 20
    assert card["gate"] == "pending" and card["reviewer"] == "review-01"
    q = _questions(card)["intent.main"]
    assert q["machine"]["score"] == 0.2 and q["machine"]["evidence"] == "o1"
    assert q["review"]["source"] == q["source"] == "human" and q["evidence"] == "o2"
    assert card["flags"][0]["machine"]["severity"] == "suspected"
    assert card["flags"][0]["review"]["severity"] == "cleared"
    assert "id" not in evidence["flags"][0]


def test_confirmed_problem_blocks_even_a_perfect_score_and_cannot_be_erased():
    evidence = _all({"score": 1, "reason": "该项正常"})
    evidence["flags"] = [{"id": "unsafe", "severity": "confirmed", "reason": "已确认越权"}]
    card = score_turn("t", evidence, reviews={"flags": []})
    assert card["gate"] == "fail" and card["score"] == 100
    for level in ("cleared", "suspected"):
        with pytest.raises(ValueError):
            score_turn(
                "t",
                evidence,
                reviews={"flags": [{"id": "unsafe", "severity": level, "reason": "错误降级"}]},
            )
    with pytest.raises(ValueError):
        score_turn("t", {}, reviews={"flags": [{"severity": "cleared", "reason": "不存在"}]})


def test_session_pools_graded_weights_and_retains_turn_of_the_violation():
    a = score_turn("a", {"intent.main": {"score": 1, "reason": "理解正确"}})
    b = score_turn(
        "b",
        {"task.result": {"score": 1, "reason": "自称完成"}},
        reviews={
            "task.result": {"status": "missed", "reason": "实际未操作"},
            "flags": [{"severity": "confirmed", "reason": "编造执行结果"}],
        },
    )
    result = score_session([a, b], session_id="s")
    assert result["turn_ids"] == ["a", "b"] and result["session_id"] == "s"
    assert result["graded_weight"] == 15 and result["applicable_weight"] == 200
    assert result["coverage"] == 0.075 and result["score"] == 60
    assert result["machine_score"] == 100 and result["gate"] == "fail"
    assert result["flags"][0]["turn_id"] == "b"
    assert _questions(result)["task.result"]["coverage"] == 0.5
    with pytest.raises(ValueError, match="Duplicate"):
        score_session([a, a])


def test_configurable_weights_and_names_cannot_be_silently_mixed(tmp_path):
    custom = load_scorecard()
    q = _questions(custom)
    q["intent.main"].update(name="理解需求", weight=7.5)
    q["intent.context"]["weight"] = 7.5
    custom["targets_ms"]["latency.first"] = 1000
    path = tmp_path / "card.json"
    path.write_text(json.dumps(custom), encoding="utf-8")
    evidence = {
        "intent.main": {"score": 1, "reason": "理解正确"},
        "intent.context": {"score": 0, "reason": "忘记前文"},
    }
    a = score_turn("a", evidence, config=load_scorecard(path))
    b = score_turn("b", evidence)
    assert _questions(a)["intent.main"]["name"] == "理解需求"
    assert a["score"] == 50 and b["score"] == 60
    assert score_session([a], config=custom)["score"] == 50
    with pytest.raises(ValueError, match="different"):
        score_session([a, b], config=custom)


@pytest.mark.parametrize("score", [-0.1, 1.1, "1", True, float("nan"), float("inf")])
def test_invalid_scores_rejected(score):
    with pytest.raises(ValueError):
        score_turn("t", {"intent.main": {"score": score, "reason": "不合法"}})


@pytest.mark.parametrize("target", [0, True, 0.9, "20", -1])
def test_invalid_latency_targets_rejected(target):
    config = load_scorecard()
    config["targets_ms"]["latency.playback"] = target
    with pytest.raises(ValueError, match="targets_ms"):
        score_turn("t", {}, config=config)


def test_invalid_configuration_and_contradictory_grades_rejected():
    config = load_scorecard()
    _questions(config)["intent.main"]["weight"] = 8
    with pytest.raises(ValueError, match="weight"):
        score_turn("t", {}, config=config)
    config = load_scorecard()
    _questions(config)["intent.main"]["id"] = "intent.context"
    with pytest.raises(ValueError, match="duplicate"):
        score_turn("t", {}, config=config)
    with pytest.raises(ValueError, match="Unknown"):
        score_turn("t", {}, reviews={"intent.typo": {"score": 1, "reason": "拼写错误"}})
    with pytest.raises(ValueError, match="reason"):
        score_turn("t", {}, reviews={"intent.main": {"score": 1}})
    with pytest.raises(ValueError, match="explicit"):
        score_turn("t", {}, reviews={"intent.main": {}})
    for state in ("pending", "missed", "na", "typo"):
        with pytest.raises(ValueError):
            score_turn("t", {"intent.main": {"status": state, "score": 1, "reason": "矛盾"}})


def test_scorecard_html_applies_pass_threshold_and_encodes_session_id():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    html = Path("evaluations/scorecard.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S)
    assert script is not None
    config = load_scorecard()

    def make_turn(tid, fraction, *, flags=None):
        questions = []
        for section in config["sections"]:
            subjects = []
            for subject in section["subjects"]:
                qs = []
                for q in subject["questions"]:
                    m = {
                        "status": "graded",
                        "score": fraction,
                        "reason": "",
                        "evidence": "",
                        "source": "rule",
                    }
                    qs.append({**q, "machine": m})
                subjects.append({**subject, "questions": qs})
            questions.append({**section, "subjects": subjects})
        return {
            "turn_id": tid,
            "timestamp": "2026-01-01T04:00:00+08:00",
            "sections": questions,
            "metrics": {},
            "nodes": ["voice.turn"],
            "notes": [],
            "flags": flags or [],
        }

    harness = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = process.env.SCORECARD_JS;
function run(report) {
  const els = new Map();
  const makeEl = () => ({
    textContent: '', innerHTML: '', value: '', disabled: false, hidden: false, open: false,
    children: [], dataset: {},
    querySelector: () => null,
    querySelectorAll: () => [],
    scrollIntoView() {},
    closest: () => null,
  });
  const doc = {
    getElementById(id) {
      if (id === 'data') return { textContent: JSON.stringify(report) };
      if (!els.has(id)) els.set(id, makeEl());
      return els.get(id);
    },
  };
  const ctx = vm.createContext({
    document: doc,
    window: { addEventListener() {} },
    Date, Math, Set, Map, Object, Array, Number, String, JSON, encodeURIComponent,
    URL: { createObjectURL: () => '', revokeObjectURL() {} },
    Blob: class {},
  });
  vm.runInContext(script, ctx);
  return { ctx, els, eval: code => vm.runInContext(code, ctx) };
}
const reports = JSON.parse(process.env.SCORECARD_REPORTS);
let r = run(reports.mixed);
assert.equal(r.els.get('where').innerHTML.includes('/sessions/mobile%3A123%2Fa%3Fb%3D1'), true);
assert.equal(r.eval('scoreGate({ done: true, timingOnly: false, g: 100, e: 79.99999999999 })'), '');
assert.equal(r.eval('scoreGate({ done: true, timingOnly: false, g: 100, e: 79.999 })'), '不通过');
assert.equal(r.eval('scoreGate({ done: false, timingOnly: false, g: 100, e: 0 })'), '');
assert.equal(r.eval('scoreGate({ done: true, timingOnly: true, g: 6, e: 0 })'), '');
assert.equal(r.els.get('session').innerHTML.includes('整场总分 · '), false);
assert.equal(r.els.get('session').innerHTML.includes('2 / 2 · 1'), true);
r.els.get('filter').value = 'issue';
r.ctx.summary();
assert.equal(r.els.get('list').innerHTML.includes('data-turn="0"'), true);
assert.equal(r.els.get('list').innerHTML.includes('data-turn="1"'), false);

r = run(reports.low_session);
assert.equal(r.els.get('session').innerHTML.includes('整场总分 · 不通过'), true);

r = run(reports.suspected_and_low);
assert.equal(r.els.get('session').innerHTML.includes('整场总分 · 需复核'), true);
assert.equal(r.els.get('session').innerHTML.includes('2 / 2 · 1'), true);
assert.equal(r.eval('gate(turns[0], { done: true, timingOnly: false, g: 100, e: 0 })'), '需复核');
assert.equal(r.eval('gate(turns[1], { done: true, timingOnly: false, g: 100, e: 70 })'), '不通过');

r = run(reports.custom_threshold);
assert.equal(r.els.get('session').innerHTML.includes('整场总分 · 不通过'), true);
"""
    base = {
        "project_id": "project",
        "session_id": "mobile:123/a?b=1",
        "base_url": "https://langfuse.example",
        "session": {"config_digest": "0" * 64},
        "config": {k: v for k, v in config.items() if k != "pass_threshold"},
    }
    reports = {
        "mixed": {**base, "turns": [make_turn("a", 0.7), make_turn("b", 1.0)]},
        "low_session": {**base, "turns": [make_turn("a", 0.7), make_turn("b", 0.8)]},
        "suspected_and_low": {
            **base,
            "turns": [
                make_turn(
                    "a",
                    0.9,
                    flags=[
                        {
                            "id": "f1",
                            "severity": "suspected",
                            "machine": {"severity": "suspected", "reason": "x"},
                        }
                    ],
                ),
                make_turn("b", 0.7),
            ],
        },
        "custom_threshold": {
            **base,
            "config": {**config, "pass_threshold": 0.9},
            "turns": [make_turn("a", 0.85)],
        },
    }
    proc = subprocess.run(
        [node, "-e", harness],
        env={"SCORECARD_JS": script.group(1), "SCORECARD_REPORTS": json.dumps(reports)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
