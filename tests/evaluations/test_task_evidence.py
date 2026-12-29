"""Only synthetic traces. Execution can disprove a full grade, never supply the expected tasks."""

import json
from unittest.mock import AsyncMock, Mock

import pytest

from app.core import evaluation_evidence as evidence
from evaluations.scorecard import _questions, load_scorecard
from evaluations.scorecard_judge import judge_turn
from evaluations.voice_scorecard import build_report, rule_evidence
from evaluations.voice_sync import VoiceScorer, _Status

TRACE = "a" * 32
CASE = {"user": "¿Lloverá mañana? Envíame un aviso si llueve.", "answer": "Se espera lluvia."}
FULL = {"source": "llm", "score": 1, "reason": "已核对"}


@pytest.mark.parametrize("enabled", [True, False])
def test_plan_summary_is_private_bounded_and_independent_of_judge(monkeypatch, enabled):
    metadata, scores = {}, {}
    monkeypatch.setattr(evidence, "update_current_observation_metadata", metadata.update)
    monkeypatch.setattr(evidence, "record_online_score", scores.__setitem__)
    with evidence.capture_evidence(enabled=enabled) as captured:
        with evidence.plan_evidence() as log:
            assert (log is captured) == enabled
            log.plan("private text", "completed", index=0)
            log.plan("map", "private text", index=0)
            log.plan("video", "completed", index=4)
            log.plan("map", "completed", index=0, depends_on=[True])
            log.plan("email", "condition_unmet", index=1, depends_on=[0])
            log.plan("weather", "succeeded", index=0, order=0)
        assert ("plan" in captured.judge_snapshot()) == enabled
    assert evidence.current_evidence() is None
    assert scores == {
        "plan_task_count": 2,
        "plan_incomplete": 0,
        "plan_dependency_error": 0,
        "plan_invalid_calls": 0,
        "plan_unverified": 0,
    }
    assert metadata == {"task_execution": log.plan_results, **scores}
    assert [t["status"] for t in log.plan_results] == ["completed", "condition_unmet"]
    assert "private text" not in json.dumps(metadata)


@pytest.mark.parametrize("status", ["partial", "invalid", "failed", "blocked", "omitted"])
def test_failed_subtask_prevents_full_result(status):
    log = evidence.EvaluationEvidence()
    log.plan("tasks", "completed", index=0, order=0)
    log.plan("image", status, index=1, depends_on=[0])
    metrics = evidence.plan_diagnostics(log.snapshot()["plan"])
    assert metrics["plan_incomplete"] == 1
    assert metrics["plan_invalid_calls"] == int(status == "invalid")


@pytest.mark.parametrize(
    ("index", "order", "status", "expected"),
    [
        (2, 1, "completed", "plan_incomplete"),
        (1, 0, "completed", "plan_dependency_error"),
        (1, None, "completed", "plan_unverified"),
        (1, None, "pending_confirmation", "plan_unverified"),
        (1, None, "pending", "plan_unverified"),
    ],
)
def test_dependencies_use_actual_execution_batches(index, order, status, expected):
    log = evidence.EvaluationEvidence()
    log.plan("archive", "completed", index=0, order=0)
    log.plan("email", status, index=index, depends_on=[0], order=order)
    assert evidence.plan_diagnostics(log.snapshot()["plan"])[expected] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "has_proof", "gap"),
    [
        ("completed", False, "missing_source"),
        ("partial", True, "incomplete_plan"),
        ("pending_confirmation", True, "unverified_plan"),
        ("condition_unmet", True, None),
    ],
)
async def test_multilingual_plan_cannot_be_its_own_proof(status, has_proof, gap):
    log = evidence.EvaluationEvidence()
    log.plan("weather", "completed", index=0, order=0)
    log.plan("email", status, index=1, depends_on=[0], order=1)
    case = {**CASE, **log.snapshot()}
    proof = {"user": "mañana", "answer": "lluvia", "plan": "weather"}
    if has_proof:
        if status == "condition_unmet":
            case["answer"] = "No se espera lluvia."
        case["tool_result"] = proof["tool_result"] = case["answer"]
    model = Mock()
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value={
            "marks": [{"id": "task.result", "score": 1, "reason": "OK", "evidence": proof}]
        }
    )
    result = await judge_turn(model, case, load_scorecard())
    assert result["task.result"].get("gap") == gap
    assert result["task.result"].get("score") == (None if gap else 1)
    assert "mañana" not in str(result)
    assert "weather" not in str(result)


@pytest.mark.asyncio
async def test_untrusted_plan_content_never_reaches_judge():
    model = Mock()
    with pytest.raises(ValueError, match="Invalid task execution record") as exc:
        await judge_turn(model, {**CASE, "plan": '[{"message":"private text"}]'}, load_scorecard())
    assert "private text" not in str(exc.value)
    model.with_structured_output.assert_not_called()


@pytest.mark.asyncio
async def test_voice_sync_propagates_unverified_action_to_judge_status(monkeypatch):
    log = evidence.EvaluationEvidence()
    log.plan("email", "pending_confirmation", index=0)
    scorer = VoiceScorer(Mock())
    dispatch = AsyncMock(return_value=(_Status("judged", 1), {"task.result": FULL}))
    monkeypatch.setattr(scorer, "_dispatch", dispatch)
    statuses = {}
    marks = await scorer._judge({TRACE: (CASE, log)}, statuses=statuses)
    dispatch.assert_awaited_once_with({**CASE, **log.snapshot()})
    assert marks[TRACE]["task.result"]["status"] == "pending"
    assert statuses[TRACE].reason == "unsupported"


def test_filler_cannot_earn_answer_latency_credit():
    targets = {"latency.first": 2000, "latency.playback": 4000}
    row = {
        "nodes": ["voice.turn"],
        "metrics": {
            "turn_filler_used": [1],
            "turn_e2e_ttfa_ms": [10],
            "first_playback_ack_ms": [20],
        },
    }
    assert not rule_evidence(row, targets)[0]
    row["metrics"].update({"turn_answer_ttfa_ms": [3000], "answer_playback_ack_ms": [8000]})
    points, _ = rule_evidence(row, targets)
    assert points["latency.first"]["score"] == 0.5
    assert points["latency.playback"]["score"] == 0


@pytest.mark.parametrize(
    ("metrics", "expected_tools"),
    [
        ({"plan_dependency_error": [1]}, None),
        ({"plan_dependency_error": [1, 0], "plan_unverified": [0]}, None),
        ({"plan_incomplete": [1]}, None),
        ({"plan_invalid_calls": [1]}, None),
        ({"plan_unverified": [1]}, None),
        ({"plan_task_count": [2]}, ["maps_geo", "maps_distance"]),
        ({"plan_task_count": [2]}, ["maps_distance", "maps_geo", "email.send"]),
        ({"plan_task_count": [2]}, ["maps_distance", "maps_geo", "image.submit"]),
        ({"plan_task_count": [2]}, ["maps_distance", "maps_geo", "video.submit"]),
    ],
)
def test_report_checks_independent_expected_tools_and_late_evidence(metrics, expected_tools):
    turn = {
        "trace_id": TRACE,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "nodes": ["chat.turn", "map.maps_distance", "map.maps_geo"],
        "metrics": metrics,
    }
    report = build_report(
        {"project_id": "p", "session_id": "s", "turns": [turn]},
        load_scorecard(),
        judgments={TRACE: {"task.result": FULL}},
        references={TRACE: {"expected_tools": expected_tools}} if expected_tools else None,
    )
    grades = {q["id"]: q["machine"] for q in _questions(report["turns"][0])}
    assert grades["task.result"]["status"] == "pending"
    if "plan_dependency_error" in metrics:
        if len(metrics["plan_dependency_error"]) > 1:
            assert grades["orchestration.order"]["score"] is None
            assert grades["task.result"]["gap"] == "unverified_plan"
        else:
            assert grades["orchestration.order"]["score"] == 0
