"""Only bounded machine decisions may be carried forward on the original trace."""

import json
from types import SimpleNamespace as Row
from unittest.mock import Mock

import pytest

from evaluations.online_evidence import judgment_metadata, merge_judgments, read_judgments
from evaluations.scorecard import _digest, load_scorecard, score_turn

A, B = "a" * 32, "b" * 32
CONFIG = load_scorecard()
KEY = "voice_marks_v1"


def _page(*rows, cursor=None):
    return Row(data=rows, meta=Row(cursor=cursor))


def _score(tid, marks, **overrides):
    fields = {
        "subject": Row(kind="trace", id=tid),
        "name": "card_status",
        "source": "API",
        "data_type": "CATEGORICAL",
        "metadata": {"scorecard_digest": _digest(CONFIG), KEY: marks},
        "comment": "private comment",
    }
    return Row(**{**fields, **overrides})


def _sdk(*pages):
    sdk = Mock()
    sdk.api.scores_v3.get_many_v3.side_effect = pages
    return sdk


def test_only_original_business_and_tool_machine_decisions_survive_review():
    mark = {"source": "llm", "reason": "private message", "evidence": "private text"}
    machine = {
        "intent.main": {**mark, "score": 0.25},
        "intent.context": {**mark, "status": "na"},
        "task.result": {**mark, "status": "pending"},
        "params.required": {**mark, "status": "missed"},
        "skill.selection": {**mark, "score": 0},
        "quality.correct": {**mark, "source": "rule", "score": 1},
        "asr.text": {**mark, "score": 1},
    }
    human = {
        "reviewer": "private name",
        "intent.main": {"score": 1, "reason": "private review"},
        "task.honesty": {"score": 0, "reason": "private review"},
    }
    card = score_turn(A, machine, reviews=human, config=CONFIG)
    meta = judgment_metadata(card)
    assert meta.keys() == {KEY}
    assert json.loads(meta[KEY]) == {
        "intent.main": 0.25,
        "intent.context": "na",
        "params.required": "missed",
        "skill.selection": 0,
    }
    assert "private" not in str(meta)
    assert judgment_metadata(score_turn(B, {}, reviews=human, config=CONFIG)) == {}
    sdk = _sdk(_page(_score(A, meta[KEY])))
    restored = read_judgments(sdk, [A, B], CONFIG)
    assert set(restored) == {A} and "private" not in str(restored)
    assert all(m["source"] == "llm" for m in restored[A].values())
    assert judgment_metadata(score_turn(A, restored[A], config=CONFIG)) == meta


def test_cursor_pagination_and_trace_batch_boundaries():
    tids = [f"{i:032x}" for i in range(31)]
    first, second, last = tids[0], tids[1], tids[-1]
    sdk = _sdk(
        _page(_score(first, {"intent.main": 0}), _score(last, "bad"), cursor="next"),
        _page(_score(second, '{"intent.main":0.5}')),
        _page(_score(last, {"intent.main": 1}), _score(first, "bad")),
    )
    results = read_judgments(sdk, tids, CONFIG)
    assert {tid: marks["intent.main"]["score"] for tid, marks in results.items()} == {
        first: 0,
        second: 0.5,
        last: 1,
    }
    requests = [call.kwargs for call in sdk.api.scores_v3.get_many_v3.call_args_list]
    assert [r["cursor"] for r in requests] == [None, "next", None]
    assert [r["trace_id"].split(",") for r in requests] == [tids[:30], tids[:30], [last]]
    for params in requests:
        assert params["name"] == "card_status" and params["source"] == "API"
        assert params["data_type"] == "CATEGORICAL" and params["fields"] == "subject,details"


def test_unrelated_scope_source_and_rubric_are_skipped_before_decoding():
    sdk = _sdk(
        _page(
            _score(B, "bad"),
            _score(A, "bad", subject=None),
            _score(A, "bad", subject=Row(kind="observation", id=A, trace_id=A)),
            _score(A, "bad", subject=Row(kind="session", id=A)),
            _score(A, "bad", name="card_gate"),
            _score(A, "bad", source="ANNOTATION"),
            _score(A, "bad", source="EVAL"),
            _score(A, "bad", data_type="NUMERIC"),
            _score(A, "bad", metadata=None),
            _score(A, "bad", metadata={"scorecard_digest": _digest(CONFIG)}),
            _score(A, "bad", metadata={"scorecard_digest": "other", KEY: "bad"}),
        )
    )
    assert read_judgments(sdk, [A], CONFIG) == {}
    changed = load_scorecard()
    changed["targets_ms"]["latency.first"] += 1
    assert read_judgments(_sdk(_page(_score(A, "bad"))), [A], changed) == {}


@pytest.mark.parametrize(
    "invalid",
    [True, None, -0.01, 1.1, float("nan"), float("inf"), "0.5", "pending", "private", {}, []],
)
def test_invalid_machine_values_cannot_be_regraded(invalid):
    sdk = _sdk(_page(_score(A, {"intent.main": invalid})))
    with pytest.raises(ValueError):
        read_judgments(sdk, [A], CONFIG)


@pytest.mark.parametrize("invalid", ["{", "[]", None, {"voice.unknown": 1}, {"asr.text": 1}])
def test_malformed_or_out_of_scope_payload_is_rejected(invalid):
    with pytest.raises(ValueError):
        read_judgments(_sdk(_page(_score(A, invalid))), [A], CONFIG)


def test_duplicate_trace_verdicts_across_pages_are_not_silently_overwritten():
    sdk = _sdk(
        _page(_score(A, {"intent.main": 0}), cursor="next"),
        _page(_score(A, {"intent.main": 1})),
    )
    with pytest.raises(ValueError):
        read_judgments(sdk, [A], CONFIG)


def test_late_judgments_only_fill_the_expected_traces_and_unanswered_questions():
    full = {"source": "llm", "score": 1}
    missed = {"source": "llm", "status": "missed", "score": 0}
    pending = {"source": "llm", "status": "pending"}
    prior = {
        A: {"intent.main": missed, "retrieval.use": pending, "intent.context": {"status": "na"}}
    }
    grades = {
        k: full
        for k in ["intent.main", "intent.context", "retrieval.use", "distill.facts", "task.result"]
    }
    merged = merge_judgments(prior, {A: grades, B: grades}, {A})
    assert set(merged) == {A}
    assert merged[A]["intent.main"] == missed and merged[A]["intent.context"]["status"] == "na"
    assert merged[A]["distill.facts"] == merged[A]["retrieval.use"] == full
    assert merged[A]["task.result"]["status"] == "pending" and "distill.facts" not in prior[A]
    assert merge_judgments(merged, {A: grades}, {A}) == merged


@pytest.mark.parametrize(
    "code", ["quality.correct", "intent.main", "task.honesty", "skill.selection"]
)
@pytest.mark.parametrize("completion_first", [True, False])
def test_conflicting_completion_preserves_original_without_counting_it(code, completion_first):
    full = {
        "source": "llm",
        "score": 1,
        "reason": "private",
        "judge_model": "deepseek-v4-pro",
        "evidence": "user、answer、reference",
    }
    task = {A: {"task.result": full}}
    failure = {A: {code: {"source": "llm", "reason": "private", "score": 0}}}
    first, second = (task, failure) if completion_first else (failure, task)
    merged = merge_judgments(first, second, {A})
    held = merged[A]["task.result"]
    assert held["status"] == "pending" and held["gap"] == "conflict"
    assert held["score"] is None and held["disputed"] == full
    assert task[A]["task.result"]["score"] == 1
    assert merge_judgments(merged, {A: {"task.result": {**full, "score": 0.5}}}, {A}) == merged
    card = score_turn(A, merged[A], config=CONFIG)
    assert card["score"] == 0 and card["machine_score"] == 0
    meta = judgment_metadata(card)
    assert "private" not in str(meta)
    assert "task.result" not in json.loads(meta[KEY])
    restored = read_judgments(
        _sdk(_page(_score(A, None, metadata={**meta, "scorecard_digest": _digest(CONFIG)}))),
        [A],
        CONFIG,
    )
    dispute = restored[A]["task.result"]
    assert dispute["score"] is None and dispute["disputed"]["score"] == 1
    assert dispute["disputed"]["judge_model"] == full["judge_model"]
    assert dispute["disputed"]["evidence"] == full["evidence"]
    assert judgment_metadata(score_turn(A, restored[A], config=CONFIG)) == meta


def test_stored_legacy_completion_conflict_is_held_even_without_a_new_judgment():
    sdk = _sdk(_page(_score(A, {"task.result": 1, "task.honesty": "missed"})))
    decision = read_judgments(sdk, [A], CONFIG)[A]["task.result"]
    assert decision["status"] == "pending" and decision["disputed"]["score"] == 1


@pytest.mark.parametrize("invalid", [[True], [1.1], [], [1, "private", "private"], [1, "extra"]])
def test_disputed_scores_are_validated_as_strictly_as_regular_verdicts(invalid):
    meta = {
        "scorecard_digest": _digest(CONFIG),
        KEY: {},
        "voice_pending_v1": {"task.result": "conflict"},
        "voice_disputed_v1": {"task.result": invalid},
    }
    with pytest.raises(ValueError):
        read_judgments(_sdk(_page(_score(A, {}, metadata=meta))), [A], CONFIG)


def test_model_and_cited_fields_round_trip_per_question_without_quotes_or_free_text():
    sample = {"source": "llm", "reason": "private", "score": 0.5, "judge_model": "deepseek-v4-pro"}
    grades = {
        "intent.context": {**sample, "evidence": "user、answer、context"},
        "distill.scope": {
            **sample,
            "judge_model": "deepseek-v4.1-flash",
            "evidence": "user、answer、memory_saved",
        },
        "intent.main": {**sample, "evidence": "user、answer、private"},
        "retrieval.use": {**sample, "judge_model": "private", "evidence": "user、answer、memory"},
    }
    meta: dict = judgment_metadata(score_turn(A, grades, config=CONFIG))
    assert "private" not in str(meta)
    restored = read_judgments(
        _sdk(_page(_score(A, None, metadata={**meta, "scorecard_digest": _digest(CONFIG)}))),
        [A],
        CONFIG,
    )[A]
    assert restored["distill.scope"]["judge_model"] == "deepseek-v4.1-flash"
    assert restored["intent.context"]["evidence"] == "user、answer、context"
    assert (
        "judge_model" not in restored["intent.main"]
        and "judge_model" not in restored["retrieval.use"]
    )
    assert judgment_metadata(score_turn(A, restored, config=CONFIG)) == meta
    meta["voice_evidence_v1"] = {"intent.context": ["deepseek-v4-pro", "user、answer、private"]}
    with pytest.raises(ValueError, match="Unsafe stored evidence"):
        read_judgments(
            _sdk(_page(_score(A, None, metadata={**meta, "scorecard_digest": _digest(CONFIG)}))),
            [A],
            CONFIG,
        )
