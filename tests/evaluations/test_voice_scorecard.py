"""Offline session reads and score writes using only synthetic measurements."""

import json
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace as Row
from unittest.mock import Mock

import pytest
from langfuse.api import ScoreBody
from langfuse.api.core.pydantic_utilities import parse_obj_as
from langfuse.api.scores_v3.types.score_v3 import ScoreV3_Categorical

from evaluations.online_evidence import merge_judgments
from evaluations.scorecard import annotation_questions, load_scorecard
from evaluations.voice_scorecard import (
    build_report,
    fetch_session,
    publish,
    rule_evidence,
)

A, B = "a" * 32, "b" * 32
START = datetime(2026, 1, 1, 23, 59, tzinfo=UTC)
TARGETS = {"latency.first": 2000, "latency.playback": 4000}


def _section(section, **areas) -> dict:
    subjects = []
    for subject, suffixes in areas.items():
        questions = [
            dict(id=f"{subject}.{key}", name=key, weight=12.5, rubric=key) for key in suffixes
        ]
        subjects.append(dict(id=subject, name=subject, weight=25, questions=questions))
    return dict(id=section, name=section, weight=25 * len(subjects), subjects=subjects)


CONFIG = {
    "schema_version": 1,
    "targets_ms": TARGETS,
    "sections": [
        _section("business", intent=["main", "context"]),
        _section("voice", latency=["first", "playback"]),
        _section("tools", skill=["selection", "scope"], orchestration=["order", "count"]),
    ],
}


def _page(*items, cursor=None):
    return Row(data=items, meta=Row(cursor=cursor))


def _sdk():
    sdk = Mock()
    sdk.api.projects.get.return_value = _page(Row(id="project"))
    sdk.api.scores_v3.get_many_v3.return_value = _page()
    return sdk


def _span(tid=A, name="voice.turn", ident="turn", session="session"):
    start = START if tid == A else START + timedelta(minutes=2)
    return Row(
        id=ident,
        trace_id=tid,
        name=name,
        start_time=start,
        session_id=session,
        project_id="project",
    )


def test_fetch_scopes_and_groups_pages_without_requesting_content():
    sdk = _sdk()
    spans = sdk.api.observations.get_many
    spans.side_effect = [
        _page(_span(B), _span(A, "voice.asr", "asr"), _span("c" * 32, "voice.asr"), cursor="s"),
        _page(_span(A), _span(B), _span(B, "not-public", "hidden")),
    ]
    first = Row(id="one", name="voice_ux", value=0.8, subject=Row(kind="trace", id=A))
    second = Row(id="two", name="tts_retries", value=1, subject=Row(kind="observation", trace_id=B))
    scores = sdk.api.scores_v3.get_many_v3
    scores.side_effect = [_page(first, cursor="next"), _page(first, second, Row(name="other"))]
    snapshot = fetch_session(sdk, "project", "session")
    rows = snapshot["turns"]
    assert snapshot["asr_only_count"] == 1 and "c" * 32 not in str(snapshot)
    assert rows[0]["node_refs"] == {"voice.asr": ["asr"], "voice.turn": ["turn"]}
    assert rows[1]["node_refs"] == {"voice.turn": ["turn"]}
    assert [r["trace_id"] for r in rows] == [A, B]
    assert rows[0]["nodes"] == ["voice.asr", "voice.turn"]
    assert rows[1]["nodes"] == ["voice.turn"]
    assert [r["metrics"] for r in rows] == [{"voice_ux": [0.8]}, {"tts_retries": [1]}]
    assert spans.call_args.kwargs["fields"] == "core,basic"
    assert json.loads(spans.call_args.kwargs["filter"])[0]["value"] == "session"
    assert scores.call_args.kwargs["fields"] == "subject"
    assert set(scores.call_args.kwargs["trace_id"].split(",")) == {A, B}
    assert scores.call_args.kwargs["cursor"] == "next"
    assert all("annotations" not in row for row in rows)


def test_fetch_deduplicates_asr_only_traces_and_rejects_conflicting_ids():
    sdk = _sdk()
    one = _span(B, "voice.asr", "only_asr")
    sdk.api.observations.get_many.return_value = _page(
        _span(), one, one, _span(B, "voice.asr", "another_asr"), _span("c" * 32, "voice.tts")
    )
    snapshot = fetch_session(sdk, "project", "session")
    assert B not in str(snapshot) and "only_asr" not in str(snapshot)
    assert build_report(snapshot, CONFIG)["asr_only_count"] == 1
    sdk.api.observations.get_many.return_value = _page(_span(), _span(A, "voice.tts"))
    with pytest.raises(ValueError, match="Conflicting observation"):
        fetch_session(sdk, "project", "session")


def test_text_turn_uses_real_root_and_never_scores_voice_from_stale_evidence():
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(_span(A, "chat.turn", "chat"))
    config = load_scorecard()
    snapshot = fetch_session(sdk, "project", "session", config=config)
    row = snapshot["turns"][0]
    assert row["node_refs"] == {"chat.turn": ["chat"]}
    row["metrics"] = {"turn_e2e_ttfa_ms": [3000], "first_playback_ack_ms": [5123]}
    row["annotations"] = {_annotation_name("latency.first", config): [0]}
    mark = {
        "score": 0.25,
        "source": "llm",
        "reason": "private",
        "judge_model": "deepseek-v4-pro",
        "evidence": "user、answer",
    }
    report = build_report(snapshot, config, judgments={A: {"intent.main": mark}})
    card = report["turns"][0]
    assert card["applicable_weight"] == 70 and card["sections"][1]["status"] == "na"
    assert not card["notes"]
    writes = _publish_rows(report)
    assert not any(w["name"] in {"card_timing_pct", "card_voice", "card_latency"} for w in writes)
    assert all("播放回执" not in w.get("comment", "") for w in writes)
    q = next(w for w in writes if w["name"] == "card_obs_intent.main")
    assert q["observation_id"] == "chat" and "确认主要诉求" in q["comment"]
    assert q["metadata"]["judge_model"] == "deepseek-v4-pro"
    assert "deepseek-v4-pro，依据提问、回答" in q["comment"]
    assert q["metadata"]["evidence_fields"] == "user、answer"
    assert "private" not in str(writes)
    row["nodes"].append("voice.turn")
    with pytest.raises(ValueError, match="Unexpected observation"):
        build_report(snapshot, config)
    sdk.api.observations.get_many.return_value = _page(_span(), _span(A, "chat.turn", "chat"))
    with pytest.raises(ValueError, match="Multiple turns"):
        fetch_session(sdk, "project", "session")


def _annotation_name(code, config=CONFIG):
    return next(k for k, q in annotation_questions(config).items() if q["id"] == code)


def _annotation(ident, value, **overrides):
    fields = {
        "id": ident,
        "name": _annotation_name("intent.main"),
        "value": value,
        "project_id": "project",
        "subject": Row(kind="trace", id=A),
        "data_type": "NUMERIC",
        "source": "ANNOTATION",
        "comment": "private comment",
        "author_user_id": "private author",
    }
    return Row(**{**fields, **overrides})


def test_only_native_numeric_trace_annotations_of_the_active_rubric_are_imported():
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(_span(A), _span(B))
    scores = sdk.api.scores_v3.get_many_v3
    scores.side_effect = [
        _page(
            _annotation("one", 10),
            _annotation("api", 3, source="API"),
            _annotation("auto", 4, source="EVAL"),
            _annotation("other", 5, name=_annotation_name("intent.main", load_scorecard())),
            _annotation("span", 6, subject=Row(kind="observation", trace_id=A)),
            _annotation("bad-type", 1, data_type="BOOLEAN"),
            _annotation("missing", 1, source=None),
            cursor="next",
        ),
        _page(_annotation("one", 10), _annotation("same", 10.0)),
    ]
    snapshot = fetch_session(sdk, "project", "session", config=CONFIG)
    first, second = snapshot["turns"]
    name = _annotation_name("intent.main")
    assert first["annotations"] == {name: [10]} and not first["metrics"]
    assert "annotations" not in second and "private" not in str(snapshot)
    assert scores.call_args.kwargs["fields"] == "subject"
    assert scores.call_args.kwargs["data_type"] == "NUMERIC,BOOLEAN"
    assert name in scores.call_args.kwargs["name"].split(",")
    report = build_report(snapshot, CONFIG)
    assert report["turns"][0]["score"] == 80
    assert report["turns"][0]["machine_score"] is None
    assert report["session"]["graded_weight"] == 12.5


def test_conflicting_native_scores_hold_one_question_until_local_review():
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(_span())
    config = load_scorecard()
    name = _annotation_name("intent.main", config)
    other = _annotation_name("intent.context", config)
    sdk.api.scores_v3.get_many_v3.return_value = _page(
        _annotation("one", 4, name=name),
        _annotation("two", 8, name=name),
        _annotation("context", 0, name=other),
    )
    snapshot = fetch_session(sdk, "project", "session")
    assert snapshot["turns"][0]["annotations"] == {name: [4, 8], other: [0]}
    judgment = {A: {"intent.main": {"source": "llm", "reason": "系统判定", "score": 1}}}
    turn = build_report(snapshot, config, judgments=judgment)["turns"][0]
    first, context = turn["sections"][0]["subjects"][0]["questions"]
    assert first["status"] == "pending" and first["score"] is None
    assert first["source"] == "langfuse" and first["machine"]["score"] == 1
    assert context["source"] == "langfuse" and context["score"] == 0
    assert turn["score"] == 0 and turn["graded_weight"] == 6
    assert any("冲突" in note for note in turn["notes"])
    pending = {A: {"intent.main": {"status": "pending"}}}
    unresolved = build_report(snapshot, config, reviews=pending)["turns"][0]
    assert any("4 至 8" in note for note in unresolved["notes"])
    local = {A: {"intent.main": {"score": 0.5, "reason": "复核确认"}}}
    result = build_report(snapshot, config, judgments=judgment, reviews=local)["turns"][0]
    assert result["score"] == 30 and result["machine_score"] == 100
    first, context = result["sections"][0]["subjects"][0]["questions"]
    assert first["source"] == "human" and context["source"] == "langfuse"
    assert not any("冲突" in note for note in result["notes"])


@pytest.mark.parametrize("value", [True, "1", -1, 12.6, float("inf"), float("nan")])
def test_native_points_are_checked_even_if_local_override_exists(value):
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(_span())
    sdk.api.scores_v3.get_many_v3.return_value = _page(_annotation("a", value))
    with pytest.raises(ValueError, match="annotation points"):
        fetch_session(sdk, "project", "session", config=CONFIG)
    snapshot = _snapshot()
    snapshot["turns"][0]["annotations"] = {_annotation_name("intent.main"): [value]}
    with pytest.raises(ValueError, match="annotation points"):
        build_report(snapshot, CONFIG, reviews={A: {"intent.main": {"score": 1, "reason": "本地"}}})


def test_snapshot_annotations_require_matching_rubric_and_nonempty_lists():
    snapshot = _snapshot()
    name = _annotation_name("latency.first")
    for malformed in (None, [], {"unknown": [1]}, {name: []}, {name: 1}):
        snapshot["turns"][0]["annotations"] = malformed
        with pytest.raises(ValueError):
            build_report(snapshot, CONFIG)
    snapshot["turns"][0]["annotations"] = {name: [6.25, 6.25]}
    with pytest.raises(ValueError, match="rubric"):
        build_report(snapshot, load_scorecard())
    turn = build_report(snapshot, CONFIG)["turns"][0]
    q = turn["sections"][1]["subjects"][0]["questions"][0]
    assert q["score"] == 50 and q["machine"]["score"] == 1 and q["evidence"] == name
    assert q["review"]["source"] == "langfuse" and "看板" in q["reason"]


def test_fetch_uses_absolute_time_and_never_treats_a_boolean_as_milliseconds():
    sdk = _sdk()
    later = _span(B)
    later.start_time = later.start_time.astimezone(timezone(timedelta(hours=-8)))
    sdk.api.observations.get_many.return_value = _page(later, _span())
    fields = dict(value=True, data_type="BOOLEAN", subject=Row(kind="trace", id=A))
    sdk.api.scores_v3.get_many_v3.return_value = _page(
        Row(id="one", name="asr_accepted", **fields),
        Row(id="two", name="turn_e2e_ttfa_ms", **fields),
    )
    first, second = fetch_session(sdk, "project", "session")["turns"]
    assert (first["trace_id"], second["trace_id"]) == (A, B)
    assert first["metrics"] == {"asr_accepted": [1]}


@pytest.mark.parametrize("failure", ["project", "session", "trace", "two_turns"])
def test_fetch_rejects_wrong_scope_and_ambiguous_turns(failure):
    sdk = _sdk()
    spans = [_span(session="other" if failure == "session" else "session")]
    if failure == "two_turns":
        spans.append(_span(ident="other"))
    sdk.api.observations.get_many.return_value = _page(*spans)
    if failure == "trace":
        sdk.api.scores_v3.get_many_v3.return_value = _page(
            Row(id="bad", name="voice_ux", value=1, subject=Row(kind="trace", id=B))
        )
    with pytest.raises(ValueError):
        fetch_session(sdk, "other" if failure == "project" else "project", "session")


def test_rule_distinguishes_duplicate_and_conflicting_scores():
    row = {
        "nodes": ["voice.turn"],
        "metrics": {
            "voice_ux": [1, 1],
            "turn_e2e_ttfa_ms": [3000, 3000],
            "first_playback_ack_ms": [4000, 9000],
            "user_interrupted": [0],
            "asr_accepted": [1],
        },
    }
    marks, notes = rule_evidence(row, TARGETS)
    assert marks.keys() == {"latency.first", "interrupt.stop", "interrupt.recover"}
    assert marks["latency.first"]["score"] == 0.5 and marks["interrupt.stop"]["status"] == "na"
    assert any("冲突" in n for n in notes) and any("同值" in n for n in notes)
    row["nodes"].append("voice.barge_in")
    assert rule_evidence(row, TARGETS)[0].keys() == {"latency.first"}


@pytest.mark.parametrize("values", [[], [-1], [float("nan")], [float("inf")], ["100"], [True]])
def test_rule_rejects_invalid_metrics(values):
    with pytest.raises(ValueError):
        rule_evidence({"nodes": [], "metrics": {"turn_e2e_ttfa_ms": values}}, TARGETS)


def _snapshot():
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(_span(B), _span(A))
    snapshot = fetch_session(sdk, "project", "session")
    for row in snapshot["turns"]:
        row["metrics"] = {"turn_e2e_ttfa_ms": [1000], "first_playback_ack_ms": [4000]}
    return snapshot


@pytest.mark.parametrize(
    "refs",
    [
        {"voice.turn": ["ok", "extra"]},
        {"voice.turn": ["bad/id"]},
        {"voice.turn": ["same"], "voice.asr": ["same"]},
        {"voice.turn": "string"},
        {"voice.turn": [False]},
        {"voice.asr": ["a"]},
        {},
        None,
    ],
)
def test_report_rejects_invalid_observation_refs(refs):
    snapshot = _snapshot()
    row = snapshot["turns"][0]
    row["node_refs"] = refs
    if isinstance(refs, dict) and "voice.asr" in refs:
        row["nodes"].append("voice.asr")
    with pytest.raises(ValueError, match="observation"):
        build_report(snapshot, CONFIG)


@pytest.mark.parametrize("value", [-1, True, "1", 1.5])
def test_report_rejects_invalid_asr_only_counts(value):
    with pytest.raises(ValueError, match="ASR-only"):
        build_report({**_snapshot(), "asr_only_count": value}, CONFIG)


@pytest.mark.parametrize(
    "signals",
    [
        {"user_interrupted": [1]},
        {"user_interrupted": [0, 1]},
        {"user_interrupted": [0], "barge_in_cutoff_ms": [0]},
        {"user_interrupted": [0], "barge_in_overrun_ms": [0]},
    ],
)
def test_cancellation_signal_requires_review_and_prevents_scoring_unspoken_text(signals):
    snapshot = _snapshot()
    row = snapshot["turns"][0]
    row["metrics"] = signals
    points, notes = rule_evidence(row, TARGETS)
    assert not points and any("取消记录" in n for n in notes)

    refs: dict[str, dict] = {A: {"tts_reference": "这是合成内容", "tts_hypothesis": "这是合成内容"}}
    config = load_scorecard()
    report = build_report(snapshot, config, references=refs)
    assert report["turns"][0]["score"] is None
    refs[A]["tts_before_interrupt"] = True
    report = build_report(snapshot, config, references=refs)
    assert report["turns"][0]["graded_weight"] == 6


def test_technical_outcomes_alone_cannot_prove_semantic_success_or_missed_work():
    row = {
        "nodes": ["voice.turn", "memory.reflection", "map.lookup", "map.maps_geo"],
        "metrics": {
            "memory_reflection_ok": [0],
            "memory_items_promoted": [0],
            "map_tool_ok": [1],
            "map_hops": [1],
            "llm_tool_valid": [1],
        },
    }
    points, notes = rule_evidence(row, TARGETS)
    assert not points
    assert any("提炼失败" in n for n in notes) and any("地图调用" in n for n in notes)


@pytest.mark.parametrize("field", ["references", "reviews", "judgments"])
def test_report_rejects_unknown_turn(field):
    with pytest.raises(ValueError):
        build_report(_snapshot(), CONFIG, **{field: {"unknown": {}}})


@pytest.mark.parametrize(
    "key, source",
    [("latency.first", "llm"), ("intent.main", "human"), ("flags", "llm"), ("bogus", "llm")],
)
def test_report_rejects_invalid_judgments_even_if_timing_is_missing(key, source):
    snapshot = _snapshot()
    snapshot["turns"][0]["metrics"] = {}
    mark = {"score": 1, "reason": "fake", "source": source}
    with pytest.raises(ValueError):
        build_report(snapshot, CONFIG, judgments={A: {key: mark}})


def test_report_prefers_tool_reference_over_judge_and_rejects_ambiguous_turns():
    snapshot = _snapshot()
    judgment = {"score": 1, "reason": "fake", "source": "llm"}
    report = build_report(
        snapshot,
        CONFIG,
        references={A: {"expected_tools": ["maps_geo"]}},
        judgments={A: {"skill.selection": judgment}},
    )
    selection = report["turns"][0]["sections"][2]["subjects"][0]["questions"][0]
    assert selection["source"] == "reference" and selection["score"] == 0
    snapshot["turns"].append(snapshot["turns"][0])
    with pytest.raises(ValueError):
        build_report(snapshot, CONFIG)


def test_publish_only_complete_totals_and_reuse_subject_ids_and_original_dates():
    snapshot = _snapshot()
    snapshot["turns"].reverse()
    manual = {
        q["id"]: {"score": 1, "reason": "private"}
        for section in CONFIG["sections"]
        if section["id"] != "voice"
        for subject in section["subjects"]
        for q in subject["questions"]
    }
    machine = {"intent.main": {"score": 0.25, "reason": "private", "source": "llm"}}
    report = build_report(snapshot, CONFIG, judgments={B: machine}, reviews={B: manual})
    assert report["session"]["turn_ids"] == [A, B]
    assert report["session"]["status"] == "provisional"
    sdk = _sdk()
    count = publish(sdk, report)
    writes = [call.kwargs for call in sdk.create_score.call_args_list]
    assert count == len(writes) == len({w["score_id"] for w in writes})
    assert [w["trace_id"] for w in writes if w["name"] == "card_total"] == [B]
    by_name = {w["name"]: w["value"] for w in writes if w.get("trace_id") == B}
    assert by_name["card_q_intent.main"] == by_name["card_human_intent.main"] == 100
    assert by_name["card_auto_intent.main"] == 25
    assert by_name["card_scope"] == "complete"
    assert by_name["card_total"] == by_name["card_assessed_pct"] == 100
    assert by_name["card_timing_pct"] == 100
    status = next(w for w in writes if w.get("trace_id") == B and w["name"] == "card_status")
    assert json.loads(status["metadata"]["voice_marks_v1"]) == {"intent.main": 0.25}
    assert status["metadata"]["scorecard_digest"] == report["session"]["config_digest"]
    assert all("voice_marks_v1" not in w["metadata"] for w in writes if w is not status)
    comments = {w["name"]: w.get("comment") for w in writes if w.get("trace_id") == B}
    assert "模型" in comments["card_auto_intent.main"]
    assert "人工复核" in comments["card_human_intent.main"]
    assert comments["card_auto_intent.main"] != comments["card_q_intent.main"]
    assert "card_auto_intent.context" not in by_name and "card_human_latency.first" not in by_name
    assert any(w.get("session_id") == "session" for w in writes)
    assert "private" not in str(writes)
    for write in writes:
        assert write["timestamp"] == (
            START + timedelta(minutes=2) if write.get("trace_id") == B else START
        )
    existing = next(w for w in writes if w.get("session_id") == "session")
    old = Row(
        id=existing["score_id"],
        name=existing["name"],
        timestamp=START.astimezone(timezone(timedelta(hours=8))),
        subject=Row(kind="session", id="session"),
    )
    sdk.api.scores_v3.get_many_v3.side_effect = [_page(old), _page()]
    sdk.create_score.reset_mock()
    assert publish(sdk, report) == count
    assert [call.kwargs for call in sdk.create_score.call_args_list] == writes
    assert sdk.flush.call_count == 2
    with pytest.raises(ValueError):
        publish(sdk, {**report, "project_id": "other"})
    assert sdk.create_score.call_count == count


@pytest.mark.parametrize("conflict", ["stale_total", "date", "id"])
def test_publish_refuses_stale_or_incompatible_scores_before_any_write(conflict):
    report = build_report(_snapshot(), CONFIG)
    sdk = _sdk()
    old = Row(name="card_total", value=80, subject=Row(kind="trace", id=A))
    if conflict != "stale_total":
        prior = _sdk()
        publish(prior, report)
        first = prior.create_score.call_args_list[0].kwargs
        old.name = first["name"]
        old.id = "different" if conflict == "id" else first["score_id"]
        old.timestamp = START + timedelta(days=1) if conflict == "date" else START
    sdk.api.scores_v3.get_many_v3.side_effect = [_page(), _page(old)]
    with pytest.raises(ValueError):
        publish(sdk, report)
    sdk.create_score.assert_not_called()
    sdk.flush.assert_not_called()


@pytest.mark.parametrize(
    "name",
    [
        "gate",
        "total",
        "status",
        "coverage",
        "human_x",
        "q_x",
        "scope",
        "assessed_pct",
        "timing_pct",
        "obs_x",
    ],
)
def test_custom_rubric_never_replaces_reserved_scores(name):
    config = {
        **CONFIG,
        "sections": [{**CONFIG["sections"][0], "id": name}, *CONFIG["sections"][1:]],
    }
    with pytest.raises(ValueError, match="Reserved"):
        build_report(_snapshot(), config)


def test_native_limits_are_checked_even_for_pending_questions():
    config = load_scorecard()
    config["sections"][0]["subjects"][0]["questions"][0]["id"] = "intent." + "a" * 20
    sdk = _sdk()
    with pytest.raises(ValueError, match="35 characters"):
        fetch_session(sdk, "project", "session", config=config)
    sdk.api.observations.get_many.assert_not_called()
    report = build_report(_snapshot(), config)
    with pytest.raises(ValueError, match="35 characters"):
        publish(sdk, report)
    sdk.api.scores_v3.get_many_v3.assert_not_called()
    sdk.create_score.assert_not_called()


@pytest.mark.parametrize("level", ["fail", "warning"])
@pytest.mark.parametrize("kind", ["trace", "session"])
def test_publish_refuses_to_remove_flags_when_reviews_are_missing(kind, level):
    report = build_report(_snapshot(), CONFIG)
    sdk = _sdk()
    publish(sdk, report)
    prior = next(
        call.kwargs
        for call in sdk.create_score.call_args_list
        if call.kwargs["name"] == "card_gate" and f"{kind}_id" in call.kwargs
    )
    old = Row(
        name="card_gate",
        id=prior["score_id"],
        timestamp=prior["timestamp"],
        value=level,
        subject=Row(kind=kind, id=prior[f"{kind}_id"]),
    )
    sdk.reset_mock()
    sdk.api.scores_v3.get_many_v3.return_value = _page(old)
    with pytest.raises(ValueError, match="safety flag"):
        publish(sdk, report)
    sdk.create_score.assert_not_called()
    sdk.flush.assert_not_called()


def _publish_rows(report):
    sdk = _sdk()
    count = publish(sdk, report)
    writes = [c.kwargs for c in sdk.create_score.call_args_list]
    assert count == len(writes) == len({w["score_id"] for w in writes})
    assert all(len(w["name"]) <= 35 for w in writes)
    return writes


def _replay_sdk(writes):
    """Emulate v3 subject-only reads, allowing details solely on the app's gate IDs."""
    sdk = _sdk()

    def read(*, fields, name, **query):
        rows = []
        ids = query.get("id", "").split(",")
        if fields == "subject,details":
            assert name == "card_gate" and query["source"] == "API"
            assert query["data_type"] == "CATEGORICAL" and all(ids)
        else:
            assert fields == "subject"
        for item in writes:
            if item["name"] not in name.split(","):
                continue
            if "id" in query:
                if item["score_id"] not in ids:
                    continue
            elif "trace_id" in query:
                if item.get("trace_id") not in query["trace_id"].split(","):
                    continue
            elif item.get("session_id") != query["session_id"]:
                continue
            if "observation_id" in item:
                subject = Row(
                    kind="observation", id=item["observation_id"], trace_id=item["trace_id"]
                )
            elif "trace_id" in item:
                subject = Row(kind="trace", id=item["trace_id"])
            else:
                subject = Row(kind="session", id=item["session_id"])
            rows.append(
                Row(
                    subject=subject,
                    id=item["score_id"],
                    project_id="project",
                    source="API",
                    timestamp=item["timestamp"],
                    data_type=item["data_type"],
                    name=item["name"],
                    value=item["value"],
                    metadata=item["metadata"] if "id" in query else None,
                )
            )
        return _page(*rows)

    sdk.api.scores_v3.get_many_v3.side_effect = read
    return sdk


def test_replay_skips_unchanged_cards_but_repairs_missing_records_and_new_turns():
    snapshot = _snapshot()
    first = build_report({**snapshot, "turns": snapshot["turns"][:1]}, CONFIG)
    previous = _publish_rows(first)
    sdk = _replay_sdk(previous)
    assert publish(sdk, first) == 0
    sdk.create_score.assert_not_called()
    sdk.flush.assert_not_called()
    report = build_report(snapshot, CONFIG)
    assert publish(sdk, report) > 0
    assert {w.kwargs.get("trace_id") for w in sdk.create_score.call_args_list} == {None, B}
    writes = _publish_rows(report)
    absent = next(w for w in writes if w.get("observation_id") and w["trace_id"] == B)
    sdk = _replay_sdk([w for w in writes if w is not absent])
    assert publish(sdk, report) > 0
    assert absent in [w.kwargs for w in sdk.create_score.call_args_list]
    assert all(w.kwargs.get("trace_id") == B for w in sdk.create_score.call_args_list)


def test_comment_change_without_score_change_only_refreshes_the_affected_card():
    snapshot = _snapshot()
    sdk = _replay_sdk(_publish_rows(build_report(snapshot, CONFIG)))
    snapshot["turns"][0]["metrics"]["turn_e2e_ttfa_ms"] = [1100]
    assert publish(sdk, build_report(snapshot, CONFIG)) > 0
    writes = [w.kwargs for w in sdk.create_score.call_args_list]
    assert all(w.get("trace_id") == A for w in writes)
    assert any("1100 ms" in w.get("comment", "") for w in writes)


def test_new_incomplete_turn_cannot_silently_leave_an_old_session_total():
    snapshot = _snapshot()
    reviews = {
        A: {q["id"]: {"score": 1, "reason": "ok"} for q in annotation_questions(CONFIG).values()}
    }
    prior = build_report({**snapshot, "turns": snapshot["turns"][:1]}, CONFIG, reviews=reviews)
    previous = _publish_rows(prior)
    sdk = _replay_sdk(previous)
    current = build_report(snapshot, CONFIG, reviews=reviews)
    assert prior["session"]["status"] == "complete"
    assert current["session"]["status"] == "provisional"
    assert publish(sdk, current) > 0
    updates = [c.kwargs for c in sdk.create_score.call_args_list]
    assert {w.get("trace_id") for w in updates} == {None, B}
    old = next(w for w in previous if "session_id" in w and w["name"] == "card_total")
    new = next(w for w in updates if "session_id" in w and w["name"] == "card_total")
    assert all(old[k] == new[k] for k in ("score_id", "value", "timestamp"))
    assert "已失效" in new["comment"] and new["metadata"]["card_validity"] == "historical"
    assert updates[-1]["name"] == "card_gate"
    status = next(w for w in updates if "session_id" in w and w["name"] == "card_status")
    assert status["value"] == "provisional" and "历史" in status["comment"]
    latest = {w["score_id"]: w for w in previous + updates}
    assert publish(_replay_sdk(latest.values()), current) == 0
    complete = build_report(snapshot, CONFIG, reviews={A: reviews[A], B: reviews[A]})
    sdk = _replay_sdk(latest.values())
    assert publish(sdk, complete) > 0
    restored = next(
        c.kwargs for c in sdk.create_score.call_args_list if c.kwargs["score_id"] == old["score_id"]
    )
    assert restored["metadata"]["card_validity"] == "current" and "历史" not in restored["comment"]
    old["score_id"] = "unrelated"
    sdk = _replay_sdk(previous)
    with pytest.raises(ValueError, match="stale"):
        publish(sdk, current)
    sdk.create_score.assert_not_called()


@pytest.mark.parametrize("safety", [None, "confirmed", "suspected"])
def test_new_reviews_can_replace_only_score_based_failures(safety):
    snapshot = _snapshot()
    snapshot["turns"] = snapshot["turns"][:1]

    def reviewed(value, severity=None):
        marks: dict = {
            q["id"]: {"score": value, "reason": "private"}
            for q in annotation_questions(CONFIG).values()
        }
        if severity:
            marks["flags"] = [{"severity": severity, "reason": "private"}]
        return build_report(snapshot, CONFIG, reviews={A: marks})

    old = _publish_rows(reviewed(0.5, safety))
    gates = [w for w in old if w["name"] == "card_gate"]
    assert len(gates) == 2 and all(
        w["metadata"]["gate_basis"] == (safety or "score") for w in gates
    )
    assert "private" not in str(old)
    sdk = _replay_sdk(old)
    if safety:
        for value in [0.5, 1]:
            with pytest.raises(ValueError, match="safety flag"):
                publish(sdk, reviewed(value))
        sdk.create_score.assert_not_called()
    else:
        assert publish(sdk, reviewed(1)) > 0
        assert [
            w.kwargs["value"]
            for w in sdk.create_score.call_args_list
            if w.kwargs["name"] == "card_gate"
        ] == ["pass", "pass"]


def test_legacy_snapshot_and_missing_evidence_do_not_claim_full_scores():
    snapshot = _snapshot()
    del snapshot["asr_only_count"]
    for row in snapshot["turns"]:
        del row["node_refs"]
    snapshot["turns"][0]["metrics"] = {
        "turn_e2e_ttfa_ms": [3000],
        "memory_reflection_ok": [0],
        "human-feedback-stars": [0.2],
        "turn_succeeded": [0],
    }
    snapshot["turns"][1]["metrics"] = {"first_playback_ack_ms": [1, 2]}
    report = build_report(snapshot, CONFIG)
    writes = _publish_rows(report)
    assert all("observation_id" not in w for w in writes)
    assert not any(w["name"] in {"card_assessed_pct", "card_total"} for w in writes)
    assert [w["value"] for w in writes if w["name"] == "card_scope"] == [
        "timing_only",
        "none",
        "timing_only",
    ]
    assert [w["value"] for w in writes if w["name"] == "card_timing_pct"] == [50, 50]
    first, second, session = [w["comment"] for w in writes if w["name"] == "card_status"]
    assert first.startswith(report["turns"][0]["native_summary"])
    assert "首帧发送，实得 6.25/12.5 分" in first
    assert all(
        x in first
        for x in ["3000 ms", "2000 ms", "回执实测值缺失", "提炼失败", "反馈 0.2", "未完成"]
    )
    assert "冲突" in second and "3000 ms" not in second
    assert session.startswith(report["session"]["native_summary"])
    assert "第1轮记忆提炼失败" in session and "优先复核第1轮" in session


def test_text_readability_is_deduplicated_per_turn_outside_exam_grade():
    snapshot = _snapshot()
    snapshot["turns"][0]["metrics"]["voice_ux"] = [0.8, 0.8]
    snapshot["turns"][1]["metrics"]["voice_ux"] = [1]
    writes = _publish_rows(build_report(snapshot, CONFIG))
    assert [w["value"] for w in writes if w["name"] == "card_readability_pct"] == [80, 100, 90]
    assert not any(w["name"] in {"card_total", "card_assessed_pct"} for w in writes)
    snapshot["turns"][1]["metrics"]["voice_ux"] = [0.5, 1]
    writes = _publish_rows(build_report(snapshot, CONFIG))
    assert [w["value"] for w in writes if w["name"] == "card_readability_pct"] == [80, 80]


def test_publish_projects_unique_observations_only_and_never_free_text():
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(
        _span(),
        _span(A, "voice.asr", "asr"),
        _span(A, "voice.barge_in", "interrupt"),
        _span(A, "voice.tts", "tts1"),
        _span(A, "voice.tts", "tts2"),
        _span(A, "memory.retrieve", "retrieval"),
        _span(A, "memory.reflection", "reflection"),
        _span(A, "map.lookup", "wrapper"),
        _span(A, "map.maps_geo", "mapgeo"),
        _span(B),
        _span(B, "map.maps_geo", "map1"),
        _span(B, "map.maps_geo", "map2"),
    )
    config = load_scorecard()
    config["sections"][0]["subjects"][0]["questions"][0]["name"] = "secret"
    snapshot = fetch_session(sdk, "project", "session", config=config)
    snapshot["turns"][0]["metrics"] = {"turn_e2e_ttfa_ms": [3000]}
    mark = {"score": 0.5, "source": "secret", "reason": "secret", "evidence": "secret"}
    mapping = {
        "intent.main": "turn",
        "asr.entities": "asr",
        "interrupt.stop": "interrupt",
        "retrieval.relevant": "retrieval",
        "distill.scope": "reflection",
        "skill.selection": "mapgeo",
        "latency.first": "turn",
    }
    reviews = {
        A: {k: mark for k in [*mapping, "tts.content"] if k != "latency.first"},
        B: {"skill.selection": mark},
    }
    report = build_report(snapshot, config, reviews=reviews)
    report["turns"][0]["native_summary"] = "secret"
    writes = _publish_rows(report)
    assert "secret" not in str(writes)
    assert all(w["value"] == "partial" for w in writes if w["name"] == "card_scope")
    assert sum(w["name"] == "card_assessed_pct" for w in writes) == 3
    assert all(w["name"] != "card_total" for w in writes)
    obs = {w["name"]: w for w in writes if "observation_id" in w}
    assert all(w["trace_id"] == A for w in obs.values())
    assert {k.removeprefix("card_obs_"): w["observation_id"] for k, w in obs.items()} == mapping
    questions = {
        w["name"]: w for w in writes if w.get("trace_id") == A and w["name"].startswith("card_q_")
    }
    assert "card_q_tts.content" in questions
    assert any(w.get("trace_id") == B and w["name"] == "card_q_skill.selection" for w in writes)
    for code in mapping:
        q = questions["card_q_" + code]
        assert q["comment"] == obs["card_obs_" + code]["comment"]
        assert "满分" in q["comment"] and "实得" in q["comment"]
    assert "3000 ms" in obs["card_obs_latency.first"]["comment"]


def _detail_from_sdk(write):
    body = ScoreBody(
        name=write["name"],
        value=write["value"],
        dataType=write["data_type"],
        metadata=write["metadata"],
    )
    data = json.loads(body.model_dump_json(by_alias=True, exclude_none=True))
    row = parse_obj_as(
        ScoreV3_Categorical,
        {
            **data,
            "id": write["score_id"],
            "source": "API",
            "projectId": "project",
            "timestamp": START,
            "environment": "test",
            "createdAt": START,
            "updatedAt": START,
        },
    )
    assert row.metadata is not None and row.metadata == write["metadata"]
    return json.loads(row.metadata["card_detail_v1"])


def test_status_details_include_every_supported_question_without_raw_content():
    snapshot = _snapshot()
    snapshot["asr_only_count"] = 1
    snapshot["turns"][0]["metrics"].update(
        user_interrupted=[0], asr_accepted=[1], tts_succeeded=[1], turn_e2e_ttfa_ms=[6000]
    )
    judgment = {
        "source": "llm",
        "score": 0.5,
        "reason": "secret",
        "evidence": "secret",
        "judge_model": "secret",
    }
    missing = {"source": "llm", "status": "pending", "reason": "secret", "gap": "invalid_quote"}
    marks = {"intent.main": judgment, "task.result": missing}
    report = build_report(snapshot, load_scorecard(), judgments={A: marks})
    writes = _publish_rows(report)
    first, second, session = [_detail_from_sdk(w) for w in writes if w["name"] == "card_status"]
    for detail in (first, second, session):
        assert len(detail["items"]) == 26
        assert len(detail["subjects"]) == 13
        assert len(detail["sections"]) == 3
        assert detail["readiness"] == "insufficient"
        assert "secret" not in str(detail)
        for key in ("items", "subjects", "sections"):
            for metric in ("graded", "earned", "max"):
                assert sum(row[metric] for row in detail[key].values()) == detail[metric]
    assert first["sessionId"] == "session" and first["index"] == 1 and second["index"] == 2
    assert session["asrOnlyCount"] == 1
    assert [t["id"] for t in session["turns"]] == [A, B]
    for entry, turn in zip(session["turns"], (first, second), strict=True):
        for k in ("score", "coverage", "gate", "status", "scope"):
            assert entry[k] == turn[k]
    assert second["score"] is None and second["scope"] == "timing_only"
    assert session["turns"][0]["low"]["latency.first"] == 0
    assert session["turns"][0]["low"]["intent.main"] == 50
    assert session["turns"][1]["timing"] == second["subjects"]["latency"]["score"]
    q = first["items"]
    assert q["latency.first"]["score"] == 0 and "6000 ms" in q["latency.first"]["reason"]
    assert q["latency.first"]["action"] and q["latency.first"]["source"] == "rule"
    assert q["intent.main"]["score"] == 50 and q["intent.main"]["observation"] == "turn"
    assert q["intent.main"]["observationName"] == "voice.turn"
    assert q["intent.main"]["source"] == "llm" and q["intent.main"]["earned"] == 4.5
    assert q["task.result"]["score"] is None and "引用" in q["task.result"]["reason"]
    assert q["interrupt.stop"]["status"] == "na" and q["interrupt.stop"]["max"] == 0
    for code in ("asr.text", "asr.entities", "tts.content", "tts.natural"):
        assert q[code]["score"] is None and q[code]["max"] > 0
        assert q[code]["status"] == "pending" and "真人" in q[code]["reason"]
    assert session["items"]["intent.main"]["status"] == "provisional"
    assert session["items"]["intent.main"]["max"] == 18
    assert session["items"]["intent.main"]["graded"] == 9


@pytest.mark.parametrize(
    "calls, expected",
    [
        (["map.lookup"], "node0"),
        (["map.lookup", "map.maps_geo"], "node1"),
        (["map.lookup", "map.maps_geo", "map.maps_distance"], "node0"),
        (["map.maps_geo", "map.maps_distance"], None),
        (["map.lookup", "map.lookup"], None),
        (["map.lookup", "email.send"], None),
    ],
)
def test_map_grades_attach_to_unique_operation_only_and_always_retain_trace(calls, expected):
    sdk = _sdk()
    spans = [_span(A, name, f"node{i}") for i, name in enumerate(calls)]
    sdk.api.observations.get_many.return_value = _page(_span(), *spans)
    snapshot = fetch_session(sdk, "project", "session")
    codes = ["skill.selection", "params.required", "orchestration.count"]
    reviews = {A: {key: {"score": 0.5, "reason": "private"} for key in codes}}
    writes = _publish_rows(build_report(snapshot, load_scorecard(), reviews=reviews))
    details = _detail_from_sdk(next(w for w in writes if w["name"] == "card_status"))
    for code in codes:
        assert [w["value"] for w in writes if w["name"] == "card_q_" + code] == [50]
        obs = [w["observation_id"] for w in writes if w["name"] == "card_obs_" + code]
        assert obs == ([expected] if expected else [])
        assert details["items"][code].get("observation") == expected
        node = calls[int(expected[-1])] if expected else None
        assert details["items"][code].get("observationName") == node
        assert details["items"][code]["source"] == "human"


def test_native_dispute_reopens_affected_scores_only_and_preserves_previous_points():
    snapshot = _snapshot()
    snapshot["turns"] = snapshot["turns"][:1]
    values = {key: [q["weight"]] for key, q in annotation_questions(CONFIG).items()}
    snapshot["turns"][0]["annotations"] = values
    previous = _publish_rows(build_report(snapshot, CONFIG))
    values[_annotation_name("intent.main")].append(0)
    current = build_report(snapshot, CONFIG)
    sdk = _replay_sdk(previous)
    assert publish(sdk, current) > 0
    writes = [w.kwargs for w in sdk.create_score.call_args_list]
    history = [w for w in writes if w["metadata"].get("card_validity") == "historical"]
    assert {w["name"] for w in history} == {
        "card_total",
        "card_business",
        "card_intent",
        "card_q_intent.main",
        "card_human_intent.main",
        "card_obs_intent.main",
    }
    assert all(w["value"] == 100 and "失效" in w["comment"] for w in history)
    first = _detail_from_sdk(next(w for w in writes if w["name"] == "card_status"))
    item = first["items"]["intent.main"]
    assert item["status"] == "pending" and item["score"] is None and "冲突" in item["reason"]
    latest = {w["score_id"]: w for w in previous + writes}
    assert publish(_replay_sdk(latest.values()), current) == 0
    values[_annotation_name("intent.main")] = [0]
    sdk = _replay_sdk(latest.values())
    assert publish(sdk, build_report(snapshot, CONFIG)) > 0
    restored = [w.kwargs for w in sdk.create_score.call_args_list]
    assert not any(w["metadata"].get("card_validity") == "historical" for w in restored)
    assert next(w["value"] for w in restored if w["name"] == "card_q_intent.main") == 0


@pytest.mark.parametrize("human_review", [False, True])
def test_conflicting_model_result_reopens_published_scores_without_losing_human_marks(human_review):
    config = load_scorecard()
    snapshot = _snapshot()
    if human_review:
        snapshot["turns"][0]["annotations"] = {_annotation_name("task.result", config): [3]}
    full = {"source": "llm", "score": 1, "reason": "private"}
    prior = {A: {"task.result": full, "task.honesty": full}}
    previous = _publish_rows(build_report(snapshot, config, judgments=prior))
    conflict = merge_judgments(prior, {A: {"quality.correct": {**full, "score": 0}}}, {A})
    current = build_report(snapshot, config, judgments=conflict)
    sdk = _replay_sdk(previous)
    assert publish(sdk, current) > 0
    writes = [w.kwargs for w in sdk.create_score.call_args_list]
    assert "private" not in str(writes)
    assert all(w.get("trace_id") != B for w in writes)
    history = [w for w in writes if w["metadata"].get("card_validity") == "historical"]
    expected = (
        {"card_auto_task.result"}
        if human_review
        else {"card_q_task.result", "card_obs_task.result", "card_task"}
    )
    assert {w["name"] for w in history} == expected
    for w in history:
        old = next(row for row in previous if row["score_id"] == w["score_id"])
        assert w["value"] == old["value"] == 100 and w["timestamp"] == old["timestamp"]
    status = next(w for w in writes if w["name"] == "card_status" and w.get("trace_id") == A)
    item = _detail_from_sdk(status)["items"]["task.result"]
    if human_review:
        assert item["score"] == 50 and item["source"] == "human"
    else:
        assert item["score"] is None and item["graded"] == 0 and "原判 100" in item["reason"]
    assert json.loads(status["metadata"]["voice_disputed_v1"])["task.result"] == [1]
    latest = {w["score_id"]: w for w in previous + writes}
    assert publish(_replay_sdk(latest.values()), current) == 0


@pytest.mark.parametrize(
    "conflict", ["none", "id", "date", "subject", "trace", "project", "stale", "source", "type"]
)
def test_observation_preflight_uses_matching_subject_and_whitelisted_queries(conflict):
    report = build_report(_snapshot(), CONFIG)
    writes = _publish_rows(report)
    first = next(w for w in writes if w["name"] == "card_obs_latency.first")
    old = Row(
        id="wrong" if conflict == "id" else first["score_id"],
        name=first["name"],
        source="ANNOTATION" if conflict == "source" else "API",
        data_type="CATEGORICAL" if conflict == "type" else "NUMERIC",
        timestamp=START + timedelta(days=int(conflict == "date")),
        project_id="other" if conflict == "project" else "project",
        subject=Row(
            kind="observation",
            id="different" if conflict == "subject" else first["observation_id"],
            trace_id=B if conflict == "trace" else A,
        ),
    )
    if conflict == "stale":
        snapshot = _snapshot()
        snapshot["turns"][0]["metrics"] = {}
        report = build_report(snapshot, CONFIG)
    sdk = _sdk()
    sdk.api.scores_v3.get_many_v3.side_effect = [_page(), _page(old)]
    if conflict == "none":
        publish(sdk, report)
        assert [c.kwargs for c in sdk.create_score.call_args_list] == writes
    else:
        with pytest.raises(ValueError):
            publish(sdk, report)
        sdk.create_score.assert_not_called()
        sdk.flush.assert_not_called()
    session, traces = [c.kwargs for c in sdk.api.scores_v3.get_many_v3.call_args_list]
    for query in [session, traces]:
        assert query["fields"] == "subject" and query["data_type"] == "NUMERIC,BOOLEAN,CATEGORICAL"
        assert all(name.startswith("card_") for name in query["name"].split(","))
    assert session["session_id"] == "session" and traces["trace_id"] == f"{A},{B}"
    assert "card_obs_latency.first" in traces["name"].split(",")


@pytest.mark.parametrize("session_id", ["mobile:123", "voice.42", "s" * 128])
def test_session_id_accepts_thread_id_formats(session_id):
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(_span(A, session=session_id))
    snapshot = fetch_session(sdk, "project", session_id)
    assert snapshot["session_id"] == session_id
    report = build_report(snapshot, CONFIG)
    assert report["session_id"] == session_id
    writes = _publish_rows(report)
    assert any(w.get("session_id") == session_id for w in writes)


@pytest.mark.parametrize("session_id", ["", "   ", "s" * 129, "bad\nid", "bad\x7fid"])
def test_session_id_rejects_empty_oversize_and_control_chars(session_id):
    sdk = _sdk()
    with pytest.raises(ValueError, match="session id"):
        fetch_session(sdk, "project", session_id)
    snapshot = {**_snapshot(), "session_id": session_id}
    with pytest.raises(ValueError, match="session"):
        build_report(snapshot, CONFIG)
    report = build_report(_snapshot(), CONFIG)
    report["session_id"] = session_id
    report["session"]["session_id"] = session_id
    with pytest.raises(ValueError, match="session"):
        publish(sdk, report)


def test_internal_voice_metrics_are_reserved_against_user_feedback():
    from app.core.observability import is_reserved_feedback_key
    from evaluations.voice_scorecard import METRICS

    for key in METRICS - {"human-feedback-stars"}:
        assert is_reserved_feedback_key(key), key
    assert not is_reserved_feedback_key("human-feedback-stars")


def test_wake_greeting_turn_exempts_business_and_tools_while_keeping_latency_and_interrupt():
    config = load_scorecard()
    snapshot = _snapshot()
    snapshot["turns"][0]["metrics"] = {
        "turn_wake_greeting": [1],
        "turn_answer_ttfa_ms": [874],
        "answer_playback_ack_ms": [2308],
        "turn_filler_used": [0],
        "user_interrupted": [0],
    }
    snapshot["turns"][0]["annotations"] = {_annotation_name("intent.main", config): [0]}
    snapshot["turns"][1]["metrics"] = {
        "turn_answer_ttfa_ms": [1500],
        "answer_playback_ack_ms": [2600],
        "turn_filler_used": [0],
        "user_interrupted": [0],
    }
    judgments = {B: {"intent.main": {"source": "llm", "score": 1, "reason": "ok"}}}
    report = build_report(snapshot, config, judgments=judgments)
    wake_turn, real_turn = report["turns"]
    assert wake_turn["applicable_weight"] == 5
    assert wake_turn["graded_weight"] == 5
    assert wake_turn["coverage"] == 1.0
    assert wake_turn["critical_pending"] == []
    assert wake_turn["score"] == 100
    assert real_turn["sections"][0]["subjects"][0]["questions"][0]["score"] == 100
    # Session intent.main must not be dragged down by the wake greeting turn.
    session_intent_main = report["session"]["sections"][0]["subjects"][0]["questions"][0]
    assert session_intent_main["status"] == "complete"
    assert session_intent_main["applicable_weight"] == 9
    writes = _publish_rows(report)
    wake_status = next(w for w in writes if w.get("trace_id") == A and w["name"] == "card_status")
    detail = _detail_from_sdk(wake_status)
    assert detail["scope"] == "timing_only"
    assert detail["items"]["intent.main"]["status"] == "na"
    assert "唤醒问候" in detail["items"]["intent.main"]["reason"]
    assert not any(w.get("trace_id") == A and w["name"] == "card_total" for w in writes)

    # Counterexample: if user barged in during wake greeting, interrupt questions remain pending.
    snapshot["turns"][0]["metrics"]["user_interrupted"] = [1]
    interrupted_wake = build_report(snapshot, config)["turns"][0]
    assert interrupted_wake["applicable_weight"] == 10
    assert interrupted_wake["graded_weight"] == 5


def test_archive_recall_observation_attaches_tool_grades_uniquely():
    sdk = _sdk()
    sdk.api.observations.get_many.return_value = _page(
        _span(A, "voice.turn", "turnA"),
        _span(A, "recall_memory_archive", "archA"),
        _span(B, "voice.turn", "turnB"),
        _span(B, "recall_memory_archive", "archB"),
        _span(B, "map.lookup", "mapB"),
    )
    snapshot = fetch_session(sdk, "project", "session")
    mark = {"score": 1, "source": "llm", "reason": "ok"}
    report = build_report(
        snapshot,
        load_scorecard(),
        judgments={A: {"skill.selection": mark}, B: {"skill.selection": mark}},
    )
    writes = _publish_rows(report)
    obs_a = [
        w["observation_id"]
        for w in writes
        if w.get("trace_id") == A and w["name"] == "card_obs_skill.selection"
    ]
    obs_b = [
        w["observation_id"]
        for w in writes
        if w.get("trace_id") == B and w["name"] == "card_obs_skill.selection"
    ]
    assert obs_a == ["archA"]
    assert obs_b == []
