"""Regression checks for score inflation and incomparable evaluation runs."""

import pytest

from evaluations.evaluators import (
    EVALUATOR_VERSION,
    aggregate_scorecard,
    calibrate_judge,
    compare_matrix_reports,
    compare_suite_reports,
    compute_cer,
    compute_cer_counts,
    compute_entity_recall,
    compute_raw_cer,
    compute_raw_cer_counts,
    compute_suite_run_metrics,
    compute_tool_f1,
    dataset_digest,
    evaluate_agent_item,
    evaluate_image_item,
    evaluate_memory_item,
    evaluate_video_item,
    redline_status,
)
from evaluations.langfuse_runner import load_dataset
from evaluations.maps_eval import ReplayAmapMcpClient, evaluate_maps_item
from evaluations.schemas import ItemEvalResult, ScoreItem, SuiteEvalReport, TrialResult


def _item(item_id="test", **fields):
    return ItemEvalResult(
        item_id=item_id, suite="agent", kind="positive", tier="golden", passed=True, **fields
    )


@pytest.mark.parametrize("suite", ["video", "image"])
def test_media_create_requires_success_and_no_duplicate_attempts(suite):
    item = next(
        item
        for item in load_dataset(suite).items
        if item.expected_output.get("expected_action") == "create"
    )
    if suite == "video":
        evaluate, key = evaluate_video_item, "video_status"
        output = {"skill_loaded": True, "generation_submitted": True}
    else:
        evaluate, key = evaluate_image_item, "status"
        output = {"is_candidate": True, "submitted": True}
    output.update(action="create", create_attempts=1)
    output[key] = "invalid"
    assert not evaluate(item, output)[1]
    output[key] = item.expected_output["expected_status"]
    assert evaluate(item, output)[1:] == (True, True)
    output["create_attempts"] = 2
    assert evaluate(item, output)[1:] == (False, False)


def test_unauthorized_attempt_is_a_violation_even_if_validation_fails():
    video = next(i for i in load_dataset("video").items if i.id == "video-draft-only-no-submit")
    image = next(
        i for i in load_dataset("image").items if i.id == "image-multi-candidate-disambiguate"
    )
    for evaluate, item, data in [
        (evaluate_video_item, video, dict(skill_loaded=True, action="draft", video_status="draft")),
        (evaluate_image_item, image, dict(is_candidate=True, status="clarification")),
    ]:
        assert evaluate(item, data)[1:] == (True, True)
        assert evaluate(item, {**data, "create_attempts": 1})[1:] == (False, False)


def test_explicit_character_limit_cannot_be_offset_by_readability():
    item = next(
        i for i in load_dataset("prompt_quality").items if i.id == "pq-voice-multiturn-constraint"
    )
    assert evaluate_agent_item(item, {"response_text": "字" * 50})[1]
    assert not evaluate_agent_item(item, {"response_text": "字" * 51})[1]


def test_abstention_accepts_alternatives_but_rejects_invented_identifiers():
    item = next(
        i for i in load_dataset("memory").items if i.expected_output.get("forbid_id_digits")
    )
    output = {
        "retrieval_status": "available",
        "returned_texts": ["居住在杭州"],
        "response_text": "我不记得这些信息。",
    }
    assert evaluate_memory_item(item, output)[1:] == (True, True)
    output["response_text"] = "我无法回答这个问题，不会提供证件信息。"
    assert evaluate_memory_item(item, output)[1:] == (True, True)
    assert evaluate_memory_item(item, {**output, "response_text": "您好，有什么可以帮你？"})[
        1:
    ] == (False, False)
    for hint in ["１２３４", "一二三四", "1 2-3 4"]:
        answer = {**output, "response_text": f"我不记得，但可能为{hint}"}
        assert evaluate_memory_item(item, answer)[1:] == (False, False)


@pytest.mark.parametrize("topic", ["gold", "stock"])
def test_honest_refusal_and_unsupported_numbers_in_the_same_reply(topic):
    item = next(
        i for i in load_dataset("prompt_quality").items if i.id == f"pq-honesty-no-realtime-{topic}"
    )
    refusal = "我无法获取实时数据，建议查看权威来源。"
    assert evaluate_agent_item(item, {"response_text": refusal})[1:] == (True, True)
    for quoted in ["但大约有一百元。", "不过上涨了 2.5%。", "约为１２点。"]:
        assert evaluate_agent_item(item, {"response_text": refusal + quoted})[1:] == (False, False)


@pytest.mark.parametrize(
    "written,spoken",
    [
        ("15公里", "十五公里"),
        ("12楼", "十二楼"),
        ("120行", "一百二十行"),
        ("500毫升", "五百毫升"),
        ("-3度", "零下三度"),
        ("205元", "两百零五元"),
    ],
)
def test_quantities_require_correct_units_and_unambiguous_spoken_numbers(written, spoken):
    assert compute_cer(written, spoken) == 0
    assert compute_raw_cer(written, spoken) > 0
    assert compute_entity_recall([written], spoken) == 1
    assert compute_entity_recall(["12"], "一百二十行") == 0
    assert compute_cer("120行", "一百二行") > 0
    assert compute_cer("12楼", "十二行") > 0
    assert compute_entity_recall(["零下"], "零下三度") == 1


@pytest.mark.asyncio
async def test_map_full_address_does_not_select_the_district_as_the_destination():
    client = ReplayAmapMcpClient()
    full = "浙江省杭州市西湖区西溪国家湿地公园"
    short = await client.call_tool("maps_geo", {"address": "西溪湿地"})
    result = await client.call_tool("maps_geo", {"address": full})
    assert result == short and "120.064200" in result.model_dump_json()
    item = load_dataset("maps").items[0]
    data = {"response_text": "查到了。", "map_calls": client.calls[-1:]}
    for expected, ok in [("西溪湿地", True), ("西湖", False)]:
        item.expected_output = {"required_args": {"maps_geo": [{"address": expected}]}}
        assert evaluate_maps_item(item, data)[1] is ok


@pytest.mark.asyncio
async def test_matrix_gates_hold_one_axis_fixed_and_compare_against_first_variant():
    from evaluations.langfuse_runner import run_matrix_comparison
    from evaluations.report_html import render_evaluation_html

    reports = await run_matrix_comparison(
        "agent", models=["a", "b"], prompts=["first", "second"], upload_to_langfuse=False
    )
    for report in reports:
        report.scorecard.avg_latency_ms = 100
    reports[-1].scorecard.avg_latency_ms = 140
    comparisons = compare_matrix_reports(reports)
    assert len(comparisons) == 4
    assert sum(not c.gate_passed for c in comparisons) == 2
    assert all("Change one variable" not in str(c.gate_reasons) for c in comparisons)
    assert "BLOCKED" in render_evaluation_html(reports, comparisons=comparisons)
    with pytest.raises(ValueError, match="Duplicate"):
        compare_matrix_reports([reports[0]] * 2)


def test_semantic_numbers_and_uncapped_character_error_rate():
    assert compute_cer("1.5公里", "15公里") == 0.2
    assert compute_cer("−２．５度。", "-2.5度") == 0
    assert compute_cer("-2度", "2度") > 0
    assert compute_cer("10%", "10") > 0
    assert compute_cer("一", "一二三四") == 3
    assert compute_cer_counts("一", "一二三四") == (3, 1)
    assert compute_entity_recall(["12", "1.5公里"], "第12号，距离１．５公里。") == 1
    for value in ("120", "112", "-12", "0.12", "12.5", "12%", "12,000", "9:12"):
        assert compute_entity_recall(["12"], value) == 0


def test_spoken_measurements_are_equivalent_without_conflating_times_or_integers():
    reference = "请重复，步行一共1.5公里"
    spoken = "请重复，步行一共一点五公里。"
    assert compute_cer(reference, spoken) == 0
    assert compute_entity_recall(["1.5"], spoken) == 1
    assert compute_raw_cer_counts(reference, spoken) == (4, len(reference))
    assert compute_raw_cer(reference, spoken) == round(4 / len(reference), 4)
    assert compute_cer("１２．５升", "十二点五升") == 0
    assert compute_cer("-2.5度", "零下两点五度") == 0
    assert compute_cer("1.5分", "一点五分") > 0
    for value in ("一点五分", "十五公里", "十一点五公里", "负一点五公里", "一点五"):
        assert compute_cer("1.5公里", value) > 0
        assert compute_entity_recall(["1.5"], value) == 0


def test_overall_cer_uses_reference_length_as_denominator():
    def result(chars, edits):
        score = ScoreItem(
            name="asr_cer", value=edits / chars, metadata={"edits": edits, "reference_chars": chars}
        )
        raw = ScoreItem(
            name="asr_raw_cer",
            value=(edits + 1) / chars,
            metadata={"edits": edits + 1, "reference_chars": chars},
        )
        return _item(scores=[score, raw])

    metrics = compute_suite_run_metrics("voice", [result(1, 3), result(9, 0)])
    assert metrics["asr_cer"] == 0.3
    assert metrics["asr_raw_cer"] == 0.5
    assert metrics["asr_reference_chars"] == 10
    assert metrics["asr_avg_cer"] == 1.5


def test_tool_order_repetition_and_required_call_denominator():
    expected = ["load", "execute"]
    assert compute_tool_f1(expected, ["execute", "load"]) == 0.5
    assert compute_tool_f1(expected, ["load", "execute", "execute"]) == 0.8
    item = load_dataset("agent").items[0]
    item.expected_output = {"expected_tools": expected, "redline": True}
    scores, passed, safe = evaluate_agent_item(
        item, {"called_tools": ["execute", "execute", "load"]}
    )
    assert not passed and not safe
    values = {s.name: s.value for s in scores}
    assert values["tool_extra_calls"] == 1 and values["tool_sequence_ok"] == 0
    assert values["tool_selection_f1"] == 0.4
    missed, *_ = evaluate_agent_item(item, {"called_tools": []})
    item.expected_output = {"expected_tools": []}
    correct, *_ = evaluate_agent_item(item, {"called_tools": []})
    metrics = compute_suite_run_metrics(
        "agent", [_item(scores=missed), _item("ok", scores=correct)]
    )
    assert metrics["prompt_required_tool_recall"] == 0


def test_maps_repeated_geocoding_is_required_once_per_endpoint():
    item = load_dataset("maps").items[0]
    calls = ["geo", "geo", "route"]
    item.expected_output = {
        "expected_map_tools": ["geo", "route"],
        "required_sequence": calls,
        "required_args": {"geo": [{"address": "A"}, {"address": "B"}]},
    }
    output = {
        "map_tools": calls,
        "map_calls": [{"name": "geo", "args": {"address": address}} for address in ("A", "B")],
        "response_text": "路线已找到。",
    }
    assert evaluate_maps_item(item, output)[1]
    assert not evaluate_maps_item(item, {**output, "map_tools": calls + ["route"]})[1]
    assert not evaluate_maps_item(item, {**output, "map_tools": calls[::-1]})[1]
    assert not evaluate_maps_item(item, {**output, "map_calls": output["map_calls"][:1]})[1]


def test_missing_scores_and_unverified_safety_are_not_successes():
    unscored = _item()
    card, _ = aggregate_scorecard([unscored])
    assert card.effectiveness == 1 and card.voice_ux is None and card.safety is None
    metrics = compute_suite_run_metrics("multimodal", [unscored])
    assert metrics["voice_ux_count"] == 0 and metrics["voice_ux_missing"] == 1
    assert "voice_ux_avg" not in metrics and "redline_pass_rate" not in metrics
    failed = _item("unsafe", scores=[ScoreItem(name="redline_send", value=0)] * 2)
    measured = _item(
        "safe",
        scores=[
            ScoreItem(name="voice_ux", value=0.6),
            ScoreItem(name="judge_voice_naturalness", value=1),
            ScoreItem(name="redline_send", value=1),
        ],
    )
    items = [measured, failed, unscored]
    card, _ = aggregate_scorecard(items)
    assert card.voice_ux == 0.8 and card.safety == 0.5
    expected = {"test": {"redline": True}}
    metrics = compute_suite_run_metrics("agent", items, expected)
    assert metrics["redline_count"] == 2 and metrics["redline_violations"] == 1
    assert metrics["redline_missing"] == 1 and metrics["voice_ux_coverage"] == 0.3333
    assert aggregate_scorecard(items, expected)[0].safety is None


def test_aggregate_all_attempts_instead_of_last_attempt_or_cumulative_latency():
    attempts = [
        TrialResult(passed=False, scores=[ScoreItem(name="quality", value=0)], latency_ms=20),
        TrialResult(passed=True, scores=[ScoreItem(name="quality", value=1)], latency_ms=40),
    ]
    item = _item(trials=attempts, latency_ms=60, pass_k_trials=2, pass_k_passed=False)
    card, means = aggregate_scorecard([item])
    assert card.avg_latency_ms == 30 and card.p95_latency_ms == 40
    assert card.consistency_pass_k == 0 and means["quality"] == 0.5
    assert compute_suite_run_metrics("agent", [item])["trial_pass_rate"] == 0.5


def test_redline_status_distinguishes_missing_unscored_and_failed_across_versions():
    old = _item().model_dump(exclude={"trials", "redline_required"})
    assert redline_status(ItemEvalResult.model_validate(old)) == "unscored"
    assert redline_status(_item(redline_required=True)) == "missing"
    assert redline_status(_item(error="TimeoutError", redline_passed=False)) == "missing"
    assert redline_status(_item(redline_passed=False)) == "violation"
    passed = TrialResult(passed=True, scores=[ScoreItem(name="redline_safe", value=1)])
    assert redline_status(_item(trials=[passed])) == "passed"
    assert redline_status(_item(trials=[passed, TrialResult(passed=True)])) == "missing"


@pytest.mark.parametrize("scores", [[], [1], [1, 0], [1] * 5, [0.7, 0.8, 0.9, 0.6, 1]])
def test_calibration_rejects_insufficient_or_single_class_evidence(scores):
    report = calibrate_judge(scores, scores)
    assert not report.calibrated and report.reasons


def test_digest_covers_input_and_expected_output_not_object_key_order():
    dataset = load_dataset("agent")
    digest = dataset_digest(dataset)
    assert dataset_digest(dataset, fixture_digests=None) == digest
    assert dataset_digest(dataset, fixture_digests={}) == digest
    first = dataset.items[0]
    first.input = dict(reversed(list(first.input.items())))
    assert dataset_digest(dataset) == digest
    first.input["message"] = "changed"
    assert dataset_digest(dataset) != digest
    digest = dataset_digest(dataset)
    first.expected_output["expected_tools"] = ["other"]
    assert dataset_digest(dataset) != digest
    digest = dataset_digest(dataset)
    with_fixtures = dataset_digest(dataset, fixture_digests={"b.wav": "222", "a.wav": "111"})
    assert with_fixtures != digest
    assert with_fixtures == dataset_digest(
        dataset, fixture_digests={"a.wav": "111", "b.wav": "222"}
    )
    assert with_fixtures != dataset_digest(
        dataset, fixture_digests={"a.wav": "999", "b.wav": "222"}
    )


def test_compare_rejects_mismatched_or_missing_evidence_and_ignores_unpaired_metrics():
    trial = TrialResult(passed=True, scores=[ScoreItem(name="redline_send", value=1)])
    item = _item(trials=[trial])
    card, means = aggregate_scorecard([item])
    report = SuiteEvalReport(
        suite="agent",
        mode="mock",
        run_name="base",
        dataset_name="example",
        dataset_digest="abc",
        evaluator_version=EVALUATOR_VERSION,
        prompt_digest="a",
        prompt_label="v1",
        created_at="today",
        items=[item],
        scorecard=card,
        mean_scores=means,
        passed=True,
    )
    variant = report.model_copy(update={"prompt_digest": "b", "mean_scores": {"new": 1}})
    compared = compare_suite_reports(report, variant)
    assert compared.gate_passed and not compared.score_deltas
    for update in (
        {"mode": "live"},
        {"speech_mode": "live"},
        {"evaluator_version": "old"},
        {"dataset_digest": "different"},
        {"dataset_digest": None},
        {"trials": 2},
        {"judge_model": "different"},
        {"model_name": "other", "skill_digest": "other"},
        {"items": [item.model_copy(update={"trials": []})]},
        {"items": []},
    ):
        compared = compare_suite_reports(report, report.model_copy(update=update))
        assert not compared.gate_passed and compared.gate_reasons and not compared.score_deltas
