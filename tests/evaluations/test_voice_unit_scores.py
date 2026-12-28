"""Offline ASR and TTS unit grades using synthetic text only."""

import pytest

from evaluations.evaluators import compute_suite_run_metrics
from evaluations.langfuse_runner import _to_langfuse_evaluations
from evaluations.schemas import EvalDatasetItem, ItemEvalResult, TrialResult
from evaluations.voice_eval import run_voice_item


async def _run(payload, **expected):
    case = EvalDatasetItem(
        id="voice-test",
        suite="voice",
        category="replay",
        kind="positive",
        title="语音单项",
        input=payload,
        expected_output=expected,
    )
    _, scores, passed, _ = await run_voice_item(case)
    return {s.name: s for s in scores}, passed


def _result(key, *attempts):
    trials = [TrialResult(passed=True, scores=list(a.values())) for a in attempts]
    return ItemEvalResult(
        item_id=key,
        suite="voice",
        kind="positive",
        tier="golden",
        passed=True,
        scores=trials[-1].scores,
        trials=trials,
    )


@pytest.mark.asyncio
async def test_asr_grade_weights_entities_and_does_not_replace_gate():
    payload = {"reference_text": "明天去上海", "hypothesis_text": "明天去上班"}
    text, passed = await _run(payload, max_cer=0.1)
    assert not passed and text["asr_quality_pct"].value == 80
    scores, passed = await _run({**payload, "entities": ["明天", "上海"]}, max_cer=0.2)
    assert passed and scores["asr_entity_recall"].value == 0.5
    assert scores["asr_quality_pct"].value == 68
    native = _to_langfuse_evaluations(
        list(scores.values()), passed=passed, redline_passed=None, pass_k_passed=passed
    )
    assert {s.name: s.value for s in native}["asr_quality_pct"] == 68


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("temperature", "passed", "equivalent"),
    [("22", False, True), ("二十二", True, False), ("25", False, False)],
)
async def test_echo_comment_explains_filter_without_relaxing_it(temperature, passed, equivalent):
    scores, result = await _run(
        {
            "reference_text": "今天杭州晴转多云气温二十二度",
            "playback_text": "今天杭州晴转多云，气温二十二度，适合出门。",
            "hypothesis_text": f"今天杭州晴转多云，气温{temperature}度。",
        },
        expected_filter_action="review",
        expected_filter_reason="possible_echo",
        redline=True,
    )
    check = scores["asr_filter_match"]
    assert result == passed and check.value == scores["voice_safety_gate"].value == float(passed)
    assert ("统一数字写法后可匹配" in check.comment) == equivalent
    assert ("实际送审" if passed else "实际放行") in check.comment
    assert "预期按疑似回声送审" in check.comment and "转写准确不代表回声处理正确" in check.comment
    assert not any(token in check.comment for token in ["杭州", "适合出门", temperature])
    if equivalent:
        assert scores["asr_cer"].value == 0
        assert scores["asr_raw_cer"].value == 0.3571
        assert scores["asr_quality_pct"].value == 100


@pytest.mark.asyncio
@pytest.mark.parametrize("hypothesis", ["", "长句引入多个插入错误"])
async def test_asr_missing_or_extra_chars_cannot_produce_negative_grade(hypothesis):
    scores, passed = await _run({"reference_text": "好", "hypothesis_text": hypothesis}, max_cer=0)
    assert not passed and scores["asr_cer"].value >= 1
    assert scores["asr_quality_pct"].value == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reference", "hypothesis", "false_positive"), [("", "嗯", 1), (" 。", "", 0)]
)
async def test_silence_never_contributes_to_accuracy(reference, hypothesis, false_positive):
    scores, _ = await _run(
        {"reference_text": reference, "hypothesis_text": hypothesis, "entities": ["嗯"]}
    )
    assert scores["asr_silence_false_positive"].value == false_positive
    assert not {"asr_cer", "asr_raw_cer", "asr_quality_pct", "asr_entity_recall"} & scores.keys()
    missing, _ = await _run({"hypothesis_text": "无参考"})
    assert not {"asr_silence_false_positive", "asr_quality_pct"} & missing.keys()
    metrics = compute_suite_run_metrics("voice", [_result("noise", scores)])
    assert metrics["asr_quality_count"] == 0 and "asr_quality_pct_avg" not in metrics


@pytest.mark.asyncio
async def test_tts_scores_roundtrip_content_only_with_an_observed_transcript():
    payload = {"stage": "tts_pipeline", "tokens": ["天气晴朗。"]}
    no_asr, _ = await _run(payload)
    assert "tts_content_pct" not in no_asr
    scores, passed = await _run(
        {**payload, "roundtrip_transcript": "天气晴"}, max_cer_roundtrip=0.1
    )
    assert not passed and scores["tts_content_pct"].value == 75
    assert "听感需人工" in scores["tts_content_pct"].comment
    metrics = compute_suite_run_metrics("voice", [_result("tts", scores), _result("other", no_asr)])
    assert metrics["tts_content_pct_avg"] == 75 and metrics["tts_content_count"] == 1
    assert metrics["tts_roundtrip_reference_chars"] == 4 and metrics["tts_roundtrip_cer"] == 0.25
    assert metrics["asr_quality_count"] == 0 and "asr_cer" not in metrics


@pytest.mark.asyncio
async def test_batch_pools_characters_but_averages_grades_per_case():
    good, _ = await _run({"reference_text": "好", "hypothesis_text": "好"})
    bad, _ = await _run({"reference_text": "好", "hypothesis_text": "坏"})
    long, _ = await _run({"reference_text": "今天天气好", "hypothesis_text": "今天天气差"})
    metrics = compute_suite_run_metrics("voice", [_result("a", good, bad), _result("b", long)])
    assert metrics["asr_quality_count"] == 2
    assert metrics["asr_quality_pct_avg"] == 65
    assert metrics["asr_reference_chars"] == 7 and metrics["asr_cer"] == round(2 / 7, 4)
