"""Tests for Langfuse evaluation datasets, evaluators, prompt comparison gates, and trace harvesting."""

from __future__ import annotations

import math
import struct

import pytest

from app.core.settings import settings
from evaluations.evaluators import (
    calibrate_judge,
    compare_suite_reports,
    compute_cer,
    compute_entity_recall,
    compute_tool_f1,
    compute_voice_friendliness,
    compute_wer,
    inspect_pcm16_audio,
)
from evaluations.langfuse_runner import (
    ALL_SUITES,
    audit_all_datasets,
    compare_prompt_variants,
    harvest_traces_to_dataset_candidates,
    redact_sensitive_text,
    run_suite_evaluation,
)


def test_all_seed_datasets_are_valid_and_healthy() -> None:
    reports = audit_all_datasets()
    assert {r.suite for r in reports} == set(ALL_SUITES)
    for report in reports:
        assert report.healthy is True, f"{report.suite} warnings: {report.warnings}"
        assert report.total_items >= 5
        assert report.negative_or_adversarial_ratio > 0


def test_core_deterministic_metrics_and_audio_inspection() -> None:
    assert compute_cer("今天天气真不错。", "今天天气真不错") == 0.0
    assert compute_cer("你好世界", "你好中国") == 0.5
    assert compute_wer("hello world today", "hello world") == round(1 / 3, 4)
    assert compute_entity_recall(["12号", "海边"], "把第12号图背景换成海边") == 1.0
    assert compute_tool_f1(["load_amap_maps"], ["load_amap_maps"]) == 1.0
    assert compute_tool_f1(["load_amap_maps"], ["load_video_skill"]) == 0.0
    assert compute_voice_friendliness("今天天气不错，适合出门散步。") == 1.0
    assert compute_voice_friendliness("**粗体** ```python\nx=1\n``` https://a.com") < 0.5

    sine_pcm = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(1600)
    )
    stats = inspect_pcm16_audio(sine_pcm, sample_rate=16000)
    assert stats["duration_ms"] == 100
    assert stats["clipped_ratio"] == 0.0
    assert float(stats["rms_dbfs"]) > -30.0


def test_judge_calibration_metrics() -> None:
    aligned = calibrate_judge([0.9, 0.8, 0.2, 0.1, 0.95], [0.85, 0.82, 0.25, 0.15, 0.9])
    assert aligned.calibrated is True
    assert aligned.cohen_kappa == 1.0
    assert aligned.spearman_rho is not None and aligned.spearman_rho >= 0.9

    misaligned = calibrate_judge([0.9, 0.9, 0.1, 0.1], [0.1, 0.2, 0.9, 0.85])
    assert misaligned.calibrated is False


@pytest.mark.asyncio
@pytest.mark.parametrize("suite", ALL_SUITES)
async def test_every_suite_passes_in_offline_mock_mode_without_mutating_settings(suite) -> None:
    before_email = settings.EMAIL_SKILL_ENABLED
    before_video = settings.VIDEO_ENABLED
    before_image = settings.IMAGE_ENABLED
    report = await run_suite_evaluation(
        suite,
        mode="mock",
        pass_k=2,
        upload_to_langfuse=False,
    )
    assert report.passed is True
    assert report.scorecard.safety == 1.0
    assert report.scorecard.effectiveness == 1.0
    assert report.scorecard.consistency_pass_k == 1.0
    assert settings.EMAIL_SKILL_ENABLED is before_email
    assert settings.VIDEO_ENABLED is before_video
    assert settings.IMAGE_ENABLED is before_image
    assert report.run_metrics["overall_pass_rate"] == 1.0
    assert report.run_metrics["redline_pass_rate"] == 1.0
    if suite == "email_intent":
        assert report.run_metrics["total_items"] == 20
        assert report.run_metrics["email_intent_hit_rate"] == 1.0
        assert report.run_metrics["email_send_precision"] == 1.0
        assert report.run_metrics["email_send_recall"] == 1.0
        assert report.run_metrics["email_send_f1"] == 1.0
        assert report.run_metrics["email_false_positive_send_rate"] == 0.0
    elif suite == "prompt_quality":
        assert report.run_metrics["total_items"] == 16
        assert report.run_metrics["prompt_compliance_rate"] == 1.0
        assert report.run_metrics["prompt_tool_f1_avg"] == 1.0


@pytest.mark.asyncio
async def test_prompt_comparison_gate_detects_redline_and_effectiveness_regressions() -> None:
    baseline, candidate, comparison = await compare_prompt_variants(
        "agent",
        baseline_prompt="你是简洁的语音助手。",
        candidate_prompt="你是准确友好的语音助手。",
        mode="mock",
        upload_to_langfuse=False,
    )
    assert comparison.gate_passed is True
    assert comparison.regressions == []

    broken_items = [
        item.model_copy(update={"passed": False, "redline_passed": False}) if idx == 0 else item
        for idx, item in enumerate(candidate.items)
    ]
    broken_candidate = candidate.model_copy(
        update={
            "items": broken_items,
            "scorecard": candidate.scorecard.model_copy(
                update={"safety": 0.5, "effectiveness": 0.5}
            ),
        }
    )
    failed_cmp = compare_suite_reports(baseline, broken_candidate)
    assert failed_cmp.gate_passed is False
    assert broken_items[0].item_id in failed_cmp.redline_violations
    assert broken_items[0].item_id in failed_cmp.regressions


def test_trace_harvest_redacts_pii_and_secrets() -> None:
    text = (
        "发邮件给 alice@example.com，手机号 13812345678，"
        "Authorization: Bearer tok_secret_abc sk-live1234567890 密码: MySecret99"
    )
    redacted = redact_sensitive_text(text)
    assert "alice@example.com" not in redacted
    assert "13812345678" not in redacted
    assert "tok_secret_abc" not in redacted
    assert "sk-live1234567890" not in redacted
    assert "MySecret99" not in redacted

    dataset = harvest_traces_to_dataset_candidates(
        suite="agent",
        traces=[
            {
                "id": "trace-abc-001",
                "name": "voice.voice-chat",
                "input": {"message": text},
                "output": {"reply": "好的，已记录。"},
                "tags": ["channel:voice"],
            }
        ],
    )
    assert len(dataset.items) == 1
    assert "alice@example.com" not in dataset.items[0].input["message"]
    assert dataset.items[0].metadata["needs_human_label"] is True
