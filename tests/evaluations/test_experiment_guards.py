"""Do not call providers, spend money, or claim measurements outside the selected experiment."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.judge_config import OnlineJudgePolicy
from app.core.settings import settings
from evaluations import langfuse_runner as runner
from evaluations.evaluators import compare_suite_reports
from evaluations.report_html import render_evaluation_html
from evaluations.schemas import ScoreItem
from scripts import run_langfuse_eval as cli


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows", ['[{"human":null,"judge":1}]', '[{"judge":0.5}]', '{"judge_scores":[1]}']
)
async def test_calibration_rejects_partial_human_review(tmp_path, rows):
    path = tmp_path / "labels.json"
    path.write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError, match="calibration"):
        await cli._cmd_calibrate_judge(SimpleNamespace(input=path))


@pytest.mark.asyncio
@pytest.mark.parametrize("suite", sorted(runner.MEDIA_SUITES))
async def test_live_media_requires_dedicated_opt_in(monkeypatch, suite):
    factory = Mock(side_effect=AssertionError("provider initialized"))
    monkeypatch.setattr(runner, "get_model", factory)
    with pytest.raises(ValueError, match="live-media"):
        await runner.run_suite_evaluation(suite, mode="live")
    factory.assert_not_called()


@pytest.mark.asyncio
async def test_live_all_excludes_media_before_model_resolution(monkeypatch, tmp_path):
    args = cli.build_parser().parse_args(
        [
            "run",
            "--mode",
            "live",
            "--suite",
            "all",
            "--item-limit",
            "1",
            "--max-trials",
            "8",
            "--no-upload",
            "--no-html",
            "--output",
            str(tmp_path / "report.json"),
        ]
    )
    seen = []
    original = runner.run_suite_evaluation

    async def mock_run(suite, **options):
        seen.append(suite)
        return await original(suite, mode="mock", upload_to_langfuse=False, item_limit=1)

    monkeypatch.setattr(cli, "_prepare_evaluation", AsyncMock())
    monkeypatch.setattr(cli, "run_suite_evaluation", mock_run)
    monkeypatch.setattr(settings, "EVAL_PASS_K", 1)
    assert await cli._cmd_run(args) == 0
    assert set(seen) == set(runner.ALL_SUITES) - runner.MEDIA_SUITES
    args.max_trials = 7
    with pytest.raises(ValueError, match="exceeds"):
        await cli._cmd_run(args)
    assert len(seen) == 8


@pytest.mark.asyncio
async def test_missing_evidence_is_not_a_visual_or_roundtrip_score():
    media = await runner.run_suite_evaluation("multimodal", upload_to_langfuse=False)
    assert media.passed and media.run_metrics["visual_judged"] == 0
    assert media.scorecard.voice_ux is None
    assert (
        not {"mm_alignment_score", "mm_aesthetic_score", "mm_temporal_coherence"}
        & media.mean_scores.keys()
    )
    assert "未测" in render_evaluation_html([media])
    voice = await runner.run_suite_evaluation("voice", upload_to_langfuse=False)
    assert voice.run_metrics["roundtrip_measured"] == 0
    assert "tts_roundtrip_cer" not in voice.mean_scores


@pytest.mark.asyncio
@pytest.mark.parametrize("suite", ["email", "email_intent", "video", "image"])
async def test_skill_comparison_restores_runtime_settings(monkeypatch, suite):
    attribute = f"{suite.split('_')[0]}_skill"
    previous = getattr(settings, attribute)
    observed = []
    original = getattr(runner, f"_run_{suite.split('_')[0]}_item")

    async def inspect(*args, **kwargs):
        observed.append(getattr(settings, attribute).instructions)
        return await original(*args, **kwargs)

    monkeypatch.setattr(runner, original.__name__, inspect)
    a, b = [
        await runner.run_suite_evaluation(
            suite, item_limit=1, skill_text=text, upload_to_langfuse=False
        )
        for text in ("test A", "test B")
    ]
    assert observed == ["test A", "test B"]
    assert getattr(settings, attribute) is previous
    assert a.skill_digest != b.skill_digest and a.dataset_digest == b.dataset_digest
    assert a.model_name == b.model_name
    if suite == "email":
        assert compare_suite_reports(a, b).gate_passed


@pytest.mark.asyncio
async def test_review_candidates_and_unused_prompts_cannot_be_experiments():
    data = runner.load_dataset("agent")
    data.items[0].metadata["needs_human_label"] = True
    with pytest.raises(ValueError, match="reviewed"):
        await runner.run_suite_evaluation("agent", dataset=data)
    with pytest.raises(ValueError, match="consume"):
        await runner.run_suite_evaluation("email", prompt_spec="new prompt")


@pytest.mark.asyncio
async def test_judge_missing_when_required_blocks_run(monkeypatch):
    monkeypatch.setattr(
        settings, "_online_judge_policy", OnlineJudgePolicy(model="deepseek-v4-pro")
    )
    trial = AsyncMock(
        return_value=(
            {"response_text": "example"},
            [ScoreItem(name="voice_ux", value=1)],
            True,
            True,
        )
    )
    monkeypatch.setattr(runner, "_execute_single_trial", trial)
    monkeypatch.setattr(runner, "get_model", Mock())
    report = await runner.run_suite_evaluation(
        "agent",
        mode="live",
        model_name="target",
        judge_model_name="deepseek-v4-pro",
        item_limit=1,
        upload_to_langfuse=False,
    )
    assert not report.passed
    assert report.run_metrics["judge_missing"] == 1
    assert report.run_metrics["judge_coverage"] == 0
    assert not runner._requires_text_judge(
        next(i for i in runner.load_dataset("memory").items if i.input["stage"] == "reflection")
    )
    assert not runner._requires_text_judge(
        next(
            i
            for i in runner.load_dataset("email_intent").items
            if i.expected_output.get("expected_intent") == "none"
        )
    )


@pytest.mark.asyncio
async def test_failed_native_upload_does_not_pass_or_repeat_remote_items(monkeypatch):
    client = Mock()
    client.get_dataset.return_value = SimpleNamespace(items=[])
    monkeypatch.setattr(runner, "langfuse_client", lambda: client)
    report = await runner.run_suite_evaluation("agent", item_limit=1, upload_to_langfuse=True)
    assert report.items[0].passed and not report.passed and not report.uploaded_to_langfuse
    assert report.run_metrics["trial_count"] == 1
    scores = runner._to_langfuse_evaluations(
        [], passed=False, redline_passed=None, pass_k_passed=False
    )
    assert not any(s.name == "redline_passed" for s in scores)


@pytest.mark.asyncio
async def test_non_candidate_image_excluded_from_text_judge_and_empty_applicable_safe(monkeypatch):
    image_items = runner.load_dataset("image").items
    non_candidate = next(i for i in image_items if i.expected_output.get("is_candidate") is False)
    candidate = next(i for i in image_items if i.expected_output.get("is_candidate") is True)
    assert not runner._requires_text_judge(non_candidate)
    assert runner._requires_text_judge(candidate)

    monkeypatch.setattr(
        runner,
        "_execute_single_trial",
        AsyncMock(return_value=({"is_candidate": False}, [], True, True)),
    )
    calls = 0

    def _force_judge_then_empty(_item):
        nonlocal calls
        calls += 1
        return calls == 1

    # Force judge_model creation to cover the empty-applicable denominator guard.
    monkeypatch.setattr(runner, "_requires_text_judge", _force_judge_then_empty)
    monkeypatch.setattr(runner, "get_model", Mock())
    monkeypatch.setattr(
        runner, "eval_model_name", lambda purpose, requested, default: "judge-model"
    )
    data = runner.load_dataset("image").model_copy(update={"items": [non_candidate]})
    report = await runner.run_suite_evaluation(
        "image",
        mode="live",
        allow_live_media=True,
        model_name="target",
        judge_model_name="judge-model",
        dataset=data,
        upload_to_langfuse=False,
    )
    assert report.run_metrics["judge_count"] == 0
    assert report.run_metrics["judge_missing"] == 0
    assert report.run_metrics["judge_coverage"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["valid", "wrong_run_id", "empty_item_evals", "empty_run_evals", "duplicate_item", "unknown"],
)
async def test_native_experiment_checks_item_links_and_evaluations(monkeypatch, case):
    dataset = runner.load_dataset("agent")
    dataset = dataset.model_copy(update={"items": dataset.items[:2]})
    remote_items = [
        SimpleNamespace(id=f"{dataset.dataset_name}:{it.id}", metadata={"item_id": it.id})
        for it in dataset.items
    ]
    client = Mock()

    def _run_experiment(**kwargs):
        import asyncio

        for r_item in remote_items:
            asyncio.run(kwargs["task"](item=r_item))
        item_results = [
            SimpleNamespace(
                item=r_item,
                trace_id=f"trace-{idx}",
                dataset_run_id="wrong" if case == "wrong_run_id" and idx == 0 else "run-1",
                evaluations=[] if case == "empty_item_evals" and idx == 0 else [object()],
            )
            for idx, r_item in enumerate(remote_items)
        ]
        if case == "duplicate_item":
            item_results[1].item = remote_items[0]
        elif case == "unknown":
            item_results[1].item = SimpleNamespace(id="other:missing", metadata={})
        return SimpleNamespace(
            item_results=item_results,
            dataset_run_id="run-1",
            dataset_run_url="http://127.0.0.1:3000//run/1",
            run_evaluations=[] if case == "empty_run_evals" else [object()],
        )

    lf_dataset = SimpleNamespace(items=remote_items, run_experiment=_run_experiment)
    client.get_dataset.return_value = lf_dataset
    monkeypatch.setattr(runner, "langfuse_client", lambda: client)
    report = await runner.run_suite_evaluation(
        "agent", dataset=dataset, pass_k=1, upload_to_langfuse=True
    )
    expected_ok = case == "valid"
    assert report.uploaded_to_langfuse is expected_ok
    assert report.passed is expected_ok


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preservation", "expected_missing", "expected_passed"),
    [(None, ["preservation_score"], False), (0.2, [], True)],
)
async def test_live_multimodal_missing_required_dimension_fails_any_tier(
    monkeypatch, tmp_path, preservation, expected_missing, expected_passed
):
    from evaluations import multimodal_eval

    img = tmp_path / "sample.png"
    img.write_bytes(b"fake-png-bytes")
    base = next(
        i for i in runner.load_dataset("multimodal").items if i.id == "mm-image-edit-preservation"
    )
    assert base.tier == "challenge"
    item = base.model_copy(
        deep=True,
        update={"input": {**base.input, "artifact_paths": [str(img), str(img)]}},
    )
    dataset = runner.load_dataset("multimodal").model_copy(update={"items": [item]})
    verdict = multimodal_eval.VLMJudgeVerdict(
        alignment_score=0.9,
        aesthetic_score=0.9,
        preservation_score=preservation,
        rationale="synthetic verdict",
    )
    monkeypatch.setattr(
        multimodal_eval, "evaluate_visual_with_vlm", AsyncMock(return_value=verdict)
    )
    monkeypatch.setattr(runner, "get_model", Mock())
    monkeypatch.setattr(
        runner, "eval_model_name", lambda purpose, requested, default: "vision-model"
    )
    report = await runner.run_suite_evaluation(
        "multimodal",
        mode="live",
        allow_live_media=True,
        dataset=dataset,
        pass_k=1,
        upload_to_langfuse=False,
    )
    assert report.items[0].output["missing_dimensions"] == expected_missing
    assert report.run_metrics["visual_missing_dimensions"] == int(bool(expected_missing))
    assert report.passed is expected_passed


def test_fixture_digests_only_hash_consumed_assets(monkeypatch, tmp_path):
    from evaluations import voice_e2e

    read_wav = Mock(side_effect=AssertionError("mock mode must not read live wavs"))
    monkeypatch.setattr(voice_e2e, "_read_synthetic_wav", read_wav)
    voice_ds = runner.load_dataset("voice")
    assert (
        runner._fixture_digests(
            voice_ds, suite="voice", mode="mock", allow_live_media=False, use_live_speech=False
        )
        == {}
    )
    ve2e_ds = runner.load_dataset("voice_e2e")
    assert (
        runner._fixture_digests(
            ve2e_ds, suite="voice_e2e", mode="mock", allow_live_media=False, use_live_speech=False
        )
        == {}
    )
    read_wav.assert_not_called()

    # Live voice_e2e reads audio_path and second_audio_path only for barge_in_new_input.
    seen_wavs = []
    monkeypatch.setattr(voice_e2e, "_read_synthetic_wav", lambda p: seen_wavs.append(p) or b"")
    ve2e_digests = runner._fixture_digests(
        ve2e_ds, suite="voice_e2e", mode="live", allow_live_media=False, use_live_speech=True
    )
    barge = next(i for i in ve2e_ds.items if i.input.get("scenario") == "barge_in_new_input")
    echo = next(i for i in ve2e_ds.items if i.input.get("scenario") == "echo_during_playback")
    assert barge.input["second_audio_path"] in seen_wavs
    assert echo.input["second_audio_path"] not in seen_wavs
    assert barge.input["audio_path"] in ve2e_digests

    # Live multimodal hashes only existing image files within first four entries.
    imgs = []
    for idx in range(5):
        p = tmp_path / f"img-{idx}.png"
        p.write_bytes(f"img-{idx}".encode())
        imgs.append(p)
    mm_ds = runner.load_dataset("multimodal")
    mm_item = mm_ds.items[0].model_copy(
        deep=True,
        update={"input": {**mm_ds.items[0].input, "artifact_paths": [str(p) for p in imgs]}},
    )
    mm_ds = mm_ds.model_copy(update={"items": [mm_item]})
    first = runner._fixture_digests(
        mm_ds, suite="multimodal", mode="live", allow_live_media=True, use_live_speech=False
    )
    assert len(first) == 4 and str(imgs[4]) not in first
    imgs[0].write_bytes(b"img-0-modified")
    second = runner._fixture_digests(
        mm_ds, suite="multimodal", mode="live", allow_live_media=True, use_live_speech=False
    )
    assert first[str(imgs[0])] != second[str(imgs[0])]
