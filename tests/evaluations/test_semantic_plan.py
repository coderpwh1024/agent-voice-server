"""Semantic labels are independent of the production tool parser and provider."""

import json
from collections import Counter
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from evaluations.semantic_plan import Prediction, load_cases, predict, score
from scripts.evaluate_semantic_plan import main


def test_dataset_coverage():
    cases = load_cases()
    assert len(cases) == 300
    assert Counter(c.language for c in cases if c.group == "ja_ko_es") == {
        "ja": 20,
        "ko": 20,
        "es": 20,
    }
    assert {c.condition for c in cases} == {"always", "rain_expected", "dry_expected"}
    assert all(c.history for c in cases if c.pending)
    assert all(c.language == c.group for c in cases if c.group in {"zh", "en"})
    assert all(c.language == "mixed" for c in cases if c.group == "mixed")
    for lang in {c.language for c in cases}:
        examples = [c for c in cases if c.language == lang]
        assert any("weather" in c.depends_on and "email.send" in c.targets for c in examples)
        assert any(not c.targets for c in examples)


def test_missed_and_unrequested_operations_are_scored_independently():
    data = {c.id: c for c in load_cases()}
    cases = [data["zh-01"], data["zh-03"], data["en-44"], data["negation-04"]]
    results = [
        Prediction(id="en-44", targets=[]),
        Prediction(id="zh-01", targets=["weather"]),
        Prediction(id="zh-03", targets=["email.send", "weather"], depends_on=["weather"]),
        Prediction(id="negation-04", targets=["email.send"]),
    ]
    report = score(cases, results)
    assert report["overall"] == {
        "cases": 4,
        "exact": 1,
        "accuracy": 0.25,
        "expected": 5,
        "predicted": 4,
        "hits": 3,
        "precision": 3 / 4,
        "recall": 3 / 5,
        "missed": {"email.send": 1, "email.draft": 1},
        "unexpected": {"email.send": 1},
        "missed_cases": 2,
        "unexpected_cases": 1,
        "wrong_action_cases": 1,
        "unexpected_write_cases": 1,
        "dependency_mismatch_cases": 1,
        "condition_mismatch_cases": 1,
    }
    assert report["by_language"]["en"]["precision"] is None
    assert report["by_language"]["zh"]["recall"] == 3 / 5
    assert report["by_group"]["zh"]["precision"] == 1
    assert report["failed_ids"] == ["zh-01", "zh-03", "negation-04"]


def test_multiple_cities_and_unrelated_email_require_precise_dependencies():
    data = {c.id: c for c in load_cases()}
    results = [
        Prediction(id="zh-10", targets=["weather", "email.draft"], depends_on=["weather"]),
        Prediction(id="zh-13", targets=["weather", "email.draft"], depends_on=["weather"]),
    ]
    stats = score([data["zh-10"], data["zh-13"]], results)["overall"]
    assert stats["missed"] == {"weather": 1}
    assert stats["dependency_mismatch_cases"] == 2
    assert stats["exact"] == 0


def test_require_complete_unique_predictions():
    first = load_cases()[:1]
    row = Prediction(id="zh-01", targets=[])
    for predictions in ([], [row, row], [Prediction(id="en-01", targets=[])]):
        with pytest.raises(ValueError, match="exactly one"):
            score(first, predictions)
    with pytest.raises(ValueError, match="Dependency"):
        Prediction(id="zh-01", targets=["email.send"], depends_on=["weather"])


@pytest.mark.asyncio
async def test_model_only_passes_inputs_and_uses_real_plan_parser():
    data = {c.id: c for c in load_cases()}
    cases = [data[key] for key in ["zh-03", "zh-15", "multi_turn-01", "en-44"]]
    weather = {"city": "深圳", "day": "2026-12-29"}

    def response(*pairs):
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": str(i)} for i, (name, args) in enumerate(pairs)
            ],
        )

    invoke = AsyncMock(
        side_effect=[
            response(
                (
                    "load_email_skill",
                    {
                        "operation": "send",
                        "evidence": cases[0].text,
                        "weather": weather,
                        "condition": "rain_expected",
                    },
                )
            ),
            response(
                ("query_weather", {"city": "重庆", "day": "2026-12-29"}),
                ("list_my_active_tasks", {"kinds": ["image", "video"]}),
            ),
            response(("load_email_skill", {"operation": "confirm", "evidence": cases[2].text})),
            AIMessage(content="A probability of rain."),
        ]
    )
    model = Mock()
    model.bind_tools.return_value.ainvoke = invoke
    results = await predict(cases, model)
    assert score(cases, results)["failed_ids"] == []
    assert invoke.await_count == 4
    assert invoke.await_args_list[0].args[0][-1].content == cases[0].text
    assert cases[2].history
    assert [m.content for m in invoke.await_args_list[2].args[0][-3:]] == [
        *cases[2].history,
        cases[2].text,
    ]
    assert "email.send" not in str(invoke.await_args_list[0].args[0])


@pytest.mark.asyncio
async def test_invalid_calls_and_provider_errors_never_pass_as_noop():
    cases = [c for c in load_cases() if not c.targets][:3]
    model = Mock()
    model.bind_tools.return_value.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "load_email_skill",
                        "id": "c1",
                        "args": {"operation": "send", "evidence": "not in this request"},
                    }
                ],
            ),
            TimeoutError("do not include this message in results"),
            AIMessage(content=""),
        ]
    )
    results = await predict(cases, model)
    report = score(cases, results)
    assert report["overall"]["invalid_plan"] == 2
    assert report["overall"]["model_error"] == 1
    assert report["overall"]["exact"] == 0
    assert "do not include" not in str(results)


def test_default_cli_only_audits_and_can_replay_local_file(tmp_path, capsys):
    assert main([]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["mode"] == "dataset_check"
    assert audit["cases"] == 300
    assert "precision" not in str(audit)
    file = tmp_path / "plans.jsonl"
    file.write_text('{"id":"zh-01","targets":["weather"]}\n', encoding="utf-8")
    assert main(["--limit", "1", "--predictions", str(file)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["overall"]["missed"] == {"email.send": 1}


def test_opt_in_model_is_scoped_and_predictions_replay_without_provider(
    tmp_path, capsys, monkeypatch
):
    from app.core import llm

    model = Mock()
    model.bind_tools.return_value.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "load_email_skill",
                    "id": "c0",
                    "args": {
                        "operation": "send",
                        "evidence": load_cases()[0].text,
                        "weather": {"city": "上海", "day": "2026-12-29"},
                    },
                }
            ],
        )
    )
    get_model = Mock(return_value=model)
    monkeypatch.setattr(llm, "get_model", get_model)
    file = tmp_path / "plans.jsonl"
    flags = ["--limit", "1", "--live-model", "stub", "--save-predictions", str(file)]
    assert main(flags) == 0
    original = capsys.readouterr().out
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "id": "zh-01",
        "targets": ["weather", "email.send"],
        "depends_on": ["weather"],
    }
    assert main(["--limit", "1", "--predictions", str(file)]) == 0
    assert capsys.readouterr().out == original
    with pytest.raises(SystemExit):
        main(flags)
    get_model.assert_called_once_with("stub", enable_thinking=False, purpose="eval_target")
