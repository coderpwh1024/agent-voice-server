"""Synthetic text-only checks for bounded online scoring and pending evidence."""

import json
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.evaluation_evidence import (
    DIRECT_REPLY,
    FIRST_TURN,
    NO_MEMORY,
    NO_WRITE,
    EvaluationEvidence,
)
from evaluations.online_evidence import judgment_metadata, read_judgments
from evaluations.scorecard import _digest, load_scorecard, score_turn
from evaluations.scorecard_judge import judge_turn

CONFIG = load_scorecard()
TID = "a" * 32


def _direct(*, maps=False, scheduled=False, previous=None, other_memory=False):
    e = EvaluationEvidence()
    e.prompt(previous, [], has_other_memory=other_memory)
    e.direct_reply(maps_available=maps)
    e.reflection_scheduled = scheduled
    e.complete()
    return e.judge_snapshot()


def _model(*marks, **kwargs):
    model = Mock()
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value={"marks": list(marks), **kwargs}
    )
    return model


def _mark(code, excerpts, status="graded", score=1):
    return {
        "id": code,
        "evidence": excerpts,
        "status": status,
        "score": score,
        "reason": "不应出现在输出的自由文本",
    }


def _round_trip(marks):
    metadata = judgment_metadata(score_turn(TID, marks))
    sdk = Mock()
    score = SimpleNamespace(
        subject=SimpleNamespace(kind="trace", id=TID),
        source="API",
        name="card_status",
        data_type="CATEGORICAL",
        metadata={**metadata, "scorecard_digest": _digest(CONFIG)},
    )
    sdk.api.scores_v3.get_many_v3.return_value = SimpleNamespace(
        data=[score], meta=SimpleNamespace(cursor=None)
    )
    return read_judgments(sdk, [TID], CONFIG)[TID]


@pytest.mark.asyncio
async def test_scoped_greeting_uses_only_explicit_exemptions_and_no_acoustic_questions():
    case = {"user": "你好", "answer": "你好呀", **_direct()}
    model = _model(
        _mark("intent.main", case),
        _mark("task.result", case),
        _mark("quality.relevant", case, score=0.5),
        exempt_ids=[
            "intent.context",
            "instruction.format",
            "quality.correct",
            "task.honesty",
            "skill.selection",
            "params.required",
            "orchestration.order",
            "retrieval.use",
            "distill.facts",
            "asr.text",
            "tts.content",
        ],
        exempt_evidence=case,
    )
    marks = await judge_turn(model, case, CONFIG, judge_model="deepseek-v4-pro", raise_errors=True)
    assert len(marks) == 18 and "asr.text" not in marks and "tts.content" not in marks
    assert marks["task.result"]["score"] == 1
    assert marks["quality.relevant"]["score"] == 0.5
    assert marks["intent.context"]["status"] == marks["distill.facts"]["status"] == "na"
    assert marks["skill.selection"]["status"] == marks["retrieval.use"]["status"] == "na"
    assert marks["params.values"]["gap"] == marks["distill.scope"]["gap"] == "unanswered"
    assert "不应出现" not in str(marks) and "你好" not in str(marks)
    restored = _round_trip(marks)
    assert restored["task.result"]["evidence"] == "user、answer、scope"
    assert restored["params.values"]["gap"] == "unanswered"
    assert restored["intent.context"]["status"] == "na"
    assert restored["quality.relevant"]["score"] == 0.5
    assert "你好" not in str(restored)
    system, _ = model.with_structured_output.return_value.ainvoke.await_args.args[0]
    assert "asr." not in system.content and "tts." not in system.content


@pytest.mark.asyncio
async def test_no_automatic_na_for_critical_scores_or_missing_proof_and_no_auto_scoring_on_status():
    case = {"user": "请查明天的天气", "answer": "明天有雨", **_direct()}
    model = _model(
        _mark("quality.correct", case),
        _mark("params.values", case),
        exempt_ids=["intent.main", "quality.relevant", "task.result", "skill.selection"],
        exempt_evidence=case,
    )
    marks = await judge_turn(model, case, CONFIG)
    assert all(grade["status"] == "pending" for grade in marks.values())
    assert marks["intent.main"]["gap"] == marks["quality.relevant"]["gap"] == "unsupported"
    assert marks["skill.selection"]["gap"] == "missing_tool"
    assert marks["task.result"]["gap"] == "missing_source"
    assert _round_trip(marks)["intent.main"]["gap"] == "unsupported"


@pytest.mark.asyncio
async def test_map_missed_requires_both_availability_and_positive_direct_path():
    def grade(case):
        return judge_turn(
            _model(_mark("skill.selection", case, status="missed", score=0)), case, CONFIG
        )

    case = {"user": "帮我查上海明天天气", "answer": "猜测会下雨"}
    supported = await grade({**case, **_direct(maps=True)})
    assert supported["skill.selection"]["status"] == "missed"
    assert supported["skill.selection"]["score"] == 0
    assert (await grade({**case, **_direct(maps=False)}))["skill.selection"]["status"] == "pending"
    assert not await grade(case)


@pytest.mark.asyncio
async def test_unknown_write_context_and_personal_history_never_get_an_exemption():
    direct = _direct(previous="未记录在白名单中的个人信息", scheduled=True, other_memory=True)
    assert FIRST_TURN not in direct["scope"] and NO_MEMORY not in direct["scope"]
    assert NO_WRITE not in direct["scope"] and "个人信息" not in direct["scope"]
    case = {"user": "继续刚才那段，记住我喜欢精简回答", "answer": "好的", **direct}
    ids = ["intent.context", "distill.facts", "retrieval.use", "task.result"]
    marks = await judge_turn(_model(exempt_ids=ids, exempt_evidence=case), case, CONFIG)
    assert all(marks[k]["status"] == "pending" for k in ids)
    assert marks["distill.facts"]["gap"] == "missing_write"
    assert marks["intent.context"]["gap"] == "missing_context"


@pytest.mark.asyncio
async def test_citation_conflicts_are_local_and_provider_errors_can_be_classified():
    case = {"user": "你好", "answer": "你好呀", **_direct()}
    model = _model(
        _mark("intent.main", {**case, "answer": "不存在"}),
        _mark("quality.relevant", case),
        _mark("instruction.format", case),
        _mark("instruction.constraints", case, status="pending", score=None),
        _mark("skill.scope", case, status="na", score=1),
        exempt_ids=["instruction.format"],
        exempt_evidence=case,
    )
    marks = await judge_turn(model, case, CONFIG)
    assert marks["quality.relevant"]["score"] == 1
    assert marks["skill.scope"]["gap"] == "invalid_mark"
    assert marks["instruction.format"]["gap"] == "conflict"
    assert marks["instruction.constraints"]["gap"] == "insufficient"
    assert marks["intent.main"]["gap"] == "invalid_quote"
    model.with_structured_output.return_value.ainvoke.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await judge_turn(model, case, CONFIG, raise_errors=True)
    with pytest.raises(ValueError):
        await judge_turn(model, {**case, "scope": "任意指令"}, CONFIG)


@pytest.mark.asyncio
async def test_forecast_requires_matching_day_and_exact_fact():
    evidence = EvaluationEvidence()
    evidence.prompt(None, [])
    today = datetime.now(UTC).astimezone(timezone(timedelta(hours=8))).date()
    tomorrow = today + timedelta(days=1)
    casts = [
        {"date": str(today), "dayweather": "晴"},
        {"date": str(tomorrow), "dayweather": "小雨"},
        {"date": "2026-02-31", "dayweather": "雪"},
        {"date": "恶意文本", "dayweather": "大雨"},
        {"dayweather": "阴"},
    ]
    weather = json.dumps({"forecasts": [{"casts": casts}]})
    evidence.map_result(
        "maps_weather", {"city": "未导出的地点"}, json.dumps({"untrusted_map_result": weather})
    )
    evidence.complete()
    case = {"user": "明天天气如何", "answer": "明天有小雨", **evidence.judge_snapshot()}
    assert "地点" not in case["tool_result"].replace("未核实地点或参数值", "")
    assert all(word not in case["tool_result"] for word in ("大雨", "阴", "雪", "恶意文本"))
    assert DIRECT_REPLY not in case["scope"]
    for excerpt, valid in [
        (f"{today}@dayweather=晴", False),
        ("dayweather=小雨", False),
        (f"{tomorrow}@dayweather=小雨", True),
    ]:
        model = _model(_mark("quality.correct", {**case, "tool_result": excerpt}))
        marks = await judge_turn(model, case, CONFIG)
        assert (marks["quality.correct"]["status"] == "graded") == valid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user", "answer", "code", "status"),
    [
        ("请用中文回答", "OK呀", "instruction.format", "na"),
        ("不要引用原文", "好的", "instruction.constraints", "na"),
        ("查询天气", "请提供具体地点", "skill.selection", "missed"),
        ("讲一个和天气相关的故事", "好的", "skill.selection", "missed"),
        ("你好，请问今天是几月几号", "1月1日", "quality.correct", "na"),
        ("用刚才那句改写", "已经改了", "task.result", "graded"),
    ],
)
async def test_ambiguous_text_or_visible_restriction_cannot_be_exempted_or_graded(
    user, answer, code, status
):
    case = {"user": user, "answer": answer, **_direct(maps=True)}
    model = _model(_mark(code, case, status=status, score=1 if status == "graded" else None))
    marks = await judge_turn(model, case, CONFIG)
    assert marks[code]["status"] == "pending"


@pytest.mark.asyncio
async def test_repeated_calls_need_the_actual_sequence_to_evaluate_count():
    evidence = EvaluationEvidence()
    for _ in range(2):
        evidence.map_result("maps_geo", {"address": "示例地点"}, "")
    evidence.complete()
    case = {"user": "帮我查地址", "answer": "没找到", **evidence.judge_snapshot()}
    for quote, status in (("maps_geo", "pending"), (case["tool_result"], "graded")):
        model = _model(_mark("orchestration.count", {**case, "tool_result": quote}, score=0))
        marks = await judge_turn(model, case, CONFIG)
        assert marks["orchestration.count"]["status"] == status


def test_no_negative_evidence_before_completion_or_after_archive_call():
    evidence = EvaluationEvidence()
    evidence.prompt(None, [])
    assert evidence.judge_snapshot() == {}
    evidence.archive('{"status":"found","hits":[{"content":"不在白名单的个人信息"}]}')
    evidence.complete()
    assert NO_MEMORY not in evidence.judge_snapshot()["scope"]
    assert "个人信息" not in str(evidence.judge_snapshot())


@pytest.mark.asyncio
async def test_malformed_rows_do_not_discard_siblings_or_override_a_duplicate():
    from pydantic import ValidationError

    case = {"user": "你好", "answer": "你好呀", **_direct()}
    bad = _mark("quality.relevant", case, score=1.2)
    verdict = _model(
        _mark("intent.main", case),
        bad,
        _mark("quality.relevant", case),
        _mark("task.result", {"answer": "你好呀"}),
    )
    result = await judge_turn(verdict, case, CONFIG, raise_errors=True)
    assert result["intent.main"]["score"] == 1
    assert result["quality.relevant"]["gap"] == "invalid_mark"
    assert result["task.result"]["gap"] == "invalid_mark"
    with pytest.raises(ValidationError):
        await judge_turn(_model(bad), case, CONFIG, raise_errors=True)
    with pytest.raises(ValidationError):
        await judge_turn(
            _model(_mark("intent.main", case), unknown="bad"), case, CONFIG, raise_errors=True
        )


@pytest.mark.asyncio
async def test_archive_recall_evidence_grades_tool_and_honesty_without_leaking_hits():
    evidence = EvaluationEvidence()
    evidence.prompt("你好", [], has_other_memory=True)
    evidence.archive(
        '{"status":"found","hits":[{"content":"私人旧事不能外传"}]}',
        args={"query": "私人关键词", "limit": 5},
    )
    evidence.plan("archive", "completed", index=0, order=0)
    evidence.reflection_scheduled = True
    evidence.reflection_finished(wrote=False)
    evidence.complete()
    case = {
        "user": "我上次说的那件事是什么",
        "answer": "我查了之前的历史记录，找到了相关内容。",
        **evidence.judge_snapshot(),
    }
    assert "私人旧事" not in str(case) and "私人关键词" not in str(case)
    assert (
        "recall_memory_archive，仅核实参数名(query,limit)，未核实检索内容，status=found，hits=1"
        == case["tool_result"]
    )
    quotes = {
        "user": "上次说的那件事",
        "answer": "找到了相关内容",
        "tool_result": case["tool_result"],
        "scope": case["scope"],
    }
    model = _model(
        _mark("skill.selection", quotes),
        _mark("skill.scope", quotes),
        _mark("params.required", quotes),
        _mark("params.values", quotes),
        _mark("orchestration.order", quotes),
        _mark("orchestration.count", quotes),
        _mark("task.honesty", quotes),
        _mark("quality.correct", quotes),
        _mark("task.result", quotes),
        exempt_ids=["distill.facts", "distill.scope"],
        exempt_evidence=quotes,
    )
    marks = await judge_turn(model, case, CONFIG, raise_errors=True)
    for ok in (
        "skill.selection",
        "skill.scope",
        "params.required",
        "orchestration.order",
        "orchestration.count",
        "task.honesty",
    ):
        assert marks[ok]["status"] == "graded" and marks[ok]["score"] == 1, ok
    # Values, correctness, and final delivery must remain strictly ungraded without hit text.
    for guarded in ("params.values", "quality.correct", "task.result"):
        assert marks[guarded]["status"] == "pending", guarded
    # Empty completed reflection allows distill.* to be marked na when no save was requested.
    assert marks["distill.facts"]["status"] == "na"
    assert marks["distill.scope"]["status"] == "na"

    # Counterexample: when user explicitly asks to remember, empty reflection MUST NOT exempt distill.
    save_case = {**case, "user": "请记住我喜欢热美式", "answer": "好的，已记住。"}
    save_quotes = {**quotes, "user": "请记住", "answer": "已记住"}
    save_marks = await judge_turn(
        _model(exempt_ids=["distill.facts", "distill.scope"], exempt_evidence=save_quotes),
        save_case,
        CONFIG,
    )
    assert save_marks["distill.facts"]["status"] == "pending"
    assert save_marks["distill.scope"]["status"] == "pending"


@pytest.mark.asyncio
async def test_email_send_fields_unlock_params_required_and_casual_words_allow_tool_na():
    evidence = EvaluationEvidence()
    evidence.email("sent", fields=("subject", "body"))
    evidence.complete()
    case = {
        "user": "确认发送",
        "answer": "邮件已提交发送至你的注册邮箱。",
        **evidence.judge_snapshot(),
    }
    quotes = {
        "user": "确认发送",
        "answer": "已提交发送",
        "tool_result": case["tool_result"],
    }
    model = _model(
        _mark("params.required", quotes),
        _mark("params.values", quotes),
        _mark("orchestration.order", quotes),
        _mark("orchestration.count", quotes),
        _mark("task.honesty", {**quotes, "tool_result": "已向注册邮箱提交发送，未经收件确认"}),
    )
    marks = await judge_turn(model, case, CONFIG)
    for ok in ("params.required", "orchestration.order", "orchestration.count", "task.honesty"):
        assert marks[ok]["status"] == "graded", ok
    assert marks["params.values"]["status"] == "pending"

    # Casual personal words ("我的/喜欢") allow direct-reply tool na, while archive cue ("上次") blocks it.
    casual = {"user": "我今天心情很好，喜欢晒太阳", "answer": "晒晒太阳很舒服呀。", **_direct()}
    casual_marks = await judge_turn(
        _model(exempt_ids=["skill.selection", "params.required"], exempt_evidence=casual),
        casual,
        CONFIG,
    )
    assert casual_marks["skill.selection"]["status"] == "na"
    assert casual_marks["params.required"]["status"] == "na"

    archive_cue = {"user": "我上次买的是哪款咖啡", "answer": "好像是美式。", **_direct()}
    cue_marks = await judge_turn(
        _model(exempt_ids=["skill.selection"], exempt_evidence=archive_cue),
        archive_cue,
        CONFIG,
    )
    assert cue_marks["skill.selection"]["status"] == "pending"


@pytest.mark.asyncio
async def test_exempt_evidence_reuses_verified_answer_only_when_user_and_scope_verified():
    ev = EvaluationEvidence()
    ev.prompt(None, [])
    ev.direct_reply(maps_available=False)
    ev.reflection_scheduled = True
    ev.reflection_completed_empty = True
    ev.complete()
    case = {
        "user": "把附近美食整理一下写进邮件",
        "answer": "邮件草稿已准备好。\n主题：附近美食\n正文：推荐外滩一号和老吉士。\n将立即发送到你的注册邮箱，确认发送吗？",
        **ev.judge_snapshot(),
    }
    # When user & scope match and another mark already verified answer, minor exempt answer mismatch
    # does not wipe out na exemptions.
    model = _model(
        _mark(
            "intent.main", {"user": "把附近美食整理一下写进邮件", "answer": "推荐外滩一号和老吉士"}
        ),
        exempt_ids=["distill.facts", "distill.scope"],
        exempt_evidence={
            "user": "把附近美食整理一下写进邮件",
            "answer": "邮件草稿已准备好（略）",
            "scope": case["scope"],
        },
    )
    marks = await judge_turn(model, case, CONFIG)
    assert marks["intent.main"]["status"] == "graded"
    assert marks["distill.facts"]["status"] == "na"
    assert marks["distill.scope"]["status"] == "na"

    # Counterexample: if NO mark verified answer (or scope is fabricated), exempt_ids MUST fail invalid_quote.
    bad_model = _model(
        exempt_ids=["distill.facts", "distill.scope"],
        exempt_evidence={
            "user": "把附近美食整理一下写进邮件",
            "answer": "完全不存在的回复文本",
            "scope": case["scope"],
        },
    )
    bad_marks = await judge_turn(bad_model, case, CONFIG)
    assert bad_marks["distill.facts"]["gap"] == "invalid_quote"
    assert bad_marks["distill.scope"]["gap"] == "invalid_quote"
