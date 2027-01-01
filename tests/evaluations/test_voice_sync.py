"""Offline checks for opt-in, trace isolation and background score aggregation."""

import asyncio
from types import SimpleNamespace as Row
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.core.evaluation_evidence import EvaluationEvidence
from app.core.judge_config import OnlineJudgePolicy
from app.core.settings import settings
from evaluations import voice_sync
from evaluations.scorecard import annotation_questions, load_scorecard

A, B = "a" * 32, "b" * 32
PROJECT = "test-project"
PRO = "deepseek-v4-pro"
FLASH = "deepseek-v4.1-flash"


def _enable(monkeypatch, model=PRO, **limits):
    monkeypatch.setattr(settings, "_online_judge_policy", OnlineJudgePolicy(model=model, **limits))


def _page(*items, page=1, total_pages=1, cursor=None):
    return Row(data=items, meta=Row(page=page, total_pages=total_pages, cursor=cursor))


def _sdk():
    sdk = Mock()
    sdk.api.projects.get.return_value = _page(Row(id=PROJECT))
    sdk.api.score_configs.get.return_value = _page()
    sdk.api.scores_v3.get_many_v3.return_value = _page()
    return sdk


def _rubric():
    return [
        Row(name=name, is_archived=False, data_type="NUMERIC", min_value=0, max_value=q["weight"])
        for name, q in annotation_questions(load_scorecard()).items()
    ]


def test_only_one_project_with_a_complete_active_rubric_can_enable_scoring():
    sdk = _sdk()
    config = load_scorecard()
    for projects in [(), (Row(id=PROJECT), Row(id="unrelated"))]:
        sdk.api.projects.get.return_value = _page(*projects)
        assert voice_sync.configured_project(sdk, config) is None
    sdk.api.score_configs.get.assert_not_called()
    sdk.api.projects.get.return_value = _page(Row(id=PROJECT))
    rows = _rubric()
    sdk.api.score_configs.get.side_effect = [
        _page(*rows[:-1], total_pages=2),
        _page(rows[-1], page=2, total_pages=2),
    ]
    assert voice_sync.configured_project(sdk, config) == PROJECT
    assert [c.kwargs["page"] for c in sdk.api.score_configs.get.call_args_list] == [1, 2]


@pytest.mark.parametrize(
    "change",
    [
        {"name": "unrelated"},
        {"is_archived": True},
        {"min_value": 1},
        {"max_value": 999},
        {"data_type": "BOOLEAN"},
    ],
)
def test_one_incompatible_question_disables_project(change):
    sdk = _sdk()
    rows = _rubric()
    vars(rows[-1]).update(change)
    sdk.api.score_configs.get.return_value = _page(*rows)
    assert voice_sync.configured_project(sdk, load_scorecard()) is None


@pytest.mark.asyncio
async def test_unconfigured_worker_never_reads_traces_or_publishes(monkeypatch):
    async with voice_sync.scoring_lifespan(None) as inactive:
        assert inactive is None
    worker = voice_sync.VoiceScorer(_sdk())
    refresh = Mock()
    monkeypatch.setattr(worker, "refresh", refresh)
    await worker._batch({"session": {A}}, poll=True)
    assert worker.project is None
    worker.sdk.api.scores_v3.get_many_v3.assert_not_called()
    refresh.assert_not_called()


def test_annotation_poll_selects_only_this_projects_voice_turn_without_content():
    sdk = _sdk()
    worker = voice_sync.VoiceScorer(sdk)
    worker.project = PROJECT
    start = worker.since
    name = next(iter(annotation_questions(worker.config)))

    def score(tid, project=PROJECT, kind="trace"):
        return Row(
            project_id=project,
            subject=Row(kind=kind, id=tid),
            name=name,
            source="ANNOTATION",
            data_type="NUMERIC",
        )

    def node(sid, project=PROJECT, tid=A, name="voice.turn"):
        return Row(project_id=project, trace_id=tid, session_id=sid, name=name)

    scores = sdk.api.scores_v3.get_many_v3
    scores.side_effect = [
        _page(score(B, "other"), score(B, kind="observation"), cursor="later"),
        _page(score(A), score(A)),
    ]
    spans = sdk.api.observations.get_many
    spans.return_value = _page(
        node("correct"),
        node("wrong-project", project="other"),
        node("wrong-trace", tid=B),
        node("wrong-type", name="voice.asr"),
        node(None),
    )
    assert worker.annotations() == {"correct"}
    assert scores.call_args.kwargs["cursor"] == "later"
    for request in scores.call_args_list:
        params = request.kwargs
        assert params["fields"] == "subject" and params["source"] == "ANNOTATION"
        assert params["from_timestamp"] == start
        assert set(params["name"].split(",")) == set(annotation_questions(worker.config))
    spans.assert_called_once()
    assert spans.call_args.kwargs["trace_id"] == A
    assert spans.call_args.kwargs["fields"] == "core,basic"
    assert start < worker.since < scores.call_args.kwargs["to_timestamp"]


@pytest.mark.asyncio
async def test_batch_waits_for_all_notified_traces_before_reusing_and_publishing(monkeypatch):
    sdk = _sdk()
    sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker = voice_sync.VoiceScorer(sdk)
    worker.project = PROJECT
    complete = {"turns": [{"trace_id": A}, {"trace_id": B}]}
    fetch = Mock(side_effect=[{"turns": []}, {"turns": [{"trace_id": A}]}, complete])
    read = Mock(return_value={A: {"intent.main": {"score": 1}}})
    build = Mock(return_value={"session": {}})
    publish = Mock()
    monkeypatch.setattr(voice_sync, "fetch_session", fetch)
    monkeypatch.setattr(voice_sync, "read_judgments", read)
    monkeypatch.setattr(voice_sync, "build_report", build)
    monkeypatch.setattr(voice_sync, "publish", publish)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await worker._batch({"session": {A, B}}, poll=False)
    assert fetch.call_args_list == [call(sdk, PROJECT, "session", config=worker.config)] * 3
    read.assert_called_once_with(sdk, [A, B], worker.config)
    build.assert_called_once_with(complete, worker.config, judgments=read.return_value)
    publish.assert_called_once_with(sdk, build.return_value)


@pytest.mark.asyncio
async def test_poll_keeps_pending_trace_requirements_and_adds_historical_reviews(monkeypatch):
    worker = voice_sync.VoiceScorer(_sdk())
    worker.project = PROJECT
    worker.sdk.api.score_configs.get.return_value = _page(*_rubric())
    monkeypatch.setattr(worker, "annotations", Mock(return_value={"current", "other"}))
    refresh = Mock(return_value=True)
    monkeypatch.setattr(worker, "refresh", refresh)
    await worker._batch({"current": {A}}, poll=True)
    refresh.assert_has_calls(
        [call("current", {A}, {}, {}), call("other", set(), {}, {})], any_order=True
    )


@pytest.mark.asyncio
async def test_notifications_coalesce_by_session_and_lifespan_awaits_cancellation(monkeypatch):
    started = asyncio.get_running_loop().create_future()
    stopped = asyncio.Event()

    async def batch(pending, poll):
        started.set_result((pending, asyncio.current_task()))
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    async with voice_sync.scoring_lifespan(_sdk()) as worker:
        monkeypatch.setattr(worker, "_batch", batch)
        worker.notify("ignored", None)
        worker.notify("first", A)
        worker.notify("first", B)
        worker.notify("first", A)
        worker.notify("second", "c" * 32)
        pending, task = await asyncio.wait_for(started, timeout=2)
        assert pending == {"first": {A, B}, "second": {"c" * 32}}
    assert stopped.is_set() and task.cancelled()
    worker.notify("late", A)
    assert worker.queue.empty()


@pytest.mark.asyncio
async def test_optional_judge_masks_current_turn_and_does_not_resend_on_retry(monkeypatch):
    from app.core import llm

    sdk = _sdk()
    _enable(monkeypatch)
    worker = voice_sync.VoiceScorer(sdk)
    worker.project = PROJECT
    sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker.notify("one", A, user="请检查 demo@example.com", answer="已检查")
    worker.notify("one", A)
    worker.notify("one", B, user="x" * 8000, answer="超长")
    assert worker.cases == {("one", A): ({"user": "请检查 <EMAIL>", "answer": "已检查"}, None)}
    factory = Mock()
    marks = {"quality.relevant": {"score": 0.5, "source": "llm", "reason": "部分相关"}}
    judge = AsyncMock(return_value=marks)
    refresh = Mock(side_effect=[False, True])
    monkeypatch.setattr(llm, "get_model", factory)
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    monkeypatch.setattr(worker, "refresh", refresh)
    monkeypatch.setattr(worker, "annotations", Mock(side_effect=TimeoutError))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await worker._batch({"one": {A, B}}, poll=True)
    judge.assert_awaited_once_with(
        factory.return_value,
        {"user": "请检查 <EMAIL>", "answer": "已检查"},
        worker.config,
        judge_model=PRO,
        raise_errors=True,
    )
    factory.assert_called_once_with(PRO, enable_thinking=False, purpose="eval_judge")
    assert not worker.cases
    statuses = {A: voice_sync._Status("judged", 1, PRO), B: voice_sync._Status("oversize")}
    assert refresh.call_args_list == [call("one", {A, B}, {A: marks}, statuses)] * 2


@pytest.mark.asyncio
async def test_judge_unavailable_keeps_metrics_and_never_scores_another_session(monkeypatch):
    from app.core import llm

    _enable(monkeypatch)
    worker = voice_sync.VoiceScorer(_sdk())
    worker.project = PROJECT
    worker.sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker.notify("one", A, user="测试问题", answer="回答")
    worker.notify("two", B, user="测试", answer="")
    factory = Mock(side_effect=TimeoutError)
    refresh = Mock(return_value=True)
    monkeypatch.setattr(llm, "get_model", factory)
    monkeypatch.setattr(worker, "refresh", refresh)
    await worker._batch({"one": {A}, "two": {B}}, poll=False)
    assert factory.call_count == 1
    refresh.assert_has_calls(
        [
            call("one", {A}, {}, {A: voice_sync._Status("setup", 0, PRO)}),
            call("two", {B}, {}, {B: voice_sync._Status("incomplete")}),
        ],
        any_order=True,
    )


def test_judge_is_opt_in_and_never_overwrites_a_stored_grade(monkeypatch):
    worker = voice_sync.VoiceScorer(_sdk())
    worker.notify("one", A, user="测试问题", answer="回答")
    assert not worker.cases
    worker.project = PROJECT
    snapshot = {"turns": [{"trace_id": A}, {"trace_id": B}]}
    monkeypatch.setattr(voice_sync, "fetch_session", Mock(return_value=snapshot))
    monkeypatch.setattr(voice_sync, "read_judgments", Mock(return_value={A: {"original": 1}}))
    build = Mock()
    monkeypatch.setattr(voice_sync, "build_report", build)
    monkeypatch.setattr(voice_sync, "publish", Mock())
    assert worker.refresh("one", {A}, {A: {"new": 1}, B: {"other": 2}})
    build.assert_called_once_with(snapshot, worker.config, judgments={A: {"original": 1, "new": 1}})


@pytest.mark.asyncio
async def test_withdrawn_rubric_and_mask_failure_do_not_expose_content(monkeypatch, caplog):
    _enable(monkeypatch)
    worker = voice_sync.VoiceScorer(_sdk())
    worker.project = PROJECT
    judge = AsyncMock()
    monkeypatch.setattr(worker, "_judge", judge)
    worker.notify("one", A, user="测试问题", answer="回答")
    await worker._batch({"one": {A}}, poll=False)
    judge.assert_not_awaited()
    assert not worker.cases and not worker.project
    monkeypatch.setattr(voice_sync, "mask_trace_data", Mock(side_effect=TypeError("sensitive")))
    worker.notify("one", B, user="测试问题", answer="回答")
    assert not worker.cases and "sensitive" not in caplog.text
    assert worker.queue.qsize() == 2


@pytest.mark.asyncio
async def test_listener_switches_before_dispatch_and_skips_self_or_sensitive(monkeypatch):
    from app.core import llm

    worker = voice_sync.VoiceScorer(_sdk())
    _enable(monkeypatch)
    evidence = EvaluationEvidence()
    evidence.executor_model = PRO
    worker.notify("one", A, user="只列两点", answer="甲、乙", evidence=evidence)
    for text in ["验证码是1234", "邮件正文：请保密", "我的坐标 40.1234,119.4567"]:
        worker.notify("one", B, user=text, answer="收到")
    assert not worker.cases
    evidence.executor_model = "qwen-test"
    worker.notify("one", A, user="请记住我喜欢简短回答", answer="已记住", evidence=evidence)
    evidence.saved("我喜欢简短回答", "请记住我喜欢简短回答")
    judge = AsyncMock(return_value={"intent.main": {"score": 1}})
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    factory = Mock()
    monkeypatch.setattr(llm, "get_model", factory)
    _enable(monkeypatch, FLASH, daily_max_calls=1)
    assert await worker._judge({A: worker.cases["one", A]}) == {A: judge.return_value}
    assert "memory_saved" in judge.await_args.args[1]
    assert judge.await_args.kwargs == {"judge_model": FLASH, "raise_errors": True}
    factory.assert_called_once_with(FLASH, enable_thinking=False, purpose="eval_judge")
    _enable(monkeypatch, PRO, daily_max_calls=1)
    assert not await worker._judge({B: worker.cases["one", A]})
    _enable(monkeypatch, None)
    assert not await worker._judge({A: worker.cases["one", A]})
    judge.assert_awaited_once()


@pytest.mark.asyncio
async def test_judge_concurrency_and_revocation_do_not_grade_inflight(monkeypatch):
    from app.core import llm

    worker = voice_sync.VoiceScorer(_sdk())
    _enable(monkeypatch, max_concurrency=1)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def judge(*args, **kwargs):
        started.set()
        await finish.wait()
        return {"intent.main": {"score": 1}}

    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    factory = Mock()
    monkeypatch.setattr(llm, "get_model", factory)
    case = ({"user": "测试", "answer": "收到"}, None)
    first = asyncio.create_task(worker._judge({A: case}))
    second = asyncio.create_task(worker._judge({B: case}))
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.sleep(0)
    assert worker._active == 1
    _enable(monkeypatch, None)
    finish.set()
    assert await asyncio.gather(first, second) == [{}, {}]
    assert worker._active == 0
    factory.assert_called_once()


@pytest.mark.asyncio
async def test_one_conversation_judges_in_parallel_and_publishes_once(monkeypatch):
    from app.core import llm

    _enable(monkeypatch, max_concurrency=2, daily_max_calls=3)
    sdk = _sdk()
    sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker = voice_sync.VoiceScorer(sdk)
    refresh = Mock(return_value=True)
    monkeypatch.setattr(worker, "refresh", refresh)
    monkeypatch.setattr(llm, "get_model", Mock())
    inputs = {A: "甲", B: "乙", "c" * 32: "丙", "d" * 32: "丁"}
    points = {text: index / 4 for index, text in enumerate(inputs.values())}
    both_started = asyncio.Event()
    release = asyncio.Event()
    seen = []

    async def judge(model, case, *args, **kwargs):
        seen.append(case["user"])
        if len(seen) == 2:
            both_started.set()
        await release.wait()
        return {"intent.main": {"score": points[case["user"]]}}

    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    for trace, user in inputs.items():
        worker.notify("one", trace, user=user, answer="回答")
    batch = asyncio.create_task(worker._batch({"one": set(inputs)}, poll=False))
    try:
        await asyncio.wait_for(both_started.wait(), timeout=2)
        assert worker._active == worker._calls == 2
        refresh.assert_not_called()
    finally:
        release.set()
        await asyncio.wait_for(batch, timeout=2)
    refresh.assert_called_once()
    sid, expected, marks, statuses = refresh.call_args.args
    assert sid == "one" and expected == statuses.keys() == inputs.keys()
    assert worker._active == 0 and worker._calls == len(set(seen)) == len(seen) == 3
    for tid, user in inputs.items():
        if user in seen:
            assert marks[tid] == {"intent.main": {"score": points[user]}}
            assert statuses[tid] == voice_sync._Status("judged", 1, PRO)
        else:
            assert tid not in marks and statuses[tid] == voice_sync._Status("budget", 0, PRO)


@pytest.mark.asyncio
async def test_cancelled_multi_turn_batch_releases_active_slots_and_skips_waiting_turns(
    monkeypatch,
):
    from app.core import llm

    _enable(monkeypatch, max_concurrency=2)
    worker = voice_sync.VoiceScorer(_sdk())
    entered = asyncio.Event()
    stopped = []
    started = []

    async def judge(model, case, *args, **kwargs):
        started.append(case["user"])
        if len(started) == 2:
            entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.append(case["user"])

    monkeypatch.setattr(llm, "get_model", Mock())
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    cases = {str(i): ({"user": str(i), "answer": "回答"}, None) for i in range(3)}
    batch = asyncio.create_task(worker._judge(cases))
    await asyncio.wait_for(entered.wait(), timeout=2)
    batch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await batch
    assert set(started) == set(stopped) == {"1", "2"}
    assert worker._active == 0 and worker._calls == 2


@pytest.mark.asyncio
async def test_late_memory_requeues_its_own_turn_once_with_masked_input(monkeypatch):
    from app.core import llm

    worker = voice_sync.VoiceScorer(_sdk())
    _enable(monkeypatch)
    monkeypatch.setattr(llm, "get_model", Mock())
    judge = AsyncMock(return_value={"intent.main": {"score": 1}})
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    evidence = EvaluationEvidence()
    user = "请记住我喜欢简短回答"
    worker.notify("original", A, user=user, answer="已记录 demo@example.com", evidence=evidence)
    assert worker.queue.get_nowait() == ("original", A)
    await worker._judge({A: worker.cases.pop(("original", A))}, session="original")
    assert "memory_saved" not in judge.await_args.args[1]
    evidence.saved("我喜欢简短回答", user)
    assert worker.queue.get_nowait() == ("original", A)
    await worker._judge({A: worker.cases.pop(("original", A))}, session="original")
    assert "memory_saved" in judge.await_args.args[1]
    assert judge.await_args.args[1]["answer"] == "已记录 <EMAIL>"
    evidence.saved("我喜欢简短回答", user)
    assert worker.queue.empty() and judge.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reason", "attempts"),
    [
        (TimeoutError("private"), "timeout", 2),
        (ConnectionError("private"), "unavailable", 2),
        (voice_sync.OutputParserException("private"), "invalid", 1),
        (ValueError("private"), "failed", 1),
    ],
)
async def test_transient_only_retry_is_bounded_and_never_logs_provider_details(
    monkeypatch, caplog, error, reason, attempts
):
    from app.core import llm

    _enable(monkeypatch)
    worker = voice_sync.VoiceScorer(_sdk())
    factory = Mock()
    judge = AsyncMock(side_effect=error)
    monkeypatch.setattr(llm, "get_model", factory)
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    statuses = {}
    assert not await worker._judge(
        {A: ({"user": "问题", "answer": "回答"}, None)}, statuses=statuses
    )
    assert statuses == {A: voice_sync._Status(reason, attempts, PRO)}
    assert worker._calls == judge.await_count == attempts and worker._active == 0
    assert "private" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["budget", "changed", "partial"])
async def test_retry_rechecks_policy_and_releases_slot_before_backoff(monkeypatch, action):
    from app.core import llm

    _enable(monkeypatch, daily_max_calls=1 if action == "budget" else 2)
    worker = voice_sync.VoiceScorer(_sdk())
    results = {"intent.main": {"score": 0}, "quality.correct": {"status": "pending"}}
    limit = RuntimeError("private")
    limit.status_code = 429
    judge = AsyncMock(side_effect=[limit, results])

    async def backoff(seconds):
        assert seconds > 0 and worker._active == 0
        if action == "changed":
            _enable(monkeypatch, FLASH)

    monkeypatch.setattr(llm, "get_model", Mock())
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    monkeypatch.setattr(asyncio, "sleep", backoff)
    status, marks = await worker._dispatch({"user": "问题", "answer": "回答"})
    attempts = 2 if action == "partial" else 1
    assert status == voice_sync._Status(action, attempts, PRO)
    assert worker._calls == judge.await_count == attempts
    assert marks == (results if attempts == 2 else {})


@pytest.mark.asyncio
async def test_judge_status_is_safe_deterministic_and_only_published_for_expected_turns(
    monkeypatch, caplog
):
    _enable(monkeypatch)
    sdk = _sdk()
    sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker = voice_sync.VoiceScorer(sdk)
    snapshot = {
        "project_id": PROJECT,
        "session_id": "one",
        "turns": [
            {
                "trace_id": tid,
                "timestamp": "2026-01-01T04:00:00+08:00",
                "nodes": ["chat.turn"],
                "metrics": {},
            }
            for tid in (A, B)
        ],
    }
    monkeypatch.setattr(voice_sync, "fetch_session", Mock(return_value=snapshot))
    monkeypatch.setattr(voice_sync, "publish", Mock())
    judge = AsyncMock()
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    for _ in range(2):
        worker.notify("one", A, user="我的密码是private", answer="私密内容")
        worker.notify("one", B)
        await worker._batch({"one": {A, B}}, poll=False)
    judge.assert_not_awaited()
    first, second = sdk.create_score.call_args_list
    assert first == second
    row = first.kwargs
    assert row["trace_id"] == A and row["name"] == "card_judge_status"
    assert row["value"] == "隐私保护" and row["data_type"] == "CATEGORICAL"
    assert row["metadata"]["judge_reason"] == "private" and row["metadata"]["judge_attempts"] == 0
    assert "密码" not in str(row) + caplog.text and "私密内容" not in str(row) + caplog.text
    assert sdk.flush.call_count == 2
    worker.notify("one", A)
    await worker._batch({"one": {A}}, poll=False)
    assert sdk.create_score.call_count == 2


@pytest.mark.asyncio
async def test_previous_results_and_ingestion_delay_do_not_cause_duplicate_dispatch(monkeypatch):
    from app.core import llm

    _enable(monkeypatch)
    sdk = _sdk()
    sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker = voice_sync.VoiceScorer(sdk)
    saved = {"intent.main": {"score": 1, "source": "llm"}}
    lookup = Mock(return_value={A: saved})
    judge = AsyncMock(return_value=saved)
    monkeypatch.setattr(llm, "get_model", Mock())
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    monkeypatch.setattr(voice_sync, "read_judgments", lookup)
    refresh = Mock(return_value=True)
    monkeypatch.setattr(worker, "refresh", refresh)
    evidence = EvaluationEvidence()
    user = "请记住我喜欢简短回答"
    for _ in range(2):
        worker.notify("one", A, user="问题", answer="回答")
        worker.notify("one", B, user=user, answer="已记录", evidence=evidence)
        await worker._batch({"one": {A, B}}, poll=False)
    judge.assert_awaited_once()
    assert judge.await_args.args[1]["user"] == user
    lookup.return_value = {B: saved}
    evidence.saved("我喜欢简短回答", user)
    await worker._batch({"one": {B}}, poll=False)
    assert judge.await_count == 2 and "memory_saved" in judge.await_args.args[1]
    lookup.side_effect = RuntimeError("private")
    worker.notify("one", A, user="问题", answer="回答")
    await worker._batch({"one": {A}}, poll=False)
    refresh.assert_called_with("one", {A}, {}, {A: voice_sync._Status("lookup")})
    assert judge.await_count == 2


@pytest.mark.asyncio
async def test_invalid_structured_verdict_is_diagnosed_once_without_leaking_payload(
    monkeypatch, caplog
):
    from app.core import llm

    _enable(monkeypatch)
    sdk = _sdk()
    sdk.api.score_configs.get.return_value = _page(*_rubric())
    worker = voice_sync.VoiceScorer(sdk)
    factory = Mock()
    invoke = AsyncMock(return_value={"marks": [{"private": "bad-payload"}]})
    factory.return_value.with_structured_output.return_value.ainvoke = invoke
    monkeypatch.setattr(llm, "get_model", factory)
    refresh = Mock(return_value=True)
    monkeypatch.setattr(worker, "refresh", refresh)
    for _ in range(2):
        worker.notify("one", A, user="问题", answer="回答")
        await worker._batch({"one": {A}}, poll=False)
    invoke.assert_awaited_once()
    assert refresh.call_args_list == [
        call("one", {A}, {}, {A: voice_sync._Status("invalid", 1, PRO)}),
        call("one", {A}, {}, {}),
    ]
    assert "bad-payload" not in caplog.text


@pytest.mark.asyncio
async def test_unresolved_verdict_keeps_per_question_gaps_without_claiming_a_score(monkeypatch):
    from app.core import llm

    _enable(monkeypatch)
    worker = voice_sync.VoiceScorer(_sdk())
    results = {
        "quality.correct": {"status": "pending", "gap": "missing_reference"},
        "instruction.format": {"status": "na", "score": None},
    }
    monkeypatch.setattr(llm, "get_model", Mock())
    judge = AsyncMock(return_value=results)
    monkeypatch.setattr(voice_sync, "judge_turn", judge)
    evidence = EvaluationEvidence()
    evidence.prompt(None, [])
    evidence.direct_reply(maps_available=False)
    evidence.complete()
    statuses = {}
    marks = await worker._judge(
        {A: ({"user": "问题", "answer": "回答"}, evidence)}, statuses=statuses
    )
    assert marks[A] == results
    assert statuses[A] == voice_sync._Status("unsupported", 1, PRO)
    judge.assert_awaited_once()
    assert judge.await_args.args[1]["scope"] == evidence.judge_snapshot()["scope"]


@pytest.mark.asyncio
async def test_batch_rechecks_config_when_judge_is_disabled(monkeypatch):
    worker = voice_sync.VoiceScorer(_sdk())
    worker.project = PROJECT
    annotations = Mock()
    refresh = Mock()
    monkeypatch.setattr(worker, "annotations", annotations)
    monkeypatch.setattr(worker, "refresh", refresh)
    assert not worker.cases
    await worker._batch({"one": {A}}, poll=True)
    assert worker.project is None
    annotations.assert_not_called()
    refresh.assert_not_called()


@pytest.mark.asyncio
async def test_batch_preserves_queues_when_config_check_fails(monkeypatch):
    worker = voice_sync.VoiceScorer(_sdk())
    worker.project = PROJECT
    case = ({"user": "问题", "answer": "回答"}, None)
    worker.cases = {("one", A): case}
    worker._skipped = {("one", B): voice_sync._Status("private")}
    worker._supplements = {("one", A)}
    monkeypatch.setattr(
        voice_sync, "configured_project", Mock(side_effect=TimeoutError("unavailable"))
    )
    with pytest.raises(TimeoutError):
        await worker._batch({"one": {A, B}}, poll=False)
    assert worker.project == PROJECT
    assert worker.cases == {("one", A): case}
    assert worker._skipped == {("one", B): voice_sync._Status("private")}
    assert worker._supplements == {("one", A)}


def test_system_email_draft_preview_passes_privacy_only_when_body_and_user_are_safe(monkeypatch):
    _enable(monkeypatch)
    worker = voice_sync.VoiceScorer(_sdk())
    draft_evidence = EvaluationEvidence()
    draft_evidence.email_draft(
        had_subject=False,
        had_body=False,
        has_subject=True,
        has_body=True,
        needs_time=False,
    )
    safe_preview = (
        "邮件草稿已准备好。\n"
        "主题：北京南站到首都机场路线\n"
        "正文：全程约37公里，预计45分钟。\n"
        "将立即发送到你的注册邮箱，确认发送吗？"
    )
    worker.notify(
        "one",
        A,
        user="查一下从北京南站到首都机场怎么开车，并整理成邮件草稿发给我",
        answer=safe_preview,
        evidence=draft_evidence,
    )
    assert ("one", A) in worker.cases
    assert ("one", A) not in worker._skipped

    # Counterexamples that MUST still be blocked as private:
    blocked_cases = [
        # 1. Draft preview without draft evidence.
        ("帮我查一下路线", safe_preview, None),
        # 2. User directly dictating email body content.
        ("发封邮件，正文是今晚保密安排", safe_preview, draft_evidence),
        # 3. Draft body containing secrets / phone / address / recipient / URL / coordinates.
        (
            "整理成邮件草稿",
            "邮件草稿已准备好。\n主题：测试\n正文：验证码是123456\n确认发送吗？",
            draft_evidence,
        ),
        (
            "整理成邮件草稿",
            "邮件草稿已准备好。\n主题：联系\n正文：手机号13800138000\n确认发送吗？",
            draft_evidence,
        ),
        (
            "整理成邮件草稿",
            "邮件草稿已准备好。\n主题：住址\n正文：家庭住址在朝阳区\n确认发送吗？",
            draft_evidence,
        ),
        (
            "整理成邮件草稿",
            "邮件草稿已准备好。\n主题：通知\n正文：发给收件人张三\n确认发送吗？",
            draft_evidence,
        ),
        (
            "整理成邮件草稿",
            "邮件草稿已准备好。\n主题：坐标\n正文：位置 39.9042,116.4074\n确认发送吗？",
            draft_evidence,
        ),
    ]
    for index, (user_text, answer_text, ev) in enumerate(blocked_cases):
        tid = f"{index + 1:032x}"
        worker.notify("one", tid, user=user_text, answer=answer_text, evidence=ev)
        assert ("one", tid) not in worker.cases, (index, user_text)
        assert worker._skipped[("one", tid)] == voice_sync._Status("private")
