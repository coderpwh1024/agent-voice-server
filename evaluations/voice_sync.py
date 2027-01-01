"""Aggregate native scores off the request path, without retrieving trace inputs or outputs."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from functools import partial
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import httpx
from langchain_core.exceptions import OutputParserException
from openai import APIConnectionError, APITimeoutError
from pydantic import ValidationError

from app.core.chat_evaluation import set_chat_scorer
from app.core.evaluation_evidence import EMAIL_DRAFT_PREFIX, EvaluationEvidence, plan_diagnostics
from app.core.judge_config import JUDGE_TIMEOUT_SECONDS, ONLINE_JUDGE_MODELS
from app.core.settings import settings
from app.core.trace_privacy import mask_trace_data
from evaluations.harvest import _cursor_rows
from evaluations.online_evidence import check_task_completion, merge_judgments, read_judgments
from evaluations.scorecard import annotation_questions, load_scorecard
from evaluations.scorecard_judge import judge_turn
from evaluations.voice_scorecard import build_report, fetch_session, publish

logger = logging.getLogger(__name__)
_BEIJING = timezone(timedelta(hours=8))
_PRIVATE_CORE = re.compile(
    r"密码|密钥|验证码|身份证|银行卡|家庭住址|家庭地址|我住在|"
    r"\b(?:password|secret|token|authorization|bearer|api[ _-]?key)\b|https?://|"
    r"<(?:REDACTED|API_KEY|BINARY|PHONE)>|\d{15,}|-?\d{1,3}\.\d{3,}\s*[,，]\s*-?\d{1,3}\.\d{3,}",
    re.IGNORECASE,
)
_PRIVATE_EMAIL_PHRASE = re.compile(r"收件人|邮件正文\s*[为是：:]|正文\s*[为是：:]")
_PRIVATE_MATERIAL = re.compile(
    f"{_PRIVATE_CORE.pattern}|{_PRIVATE_EMAIL_PHRASE.pattern}",
    re.IGNORECASE,
)
_SYSTEM_DRAFT_PREVIEW = re.compile(r"邮件草稿已准备好。\n主题：[^\n]+\n正文：")


def _has_private_material(
    redacted: dict[str, str], evidence: EvaluationEvidence | None = None
) -> bool:
    user = redacted.get("user", "")
    answer = redacted.get("answer", "")
    if _PRIVATE_CORE.search(user) or _PRIVATE_CORE.search(answer):
        return True
    if _PRIVATE_EMAIL_PHRASE.search(user):
        return True
    answer_check = answer
    if evidence is not None and evidence.snapshot().get("context", "").startswith(
        EMAIL_DRAFT_PREFIX
    ):
        # Allow our own draft preview header ("正文：") when the turn has draft evidence
        # and neither user nor body carries real secrets, PII, recipients or coordinates.
        answer_check = _SYSTEM_DRAFT_PREVIEW.sub("", answer, count=1)
    return bool(_PRIVATE_EMAIL_PHRASE.search(answer_check))


_JUDGE_STATUS = "card_judge_status"
_REASONS = {
    "judged": ("已有判定", "请按各题的分数和证据查看，裁判返回不代表整轮评完。"),
    "partial": ("部分判定", "部分题目待评，请核对各题缺失的证据。"),
    "unsupported": ("无可用判定", "缺少可核实的评分依据，请逐项核实。"),
    "disabled": ("裁判未启用", "请核对主配置中的评测开关和裁判模型。"),
    "incomplete": ("问答不完整", "请核实本轮是否被打断、取消或缺少最终回答。"),
    "oversize": ("问答超长", "本轮超过在线裁判长度限制，请人工复核。"),
    "same_family": ("执行模型同源", "避免同源模型自评，请人工复核。"),
    "private": ("隐私保护", "材料未通过隐私检查，本轮不发送给裁判。"),
    "budget": ("当日额度已用完", "请核对当日评测预算，本轮待评。"),
    "changed": ("裁判配置已变更", "已停止本次评分，未采用旧模型的返回结果。"),
    "setup": ("裁判初始化失败", "请检查裁判模型配置和服务可用性。"),
    "invalid": ("裁判输出格式异常", "未采用无效输出，请核实结构化返回。"),
    "timeout": ("裁判超时", "请核对服务延迟或人工复核。"),
    "limited": ("裁判限流", "请检查裁判并发量与服务额度。"),
    "unavailable": ("裁判连接异常", "请检查网络与评测服务的可用性。"),
    "failed": ("裁判请求失败", "请核对模型服务和评测权限。"),
    "lookup": ("历史评分查询失败", "为避免重复调用，本轮暂不送评。"),
}
_TRANSIENT = {"timeout", "limited", "unavailable"}


@dataclass(frozen=True, slots=True)
class _Status:
    reason: str
    attempts: int = 0
    model: str | None = None


def _failure(exc: Exception) -> str:
    status = (
        exc.response.status_code
        if isinstance(exc, httpx.HTTPStatusError)
        else getattr(exc, "status_code", None)
    )
    if isinstance(exc, (TimeoutError, httpx.TimeoutException, APITimeoutError)) or status == 408:
        return "timeout"
    if isinstance(exc, (OutputParserException, ValidationError)):
        return "invalid"
    if status == 429:
        return "limited"
    if isinstance(exc, (ConnectionError, httpx.NetworkError, APIConnectionError)):
        return "unavailable"
    if status in (500, 502, 503, 504):
        return "unavailable"
    return "failed"


def _outcome(marks: dict) -> str:
    if not any(m.get("score") is not None or m.get("status") == "missed" for m in marks.values()):
        return "unsupported"
    return "partial" if any(m.get("status") == "pending" for m in marks.values()) else "judged"


def _record_status(sdk: Any, report: dict, statuses: dict[str, _Status]) -> None:
    # Keep operational diagnostics separate from marks and the card's completion gate.
    for turn in report["turns"]:
        tid = turn["turn_id"]
        if tid not in statuses:
            continue
        state = statuses[tid]
        label, advice = _REASONS[state.reason]
        metadata = {
            "scorecard_digest": turn["config_digest"],
            "judge_reason": state.reason,
            "judge_attempts": state.attempts,
        }
        if state.model in ONLINE_JUDGE_MODELS:
            metadata["judge_model"] = state.model
        key = f"voice-scorecard/{report['project_id']}/{tid}/{_JUDGE_STATUS}"
        sdk.create_score(
            trace_id=tid,
            score_id=str(uuid5(NAMESPACE_URL, key)),
            timestamp=datetime.fromisoformat(turn["timestamp"]),
            name=_JUDGE_STATUS,
            data_type="CATEGORICAL",
            value=label,
            metadata=metadata,
            comment=f"本次裁判尝试 {state.attempts} 次。{advice}",
        )
    sdk.flush()


def configured_project(sdk: Any, config: dict) -> str | None:
    """Only projects deliberately provisioned with the full rubric opt in."""
    projects = sdk.api.projects.get().data
    if len(projects) != 1:
        return None
    expected = annotation_questions(config)
    page = 1
    while True:
        response = sdk.api.score_configs.get(page=page, limit=100)
        if response.meta.page != page:
            raise ValueError("Unexpected annotation page")
        for item in response.data:
            q = expected.get(item.name)
            if (
                q
                and not item.is_archived
                and item.data_type == "NUMERIC"
                and item.min_value == 0
                and item.max_value == q["weight"]
            ):
                expected.pop(item.name)
        if page >= response.meta.total_pages:
            return None if expected else projects[0].id
        page += 1


class VoiceScorer:
    """Judge turns concurrently, then publish one coherent update per conversation."""

    def __init__(self, sdk: Any):
        self.sdk = sdk
        self._today = datetime.now(_BEIJING).date()
        self._calls = 0
        self._active = 0
        self._slots = asyncio.Condition()
        self.closed = False
        self.cases: dict[tuple[str, str], tuple[dict, EvaluationEvidence | None]] = {}
        self._skipped: dict[tuple[str, str], _Status] = {}
        self._supplements: set[tuple[str, str]] = set()
        self._recent: dict[tuple[str, str], None] = {}
        self.queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue(maxsize=256)
        self.project: str | None = None
        self.config = load_scorecard()
        self.since = datetime.now(UTC) - timedelta(minutes=2)

    def notify(
        self,
        session: str,
        trace: str | None,
        *,
        user: str = "",
        answer: str = "",
        evidence: EvaluationEvidence | None = None,
        _supplement: bool = False,
    ) -> None:
        if self.closed or not trace:
            return
        try:
            self.queue.put_nowait((session, trace))
        except asyncio.QueueFull:
            logger.warning("Voice quality backlog full; rescore via session CLI")
            return
        # Playback receipts and cancellation metrics do not revoke a submitted turn.
        key = (session, trace)
        if not user and not answer and evidence is None:
            return
        if not _supplement and (key in self._recent or key in self.cases):
            return
        if not settings.ONLINE_JUDGE_MODEL:
            reason = "disabled"
        elif not user.strip() or not answer.strip():
            reason = "incomplete"
        elif len(user) + len(answer) > 8000:
            reason = "oversize"
        elif evidence and "deepseek" in str(evidence.executor_model).casefold():
            reason = "same_family"
        else:
            try:
                redacted = mask_trace_data(data={"user": user, "answer": answer})
                if not _has_private_material(redacted, evidence):
                    self.cases[key] = (redacted, evidence)
                    self._skipped.pop(key, None)
                    if _supplement:
                        self._supplements.add(key)
                    return
            except Exception as exc:
                logger.warning("Voice case omitted error_type=%s", type(exc).__name__)
            reason = "private"
        self._skipped[key] = _Status(reason)

    async def _judge(
        self,
        cases: dict[str, tuple[dict, EvaluationEvidence | None]],
        *,
        session: str | None = None,
        statuses: dict[str, _Status] | None = None,
    ) -> dict[str, dict]:
        marks = {}

        async def drain() -> None:
            while cases:
                # Claim a turn before yielding. Concurrent batches still share _dispatch's limits.
                trace, (case, evidence) = cases.popitem()
                try:
                    if evidence:
                        if session:
                            evidence.on_late_save(
                                case["user"],
                                partial(
                                    self._memory_saved, session, trace, case["user"], case["answer"]
                                ),
                            )
                        case = {**case, **mask_trace_data(data=evidence.judge_snapshot())}
                    status, result = await self._dispatch(case)
                    if result and case.get("plan"):
                        check_task_completion(result, plan_diagnostics(case["plan"]))
                        status = _Status(_outcome(result), status.attempts, status.model)
                    if result:
                        marks[trace] = result
                except Exception as exc:
                    logger.warning("Voice judge skipped error_type=%s", type(exc).__name__)
                    status = _Status("failed")
                if statuses is not None:
                    statuses[trace] = status

        async with asyncio.TaskGroup() as tasks:
            for _ in range(min(len(cases), settings.ONLINE_JUDGE_MAX_CONCURRENCY)):
                tasks.create_task(drain())
        return marks

    async def _dispatch(self, case: dict) -> tuple[_Status, dict]:
        from app.core.llm import get_model

        original = settings.ONLINE_JUDGE_MODEL
        attempts = 0
        while True:
            async with self._slots:
                await self._slots.wait_for(
                    lambda: self._active < settings.ONLINE_JUDGE_MAX_CONCURRENCY
                )
                policy = settings.ONLINE_JUDGE_POLICY
                name = policy.model
                if name != original:
                    return _Status("changed", attempts, original), {}
                if not name:
                    return _Status("disabled"), {}
                today = datetime.now(_BEIJING).date()
                if today > self._today:
                    self._today, self._calls = today, 0
                if policy.daily_max_calls is not None and self._calls >= policy.daily_max_calls:
                    logger.warning("Daily voice judge limit reached; retaining objective scores")
                    return _Status("budget", attempts, name), {}
                self._active += 1
                self._calls += 1
            try:
                try:
                    model = await asyncio.to_thread(
                        get_model, name, enable_thinking=False, purpose="eval_judge"
                    )
                except Exception as exc:
                    logger.warning("Voice judge setup failed error_type=%s", type(exc).__name__)
                    return _Status("setup", attempts, name), {}
                if settings.ONLINE_JUDGE_MODEL != name:
                    return _Status("changed", attempts, name), {}
                attempts += 1
                async with asyncio.timeout(JUDGE_TIMEOUT_SECONDS):
                    result = await judge_turn(
                        model, case, self.config, judge_model=name, raise_errors=True
                    )
                if settings.ONLINE_JUDGE_MODEL != name:
                    return _Status("changed", attempts, name), {}
                return _Status(_outcome(result), attempts, name), result
            except Exception as exc:
                reason = _failure(exc)
                logger.warning("Voice judge failed reason=%s attempt=%d", reason, attempts)
                if reason not in _TRANSIENT or attempts >= 2:
                    return _Status(reason, attempts, name), {}
            finally:
                async with self._slots:
                    self._active -= 1
                    self._slots.notify_all()
            # Back off outside the slot. Retry under the current budget and concurrency limits.
            await asyncio.sleep(1)

    def _memory_saved(
        self, session: str, trace: str, user: str, answer: str, evidence: EvaluationEvidence
    ) -> None:
        # The callback is one-shot. A new pass fills only unanswered questions.
        if settings.ONLINE_JUDGE_MODEL:
            self.notify(
                session, trace, user=user, answer=answer, evidence=evidence, _supplement=True
            )

    def annotations(self) -> set[str]:
        """Catch human reviews of historical turns, without touching author or comment fields."""
        now = datetime.now(UTC)
        api = self.sdk.api
        traces = {
            score.subject.id
            for score in _cursor_rows(
                api.scores_v3.get_many_v3,
                fields="subject",
                data_type="NUMERIC",
                source="ANNOTATION",
                name=",".join(annotation_questions(self.config)),
                from_timestamp=self.since,
                to_timestamp=now,
            )
            if score.project_id == self.project and score.subject and score.subject.kind == "trace"
        }
        sessions = {
            node.session_id
            for trace in traces
            for node in _cursor_rows(api.observations.get_many, fields="core,basic", trace_id=trace)
            if node.name in {"voice.turn", "chat.turn"}
            and node.project_id == self.project
            and node.trace_id == trace
            and node.session_id
        }
        self.since = now - timedelta(seconds=10)
        return sessions

    def refresh(
        self,
        sid: str,
        expected: set[str],
        judgments: dict | None = None,
        statuses: dict[str, _Status] | None = None,
    ) -> bool:
        if not self.project:
            return False
        snapshot = fetch_session(self.sdk, self.project, sid, config=self.config)
        turns = snapshot["turns"]
        ids = [t["trace_id"] for t in turns]
        # A late export must not replace a previously graded turn with an incomplete one.
        if not turns or not expected.issubset(ids):
            return False
        prior = read_judgments(self.sdk, ids, self.config)
        publishable = {
            tid: state
            for tid, state in (statuses or {}).items()
            if tid in expected and (tid not in prior or tid in (judgments or {}))
        }
        prior = merge_judgments(prior, judgments or {}, expected)
        report = build_report(snapshot, self.config, judgments=prior)
        publish(self.sdk, report)
        if publishable:
            _record_status(self.sdk, report, publishable)
        return True

    async def _batch(self, pending: dict[str, set[str]], poll: bool) -> None:
        self.project = await asyncio.to_thread(configured_project, self.sdk, self.config)
        cases, self.cases = self.cases, {}
        skipped, self._skipped = self._skipped, {}
        supplements, self._supplements = self._supplements, set()
        if not self.project:
            return
        if poll:
            try:
                for sid in await asyncio.to_thread(self.annotations):
                    pending.setdefault(sid, set())
            except Exception as exc:
                logger.warning("Voice review poll failed error_type=%s", type(exc).__name__)

        # One slow or late trace should not hold up unrelated sessions.
        slots = asyncio.Semaphore(3)

        async def update(sid: str, expected: set[str]) -> None:
            statuses = {tid: skipped[sid, tid] for tid in expected if (sid, tid) in skipped}
            batch = {
                tid: cases.pop((sid, tid))
                for tid in expected
                if (sid, tid) in cases
                and ((sid, tid) in supplements or (sid, tid) not in self._recent)
            }
            # Suppress replays after a restart, as well as duplicates during ingestion lag.
            if batch:
                try:
                    async with slots:
                        saved = await asyncio.to_thread(
                            read_judgments, self.sdk, list(batch), self.config
                        )
                    for tid in saved:
                        if (sid, tid) not in supplements:
                            batch.pop(tid, None)
                except Exception as exc:
                    logger.warning("Voice score lookup failed error_type=%s", type(exc).__name__)
                    statuses.update(dict.fromkeys(batch, _Status("lookup")))
                    batch.clear()
            marks = await self._judge(batch, session=sid, statuses=statuses) if batch else {}
            for delay in (0, 4, 10):
                if delay:
                    await asyncio.sleep(delay)
                async with slots:
                    try:
                        if await asyncio.to_thread(self.refresh, sid, expected, marks, statuses):
                            for tid, state in statuses.items():
                                if state.attempts:
                                    self._recent[sid, tid] = None
                                    if len(self._recent) > self.queue.maxsize:
                                        self._recent.pop(next(iter(self._recent)))
                            return
                    except ValueError:
                        logger.warning("Voice score conflict; manual reconciliation required")
                        return
                    except Exception as exc:
                        logger.warning(
                            "Voice score update failed error_type=%s", type(exc).__name__
                        )
            logger.warning("Voice score update deferred; retry by session CLI")

        async with asyncio.TaskGroup() as tasks:
            for sid, expected in pending.items():
                tasks.create_task(update(sid, expected))

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        next_poll = loop.time() + 60
        while True:
            pending: dict[str, set[str]] = {}
            try:
                try:
                    sid, trace = await asyncio.wait_for(
                        self.queue.get(), max(0.1, next_poll - loop.time())
                    )
                except TimeoutError:
                    pass
                else:
                    pending[sid] = {trace}
                    await asyncio.sleep(6)
                    while not self.queue.empty():
                        sid, trace = self.queue.get_nowait()
                        pending.setdefault(sid, set()).add(trace)
                poll = loop.time() >= next_poll
                if poll:
                    next_poll = loop.time() + 60
                await self._batch(pending, poll)
            except Exception as exc:
                logger.warning("Voice score worker unavailable error_type=%s", type(exc).__name__)
                await asyncio.sleep(5)


@asynccontextmanager
async def scoring_lifespan(sdk: Any) -> AsyncIterator[VoiceScorer | None]:
    if sdk is None:
        yield None
        return
    scorer = VoiceScorer(sdk)
    set_chat_scorer(scorer)
    worker = asyncio.create_task(scorer.run(), name="voice-scorecards")
    try:
        yield scorer
    finally:
        set_chat_scorer(None)
        scorer.closed = True
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        scorer.cases.clear()
