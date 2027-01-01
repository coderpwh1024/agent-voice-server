"""Concurrent audio, agent execution and playback for one mobile connection."""

import asyncio
import contextlib
import logging
import re
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from fastapi import WebSocket, WebSocketDisconnect
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import ValidationError

from app.core.agent_ids import uses_streaming_chat
from app.core.evaluation_evidence import EvaluationEvidence, capture_evidence
from app.core.observability import (
    langfuse_observation,
    new_langfuse_trace_id,
    record_langfuse_event,
    record_online_score,
    score_voice_friendliness,
)
from app.core.settings import Settings
from app.repositories.voice import VoiceRepository
from app.schemas import StreamInput
from app.schemas.location import DeviceLocation
from app.schemas.voice import (
    ZERO_UUID,
    ApprovalInput,
    AudioMetrics,
    AudioSegment,
    CancelResponse,
    CloseSession,
    CommitInput,
    Configure,
    LocationResult,
    LocationUpdate,
    MemoryConfirmationInput,
    Ping,
    PlaybackFinished,
    PlaybackProgress,
    SpeechHint,
    TextInput,
    VoiceInputDecision,
    VoiceSession,
    VoiceTranscriptReview,
    VoiceTurn,
    client_event_adapter,
    decode_audio,
    encode_audio,
)
from app.services.agent_runner import graph_events, thread_guard
from app.services.execution import voice_commit_scope
from app.services.location import lazy_device_location_scope
from app.services.messages import messages_from_checkpoint
from app.services.voice.input_filter import (
    AudioActivity,
    assess_voice_input,
    is_non_actionable_voice_text,
    join_transcripts,
)
from app.services.voice.prompts import voice_prompts
from app.services.voice.providers.alibaba_realtime import AlibabaRealtime
from app.services.voice.providers.errors import SpeechProviderError
from app.services.voice.speech_output import SpeechText
from app.services.voice.wake_word import WakeMatch, match_wake_prefix

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from evaluations.voice_sync import VoiceScorer

type VoiceInputSource = Literal["ws_text", "ws_asr", "ws_approval", "ws_memory_confirmation"]

_SHORT_LATIN_ACK_RE = re.compile(r"^(?:yes|yeah|yep|ok|okay|sure|no|nope)$")
_FILLER_DELAY = 1.2
_EMAIL_FILLER_DELAY = 2.2
_PLAYBACK_ACK_GRACE_SECONDS = 5.0
_PLAYBACK_UNACKED_GRACE_SECONDS = 8.0
_CHAT_FILLER_DELAY = 2.2
_CONTINUATION_SECONDS = 0.12
_MAX_CONTINUATION_SECONDS = 2.5
_SLOW_STEPS = frozenset(
    {
        "map.lookup",
        "video.skill",
        "video.parameters",
        "image.intent",
        "memory.archive",
    }
)


@dataclass(slots=True)
class _PendingSpeech:
    input_id: str
    text: str
    trace_id: str | None
    stopped_at: float | None
    completed_at: float
    deadline: float


def _media_key(event: dict[str, Any]) -> tuple[str, int] | None:
    event_type = event.get("type")
    if event_type not in ("image.task", "video.task"):
        return None
    kind = "image" if event_type == "image.task" else "video"
    if not isinstance(task := event.get(kind), dict):
        return None
    record_id = task.get("id" if kind == "image" else "record_id")
    if type(record_id) is int and 0 < record_id < 2**63:
        return kind, record_id
    return None


class VoiceConnection:
    def __init__(
        self,
        websocket: WebSocket,
        session: VoiceSession,
        repo: VoiceRepository,
        agent: Any,
        provider: AlibabaRealtime,
        settings: Settings,
        expires_at: int | None = None,
        authenticated_user_id: str | None = None,
        scorer: "VoiceScorer | None" = None,
    ):
        self.scorer = scorer
        self.task: asyncio.Task | None = None
        self.ws = websocket
        self.session = session
        self.repo = repo
        self.agent = agent
        self.provider = provider
        self.settings = settings
        self.expires_at = expires_at
        self.authenticated_user_id = authenticated_user_id
        self.connection_id = str(uuid4())
        self.closed = asyncio.Event()
        self.outgoing: asyncio.PriorityQueue = asyncio.PriorityQueue(settings.VOICE_QUEUE_SIZE)
        self.audio_in: asyncio.Queue[bytes | None] = asyncio.Queue(settings.VOICE_QUEUE_SIZE)
        self.inputs: asyncio.Queue[tuple[VoiceTurn, dict | None, VoiceInputSource]] = asyncio.Queue(
            2
        )
        self.sequence = 0
        self.audio_sequence = 0
        self.input_sequence = -1
        self.input_samples = 0
        self.audio_activity = AudioActivity(settings.VOICE_INPUT_RMS_DBFS)
        self.speech_boundaries: OrderedDict[str, tuple[int | None, int | None]] = OrderedDict()
        self.speech_stopped_at: OrderedDict[str, float] = OrderedDict()
        self.pending_speech: _PendingSpeech | None = None
        self.speech_changed = asyncio.Event()
        self.review_continuations: set[str] = set()
        self.started = time.monotonic()
        self.activity = self.started
        self.seen: OrderedDict[str, None] = OrderedDict()
        self.turns: dict[str, VoiceTurn] = {}
        self.turn_traces: dict[str, str] = {}
        self.traced_turns: set[str] = set()
        self.pending_cancellations: dict[str, tuple[float, int, str]] = {}
        self.timings: dict[str, dict[str, float]] = {}
        self.invalid: set[str] = set()
        self.current: VoiceTurn | None = None
        self.announcement: VoiceTurn | None = None
        self.announce_task: asyncio.Task | None = None
        self.agent_task: asyncio.Task | None = None
        self.tts_task: asyncio.Task | None = None
        self.committing = asyncio.Event()
        self.ready = False
        self.submitting = 0
        self.media_responses: dict[tuple[str, int], str] = {}
        self.deferred_notices: deque[str] = deque(maxlen=4)
        self.filler_response_id: str | None = None
        self.filler_played_responses: set[str] = set()
        self.awaiting_post_tool_answer: set[str] = set()
        self.answer_segment_min_index: dict[str, int] = {}
        self.preface_reclassified: set[str] = set()
        self.preface_text_len: dict[str, int] = {}
        self.prompts = voice_prompts(session.language)
        self.has_language_turn = False
        self.completed_text_responses: set[str] = set()
        self.manual_recording = False
        self.turn_cancelled: dict[str, asyncio.Event] = {}
        self.cleanup_tasks: set[asyncio.Task[Any]] = set()
        self.pending: dict[str, Any] = {}
        self.speech_hint_task: asyncio.Task | None = None
        self.close_reason = "disconnected"
        self.wake_transcript_pending = session.activation == "wake_word"
        self.wake_prefix_pending = ""
        self.wake_greeting_response_id: str | None = None
        self.wake_confirmation_started = self.started
        self.location_requests: dict[str, asyncio.Future[DeviceLocation | None]] = {}
        self.turn_locations: dict[str, DeviceLocation] = {}
        self.latest_location: DeviceLocation | None = None
        self.location_status: str | None = None

    def remember(self, event_id: str) -> bool:
        if event_id in self.seen:
            return False
        self.seen[event_id] = None
        if len(self.seen) > 2048:
            self.seen.popitem(last=False)
        return True

    async def emit(self, event_type: str, *, urgent: bool = False, **data: Any) -> None:
        if self.closed.is_set():
            return
        self.sequence += 1
        event = {
            "type": event_type,
            "event_id": str(uuid4()),
            "sequence": self.sequence,
            "session_id": self.session.session_id,
            "connection_id": self.connection_id,
            **data,
        }
        await self.outgoing.put((0 if urgent else 10, self.sequence, event))

    def _user_speaking(self) -> bool:
        return bool(
            self.speech_boundaries
            or self.pending_speech
            or self.manual_recording
            or (self.speech_hint_task and not self.speech_hint_task.done())
        )

    def _busy(self) -> bool:
        turn = self.current
        ann = self.announcement
        return bool(
            self._user_speaking()
            or self.submitting
            or self.pending
            or self.wake_transcript_pending
            or not self.inputs.empty()
            or (self.agent_task and not self.agent_task.done())
            or (self.tts_task and not self.tts_task.done())
            or (self.announce_task and not self.announce_task.done())
            or (
                ann
                and not ann.interrupted
                and (
                    ann.status in {"queued", "running"}
                    or any(s.samples > s.played_samples for s in ann.segments)
                )
            )
            or (
                turn
                and not turn.interrupted
                and (
                    turn.status in {"queued", "running"}
                    or any(s.samples > s.played_samples for s in turn.segments)
                )
            )
        )

    async def notify_media(self, event: dict[str, Any]) -> None:
        """Publish an already user- and thread-scoped result without taking over a turn."""
        key = _media_key(event)
        if (
            not key
            or not self.ready
            or self.closed.is_set()
            or self.session.input_mode == "transcription"
            or self.session.expires_at <= datetime.now(UTC)
            or (self.expires_at and self.expires_at <= time.time())
        ):
            return
        kind, record_id = key
        task = event[kind]
        status = task.get("status")
        if status == "SUCCEEDED" and kind == "video" and task.get("storage_status") != "STORED":
            return
        if status not in {"SUCCEEDED", "FAILED", "CANCELED", "SUBMISSION_UNKNOWN", "UNKNOWN"}:
            return
        if not self.remember(f"media:{kind}:{record_id}:{status}"):
            return
        text = self.prompts[status].format(id=record_id, kind=self.prompts[kind])
        await self.emit(
            "agent.custom",
            response_id=self.media_responses.pop(key, None) or str(uuid4()),
            data=event,
        )
        if self.closed.is_set():
            return
        if self._busy():
            self.deferred_notices.append(text)
            return
        # Keep background announcements isolated from self.current so they never race with
        # foreground turns or pollute voice.barge_in metrics when interrupted.
        turn = VoiceTurn(
            session_id=self.session.session_id,
            thread_id=self.session.thread_id,
            input_id="",
            input_text="",
            status="running",
            audio_status="running",
            execution_status="completed",
        )
        self.announcement = turn
        self.announce_task = asyncio.create_task(self._announce(turn, text))
        self._detach_cleanup_task(self.announce_task)

    async def _announce(self, turn: VoiceTurn, text: str) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue(2)
        queue.put_nowait(text)
        queue.put_nowait(None)
        try:
            await self.emit("response.started", response_id=turn.response_id, turn_id=turn.turn_id)
            await self.speak(turn, queue)
            if not turn.interrupted:
                turn.status = "failed" if turn.audio_status == "failed" else "completed"
        finally:
            if self.announce_task is asyncio.current_task():
                self.announce_task = None
            await self._emit_done(turn)

    def _playback_turn(self, response_id: str) -> VoiceTurn | None:
        if self.current and self.current.response_id == response_id:
            return self.current
        if self.announcement and self.announcement.response_id == response_id:
            return self.announcement
        return self.turns.get(response_id)

    @property
    def filler_text(self) -> str:
        return self.prompts["filler"]

    @property
    def wake_greeting(self) -> str:
        greeting = self.settings.VOICE_WAKE_GREETING
        if greeting == Settings.model_fields["VOICE_WAKE_GREETING"].default:
            return self.prompts["greeting"]
        return greeting

    def _play_filler(self, turn: VoiceTurn, queue: asyncio.Queue[Any]) -> None:
        if (
            not self.closed.is_set()
            and not turn.interrupted
            and not turn.generated_text
            and not self._user_speaking()
            and turn.response_id not in self.filler_played_responses
            and self.filler_response_id != turn.response_id
            and self.tts_task
            and not self.tts_task.done()
            and queue.empty()
        ):
            self.filler_response_id = turn.response_id
            self.filler_played_responses.add(turn.response_id)
            queue.put_nowait(self.filler_text)
            if not queue.full():
                queue.put_nowait(SpeechText.RESET_OPENING)

    def _is_answer_segment(self, response_id: str, segment: AudioSegment) -> bool:
        return (
            bool(segment.text)
            and response_id not in self.awaiting_post_tool_answer
            and segment.index >= self.answer_segment_min_index.get(response_id, 1)
        )

    def _reclassify_pre_tool_preface(self, turn: VoiceTurn, text_queue: asyncio.Queue[Any]) -> None:
        """Demote model-leaked pre-tool chatter so formal latency measures post-tool answer only."""
        response_id = turn.response_id
        current_len = len(turn.generated_text)
        if current_len <= self.preface_text_len.get(response_id, 0):
            return
        self.preface_text_len[response_id] = current_len
        self.awaiting_post_tool_answer.add(response_id)
        timing = self.timings.get(response_id)
        if timing:
            for key in (
                "answer_first_text",
                "answer_first_audio",
                "answer_audio_sent",
                "answer_playback_ack",
            ):
                timing.pop(key, None)

        def _finish_preface() -> None:
            self.answer_segment_min_index[response_id] = max(
                self.answer_segment_min_index.get(response_id, 1), len(turn.segments) + 1
            )
            self.awaiting_post_tool_answer.discard(response_id)

        try:
            text_queue.put_nowait(_finish_preface)
        except asyncio.QueueFull:
            _finish_preface()
        if response_id not in self.preface_reclassified:
            self.preface_reclassified.add(response_id)
            trace_id = self.turn_traces.get(response_id)
            if (
                trace_id
                and self.settings.LANGFUSE_TRACE_VOICE
                and timing
                and "first_audio_sent" in timing
            ):
                record_online_score("turn_filler_used", 1, trace_id=trace_id)

    async def emit_audio(self, pcm: bytes, turn: VoiceTurn, segment: AudioSegment) -> None:
        is_answer = self._is_answer_segment(turn.response_id, segment)
        for offset in range(0, len(pcm), 4096):
            if turn.response_id in self.invalid or self.closed.is_set():
                return
            self.mark_timing(turn.response_id, "first_audio")
            if is_answer:
                self.mark_timing(turn.response_id, "answer_first_audio")
            part = pcm[offset : offset + 4096]
            self.audio_sequence += 1
            self.sequence += 1
            frame = encode_audio(
                part,
                self.connection_id,
                turn.response_id,
                segment.index,
                self.audio_sequence,
            )
            await self.outgoing.put((10, self.sequence, (turn.response_id, frame, segment)))
            segment.samples += len(part) // 2
            self.activity = time.monotonic()

    async def sender(self) -> None:
        while True:
            _, _, item = await self.outgoing.get()
            async with asyncio.timeout(5):
                if isinstance(item, tuple):
                    response_id, frame, segment = item
                    if response_id not in self.invalid:
                        await self.ws.send_bytes(frame)
                        self._mark_delivery(
                            response_id,
                            "first_audio_sent",
                            answer=self._is_answer_segment(response_id, segment),
                        )
                else:
                    if item.get("response_id") in self.invalid and item["type"] in {
                        "text.delta",
                        "audio.segment.started",
                        "audio.segment.done",
                        "response.started",
                    }:
                        continue
                    if item["type"] == "response.done":
                        item["latency_ms"] = self.latency_ms(item["response_id"])
                        logger.info(
                            "Voice response timing response_id=%s latency_ms=%s",
                            item["response_id"],
                            item["latency_ms"],
                        )
                    await self.ws.send_json(item)
                    if item["type"] == "response.cancelled":
                        self._record_cancellation(item["response_id"], item["reason"])

    def mark_timing(self, response_id: str, stage: str) -> None:
        self.timings.setdefault(response_id, {}).setdefault(stage, time.monotonic())

    def _mark_delivery(self, response_id: str, stage: str, *, answer: bool) -> None:
        # The sender and the phone can both finish after the turn span has closed.
        timing = self.timings.get(response_id, {})
        first = stage not in timing
        answer_stage = stage.replace("first_", "answer_")
        first_answer = answer and answer_stage not in timing
        if not first and not first_answer:
            return
        self.mark_timing(response_id, stage)
        if first_answer:
            self.mark_timing(response_id, answer_stage)
        trace_id = self.turn_traces.get(response_id)
        if trace_id and self.settings.LANGFUSE_TRACE_VOICE:
            latencies = self.latency_ms(response_id)
            if first and stage == "first_audio_sent" and "e2e_first_audio_ms" in latencies:
                record_online_score(
                    "turn_e2e_ttfa_ms", latencies["e2e_first_audio_ms"], trace_id=trace_id
                )
                record_online_score("turn_filler_used", int(not answer), trace_id=trace_id)
            elif first and stage == "first_playback_ack" and "first_playback_ack_ms" in latencies:
                record_online_score(
                    "first_playback_ack_ms", latencies["first_playback_ack_ms"], trace_id=trace_id
                )
            if first_answer and stage == "first_audio_sent" and "answer_ttfa_ms" in latencies:
                record_online_score(
                    "turn_answer_ttfa_ms", latencies["answer_ttfa_ms"], trace_id=trace_id
                )
            if (
                first_answer
                and stage == "first_playback_ack"
                and "answer_playback_ack_ms" in latencies
            ):
                record_online_score(
                    "answer_playback_ack_ms", latencies["answer_playback_ack_ms"], trace_id=trace_id
                )
                if self.scorer:
                    self.scorer.notify(self.session.thread_id, trace_id)

    def latency_ms(self, response_id: str) -> dict[str, int]:
        timings = self.timings.get(response_id, {})
        accepted = timings.get("accepted")
        if accepted is None:
            return {}
        result = {
            f"{stage}_ms": round((value - accepted) * 1000)
            for stage, value in timings.items()
            if stage
            not in {
                "accepted",
                "speech_stopped",
                "asr_completed",
                "answer_first_text",
                "answer_first_audio",
            }
        }
        if (
            self.filler_response_id != response_id
            and "answer_first_text" in timings
            and timings.get("answer_first_audio", 0) >= timings["answer_first_text"]
        ):
            result["text_to_audio_ms"] = round(
                (timings["answer_first_audio"] - timings["answer_first_text"]) * 1000
            )
        elif (
            "first_text" in timings
            and timings.get("first_audio", 0) >= timings["first_text"]
            and self.filler_response_id != response_id
            and response_id not in self.preface_reclassified
        ):
            result["text_to_audio_ms"] = round(
                (timings["first_audio"] - timings["first_text"]) * 1000
            )
        start = timings.get("speech_stopped", timings.get("asr_completed", accepted))
        if "asr_completed" in timings and "speech_stopped" in timings:
            result["asr_endpoint_ms"] = max(0, round((timings["asr_completed"] - start) * 1000))
        if "first_audio_sent" in timings:
            result["e2e_first_audio_ms"] = max(
                0, round((timings["first_audio_sent"] - start) * 1000)
            )
        if "answer_audio_sent" in timings:
            result["answer_ttfa_ms"] = max(0, round((timings["answer_audio_sent"] - start) * 1000))
        return result

    def _has_unplayed_audio(self, turn: VoiceTurn, *, now: float | None = None) -> bool:
        if not any(s.played_samples < s.samples for s in turn.segments):
            return False
        if turn.status in {"queued", "running"}:
            return True
        timing = self.timings.get(turn.response_id)
        if not timing:
            return True
        acked_anchor = timing.get("answer_playback_ack") or timing.get("first_playback_ack")
        sent_anchor = timing.get("answer_audio_sent") or timing.get("first_audio_sent")
        anchor = acked_anchor if acked_anchor is not None else sent_anchor
        if anchor is None:
            return True
        grace = (
            _PLAYBACK_ACK_GRACE_SECONDS
            if acked_anchor is not None
            else _PLAYBACK_UNACKED_GRACE_SECONDS
        )
        total_seconds = sum(s.samples for s in turn.segments) / 24000.0
        elapsed = (now if now is not None else time.monotonic()) - anchor
        return elapsed <= total_seconds + grace

    async def cancel_response(self, response_id: str | None, reason: str) -> None:
        if not response_id or response_id in self.invalid:
            return
        turn = self._playback_turn(response_id)
        if turn is None:
            return
        if turn.status not in {"queued", "running"} and not self._has_unplayed_audio(turn):
            for segment in turn.segments:
                segment.played_samples = segment.samples
            return
        is_announcement = self.announcement is turn and response_id not in self.turns
        phase = "during_generation" if turn.status in {"queued", "running"} else "during_playback"
        if not is_announcement:
            self.pending_cancellations[response_id] = (
                time.monotonic(),
                sum(max(0, s.samples - s.played_samples) for s in turn.segments),
                phase,
            )
        self.invalid.add(response_id)
        if turn.status == "queued":
            turn.execution_status = "cancelled"
            self.turn_locations.pop(response_id, None)
            if request := self.location_requests.pop(response_id, None):
                request.cancel()
        turn.interrupted = True
        turn.status = "cancelled"
        turn.audio_status = "cancelled"
        if cancelled := self.turn_cancelled.get(response_id):
            cancelled.set()
        if self.announcement is turn:
            if self.announce_task and not self.announce_task.done():
                self.announce_task.cancel()
        if self.current is turn:
            if self.tts_task and not self.tts_task.done():
                self.tts_task.cancel()
            if (
                uses_streaming_chat(self.session.agent_id)
                and self.agent_task
                and not self.agent_task.done()
                and not self.committing.is_set()
            ):
                self.agent_task.cancel()
        await self.emit(
            "response.cancelled",
            urgent=True,
            response_id=response_id,
            reason=reason,
            execution_status=turn.execution_status,
        )
        if response_id in self.turns:
            await self.repo.save_turn(turn)

    def _record_cancellation(self, response_id: str, reason: str) -> None:
        pending = self.pending_cancellations.pop(response_id, None)
        if pending is None:
            return
        started, unplayed_samples, phase = pending
        cutoff_ms = max(0, round((time.monotonic() - started) * 1000))
        overrun_ms = round(unplayed_samples / 24000 * 1000)
        record_langfuse_event(
            "voice.barge_in",
            enabled=self.settings.LANGFUSE_TRACE_VOICE,
            trace_id=self.turn_traces.get(response_id),
            user_id=self.session.user_id,
            session_id=self.session.thread_id,
            tags=[
                "channel:voice",
                "voice:barge_in",
                f"barge_in:{reason}",
                f"barge_in_phase:{phase}",
            ],
            output={
                "reason": reason,
                "barge_in_phase": phase,
                "cutoff_ms": cutoff_ms,
                "overrun_ms": overrun_ms,
                "unplayed_samples": unplayed_samples,
            },
            metadata={"barge_in_phase": phase},
            level="WARNING",
            scores={
                "barge_in_cutoff_ms": cutoff_ms,
                "barge_in_overrun_ms": overrun_ms,
                "user_interrupted": True,
            },
        )
        if self.scorer and self.settings.LANGFUSE_TRACE_VOICE and response_id in self.traced_turns:
            self.scorer.notify(self.session.thread_id, self.turn_traces.get(response_id))

    async def submit(
        self,
        text: str,
        input_id: str,
        resume: dict | None = None,
        *,
        source: VoiceInputSource = "ws_text",
        confirmation: dict | None = None,
        wake_greeting: bool = False,
        device_location: DeviceLocation | None = None,
        trace_id: str | None = None,
        speech_stopped_at: float | None = None,
        asr_completed_at: float | None = None,
    ) -> None:
        if self.session.input_mode == "transcription":
            await self.emit("error", code="transcription_only", recoverable=True)
            return
        if self.pending and resume is None:
            await self.emit("error", code="approval_required", recoverable=True)
            return
        if not text.strip() and not wake_greeting:
            return
        if len(text) > 6000:
            await self.emit("error", code="input_too_long", recoverable=True)
            return
        if await self.repo.has_input(self.session.session_id, input_id):
            await self.emit("input.accepted", input_id=input_id, duplicate=True)
            return
        if self.inputs.full() or len(self.turns) >= 500:
            await self.emit("error", code="input_queue_full", recoverable=True)
            return
        if source != "ws_asr" and self.pending_speech:
            self.pending_speech = None
            self.speech_changed.set()
        turn = VoiceTurn(
            session_id=self.session.session_id,
            thread_id=self.session.thread_id,
            input_id=input_id,
            input_text=text.strip(),
        )
        self.mark_timing(turn.response_id, "accepted")
        if asr_completed_at is not None:
            self.timings[turn.response_id]["asr_completed"] = asr_completed_at
            if speech_stopped_at is not None:
                self.timings[turn.response_id]["speech_stopped"] = speech_stopped_at
        if self.settings.LANGFUSE_TRACE_VOICE:
            self.turn_traces[turn.response_id] = trace_id or new_langfuse_trace_id()
        self.submitting += 1
        try:
            if self.announcement:
                await self.cancel_response(self.announcement.response_id, "new_input")
            await self.cancel_response(
                self.current.response_id if self.current else None, "new_input"
            )
            await self.repo.save_turn(turn)
        finally:
            self.submitting -= 1
        self.turns[turn.response_id] = turn
        if device_location is not None and device_location.is_fresh():
            self.turn_locations[turn.response_id] = device_location
        if wake_greeting:
            self.wake_greeting_response_id = turn.response_id
        self.inputs.put_nowait(
            (turn, {"memory_confirmation": confirmation} if confirmation else resume, source)
        )
        self.activity = time.monotonic()
        await self.emit(
            "input.accepted",
            input_id=input_id,
            turn_id=turn.turn_id,
            response_id=turn.response_id,
            duplicate=False,
        )

    async def _resolve_location(self, turn: VoiceTurn) -> DeviceLocation | None:
        if self.closed.is_set() or turn.interrupted:
            return None
        location = self.turn_locations.pop(turn.response_id, None) or self.latest_location
        if location is not None and location.is_fresh():
            return location
        if self.location_status in {"denied", "unavailable"}:
            return None
        request: asyncio.Future[DeviceLocation | None] = asyncio.get_running_loop().create_future()
        self.location_requests[turn.response_id] = request
        try:
            async with asyncio.timeout(self.settings.VOICE_LOCATION_TIMEOUT_SECONDS):
                await self.emit(
                    "location.request", request_id=turn.response_id, input_id=turn.input_id
                )
                return await request
        except TimeoutError:
            logger.info("Device location request timed out response_id=%s", turn.response_id)
            return None
        finally:
            self.location_requests.pop(turn.response_id, None)

    async def restore_approvals(self) -> None:
        state = await self.agent.aget_state(
            RunnableConfig(configurable={"thread_id": self.session.thread_id})
        )
        self.pending = {
            item.id: item.value for task in state.tasks for item in getattr(task, "interrupts", ())
        }
        for interrupt_id, value in self.pending.items():
            await self.emit("approval.required", interrupt_id=interrupt_id, value=value)

    async def receiver(self) -> None:
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                if self.session.input_mode == "text":
                    await self.emit("error", code="audio_input_disabled", recoverable=True)
                    continue
                kind, connection, response, segment, seq, pcm = decode_audio(message["bytes"])
                if (
                    kind != 1
                    or connection != self.connection_id
                    or response != str(ZERO_UUID)
                    or segment != 0
                    or seq != self.input_sequence + 1
                ):
                    raise ValueError("Invalid input audio sequence or connection")
                self.input_sequence = seq
                self.input_samples += len(pcm) // 2
                if self.session.turn_detection == "manual":
                    self.manual_recording = True
                pre_roll = (
                    self.session.pre_roll_samples if self.session.activation == "wake_word" else 0
                )
                if self.input_samples > pre_roll + (time.monotonic() - self.started + 3) * 16000:
                    raise ValueError("Audio must be paced in realtime")
                async with asyncio.timeout(2):
                    await self.audio_in.put(pcm)
                continue
            text = message.get("text", "")
            if len(text.encode()) > 16384:
                raise ValueError("Control event is too large")
            try:
                event = client_event_adapter.validate_json(text)
            except ValidationError:
                await self.emit("error", code="invalid_event", recoverable=True)
                continue
            if not self.remember(event.event_id):
                await self.emit("event.ack", client_event_id=event.event_id, duplicate=True)
                continue
            match event:
                case LocationResult():
                    pending_location = self.location_requests.get(event.request_id)
                    if pending_location is None or pending_location.done():
                        await self.emit("error", code="stale_location_request", recoverable=True)
                    else:
                        pending_location.set_result(event.device_location)
                case LocationUpdate():
                    self.latest_location = (
                        event.device_location
                        if event.device_location is not None and event.device_location.is_fresh()
                        else None
                    )
                    self.location_status = event.status
                    if event.status != "ok":
                        self.turn_locations.clear()
                    for pending_location in self.location_requests.values():
                        if not pending_location.done():
                            pending_location.set_result(self.latest_location)
                case TextInput():
                    await self.submit(
                        event.text, event.event_id, device_location=event.device_location
                    )
                case CommitInput():
                    if self.session.input_mode == "text":
                        await self.emit("error", code="audio_input_disabled", recoverable=True)
                    elif self.session.turn_detection != "manual":
                        await self.emit(
                            "error", code="commit_requires_manual_mode", recoverable=True
                        )
                    else:
                        async with asyncio.timeout(2):
                            await self.audio_in.put(None)
                case CancelResponse():
                    await self.cancel_response(str(event.response_id), "client")
                case SpeechHint():
                    if self.session.input_mode != "conversation":
                        continue
                    if self.speech_hint_task:
                        self.speech_hint_task.cancel()
                    self.speech_hint_task = asyncio.create_task(self.resume_after_hint())
                case AudioMetrics():
                    quality = self.session.audio_quality
                    quality.reports += 1
                    quality.frames += event.frames
                    quality.clipped_samples += event.clipped_samples
                    quality.rms_dbfs_sum += event.rms_dbfs
                    quality.peak_dbfs = max(quality.peak_dbfs, event.peak_dbfs)
                    quality.aec_enabled = quality.aec_enabled or event.aec_enabled
                    quality.noise_suppression_enabled = (
                        quality.noise_suppression_enabled or event.noise_suppression_enabled
                    )
                case PlaybackProgress():
                    turn = self._playback_turn(str(event.response_id))
                    if turn and event.segment_index <= len(turn.segments):
                        segment = turn.segments[event.segment_index - 1]
                        if segment.played_samples <= event.played_samples <= segment.samples:
                            if event.played_samples > 0:
                                self._mark_delivery(
                                    turn.response_id,
                                    "first_playback_ack",
                                    answer=self._is_answer_segment(turn.response_id, segment),
                                )
                            segment.played_samples = event.played_samples
                            if (
                                segment.complete
                                and segment.samples == segment.played_samples
                                and turn.response_id in self.turns
                            ):
                                await self.repo.save_turn(turn)
                case PlaybackFinished():
                    turn = self._playback_turn(str(event.response_id))
                    if (
                        turn
                        and turn.status == "completed"
                        and all(s.complete for s in turn.segments)
                    ):
                        if any(segment.samples for segment in turn.segments):
                            self._mark_delivery(
                                turn.response_id,
                                "first_playback_ack",
                                answer=any(
                                    s.samples and self._is_answer_segment(turn.response_id, s)
                                    for s in turn.segments
                                ),
                            )
                        for segment in turn.segments:
                            segment.played_samples = segment.samples
                        if turn.response_id in self.turns:
                            await self.repo.save_turn(turn)
                case ApprovalInput():
                    if event.interrupt_id not in self.pending:
                        await self.emit("error", code="stale_approval", recoverable=True)
                    else:
                        await self.submit(
                            "[用户提交业务确认]",
                            event.event_id,
                            {event.interrupt_id: event.value},
                            source="ws_approval",
                        )
                        self.pending.pop(event.interrupt_id, None)
                case MemoryConfirmationInput():
                    await self.submit(
                        "确认记忆操作" if event.approved else "取消记忆操作",
                        event.event_id,
                        source="ws_memory_confirmation",
                        confirmation={
                            "confirmation_id": event.confirmation_id,
                            "approved": event.approved,
                        },
                    )
                case Ping():
                    await self.emit("pong", client_event_id=event.event_id)
                case CloseSession():
                    self.close_reason = "client_closed"
                    return
                case Configure():
                    await self.emit("error", code="already_configured", recoverable=True)

    async def resume_after_hint(self) -> None:
        response_id = self.current.response_id if self.current else None
        await asyncio.sleep(0.8)
        if response_id and response_id not in self.invalid:
            await self.emit("playback.resume", response_id=response_id)

    async def upload(self, asr: Any) -> None:
        while True:
            pcm = await self.audio_in.get()
            if pcm is None:
                await self.provider.commit_audio(asr)
            else:
                self.audio_activity.append(pcm)
                await self.provider.append_audio(asr, pcm)

    def take_speech_bounds(self, item_id: str, event: dict[str, Any]) -> tuple[int, int] | None:
        start, end = self.speech_boundaries.pop(item_id, (None, None))
        start = event.get("audio_start_ms", start)
        end = event.get("audio_end_ms", end)
        if type(start) is int and type(end) is int and 0 <= start <= end:
            return start, end
        return None

    def quiet_wake_match(self, text: str, bounds: tuple[int, int] | None) -> WakeMatch | None:
        if not self.wake_transcript_pending or bounds is None:
            return None
        match = match_wake_prefix(self.wake_prefix_pending + text, self.session.wake_word or "")
        if match is None or (not match.complete and match.command):
            return None
        # The local keyword detector and an exact ASR prefix provide two checks.
        # A quiet wake can open the conversation while its command still needs review.
        floor = max(-90.0, self.settings.VOICE_INPUT_RMS_DBFS - 12.0)
        evidence = self.audio_activity.evidence(*bounds, rms_dbfs=floor)
        if (
            evidence.duration_ms >= self.settings.VOICE_INPUT_MIN_SPEECH_MS
            and evidence.active_ms is not None
            and evidence.active_ms >= self.settings.VOICE_INPUT_MIN_ACTIVE_MS
        ):
            return match
        return None

    async def _collect_speech(
        self,
        text: str,
        input_id: str,
        trace_id: str | None,
        stopped: float | None,
        completed: float,
    ) -> None:
        if self.session.turn_detection == "manual" or self.pending:
            await self.submit(
                text,
                input_id,
                source="ws_asr",
                trace_id=trace_id,
                speech_stopped_at=stopped,
                asr_completed_at=completed,
            )
            return
        if first := self.pending_speech:
            text = join_transcripts(first.text, text)
            if len(text) > 6000:
                self.pending_speech = None
                self.speech_changed.set()
                await self.emit("error", code="input_too_long", recoverable=True)
                return
        self.pending_speech = _PendingSpeech(
            first.input_id if first else input_id,
            text,
            first.trace_id if first else trace_id,
            stopped,
            completed,
            first.deadline if first else completed + _MAX_CONTINUATION_SECONDS,
        )
        self.speech_changed.set()
        # Validated speech interrupts playback now, independently of the join window.
        if not first:
            if self.announcement:
                await self.cancel_response(self.announcement.response_id, "new_input")
            if self.current:
                await self.cancel_response(self.current.response_id, "new_input")

    async def _submit_speech(self) -> None:
        """Wait for adjacent VAD segments without blocking ASR or cancelling socket reads."""
        while not self.closed.is_set():
            if self.pending_speech is None:
                await self.speech_changed.wait()
            self.speech_changed.clear()
            pending = self.pending_speech
            if pending is None:
                continue
            deadline = pending.deadline
            if not self.speech_boundaries:
                deadline = min(deadline, pending.completed_at + _CONTINUATION_SECONDS)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.speech_changed.wait(), remaining)
                continue
            self.pending_speech = None
            if self.speech_boundaries:
                # Never execute the first half while its continuation is unresolved.
                self.review_continuations = set(self.speech_boundaries)
                await self.emit(
                    "transcript.review",
                    input_id=pending.input_id,
                    text=pending.text,
                    reason="uncertain_text",
                )
                continue
            await self.submit(
                pending.text,
                pending.input_id,
                source="ws_asr",
                trace_id=pending.trace_id,
                speech_stopped_at=pending.stopped_at,
                asr_completed_at=pending.completed_at,
            )

    async def recognize(self, asr: Any) -> None:
        while True:
            event = await self.provider.receive(asr, timeout=False)
            raw_item_id = event.get("item_id", event.get("event_id", ""))
            item_id = raw_item_id if isinstance(raw_item_id, str) else ""
            if event.get("type") in {
                "input_audio_buffer.speech_started",
                "input_audio_buffer.speech_stopped",
                "conversation.item.input_audio_transcription.completed",
            } and (not item_id or len(item_id) > 200):
                raise SpeechProviderError("Recognition event needs a bounded input ID")
            if (
                event.get("type")
                in {
                    "input_audio_buffer.speech_started",
                    "input_audio_buffer.speech_stopped",
                }
                and f"{self.connection_id}:{item_id}" in self.seen
            ):
                # Some providers repeat VAD boundaries as well as the completed transcript.
                continue
            match event.get("type"):
                case "input_audio_buffer.speech_started":
                    self.speech_boundaries[item_id] = (event.get("audio_start_ms"), None)
                    if len(self.speech_boundaries) > 128:
                        self.speech_boundaries.popitem(last=False)
                    if self.announcement:
                        await self.cancel_response(self.announcement.response_id, "new_input")
                    self.activity = time.monotonic()
                    await self.emit("input.started", input_id=item_id)
                case "input_audio_buffer.speech_stopped":
                    start, _ = self.speech_boundaries.get(item_id, (None, None))
                    self.speech_boundaries[item_id] = (start, event.get("audio_end_ms"))
                    if len(self.speech_boundaries) > 128:
                        self.speech_boundaries.popitem(last=False)
                    self.speech_stopped_at[item_id] = time.monotonic()
                    if len(self.speech_stopped_at) > 128:
                        self.speech_stopped_at.popitem(last=False)
                    await self.emit("input.ended", input_id=item_id)
                case "conversation.item.input_audio_transcription.text":
                    text = event.get("text", "") + event.get("stash", "")
                    await self.emit(
                        "transcript.partial",
                        input_id=item_id,
                        text=(
                            ""
                            if self.session.input_mode != "transcription"
                            and assess_voice_input(
                                text, self.session.language, self.settings
                            ).action
                            != "accept"
                            else text
                        ),
                    )
                case "conversation.item.input_audio_transcription.completed":
                    self.manual_recording = False
                    asr_completed_at = time.monotonic()
                    speech_stopped_at = self.speech_stopped_at.pop(item_id, None)
                    input_id = f"{self.connection_id}:{item_id}"
                    if self.remember(input_id):
                        text = event.get("transcript", "")
                        if len(text) > 6000:
                            self.speech_boundaries.pop(item_id, None)
                            self.pending_speech = None
                            self.speech_changed.set()
                            await self.emit("error", code="input_too_long", recoverable=True)
                            continue
                        if self.session.input_mode == "transcription":
                            record_langfuse_event(
                                "voice.asr",
                                enabled=self.settings.LANGFUSE_TRACE_VOICE,
                                user_id=self.session.user_id,
                                session_id=self.session.thread_id,
                                tags=["channel:voice", "voice:asr", "mode:transcription"],
                                output={"characters": len(text), "action": "transcription"},
                                metadata={
                                    "session_id": self.session.session_id,
                                    "stt_model": self.settings.VOICE_REALTIME_STT_MODEL,
                                    "language": self.session.language,
                                },
                            )
                            await self.emit("transcript.final", input_id=input_id, text=text)
                            continue
                        if (
                            not self.wake_transcript_pending
                            and self.session.activation == "wake_word"
                        ):
                            match = match_wake_prefix(text, self.session.wake_word or "")
                            if match:
                                text = match.command
                        playback_text = (
                            "".join(
                                segment.text or self.filler_text
                                for segment in self.current.segments
                                if segment.played_samples < segment.samples or not segment.complete
                            )
                            if self.current and self.current.response_id not in self.invalid
                            else ""
                        )
                        bounds = self.take_speech_bounds(item_id, event)
                        if self.pending_speech:
                            self.speech_changed.set()
                        evidence = self.audio_activity.evidence(*bounds) if bounds else None
                        decision = assess_voice_input(
                            text,
                            self.session.language,
                            self.settings,
                            evidence=evidence,
                            playback_text=playback_text,
                        )
                        if item_id in self.review_continuations:
                            self.review_continuations.discard(item_id)
                            if decision.action == "accept":
                                decision = VoiceInputDecision(
                                    action="review", reason="uncertain_text"
                                )
                        quiet_wake = (
                            self.quiet_wake_match(text, bounds)
                            if decision.reason == "insufficient_audio"
                            else None
                        )
                        if decision.action != "accept" and quiet_wake is None:
                            if decision.action == "review" and self.pending_speech:
                                text = join_transcripts(self.pending_speech.text, text)
                                self.pending_speech = None
                                if len(text) > 6000:
                                    await self.emit(
                                        "error", code="input_too_long", recoverable=True
                                    )
                                    continue
                            record_langfuse_event(
                                "voice.asr",
                                enabled=self.settings.LANGFUSE_TRACE_VOICE,
                                user_id=self.session.user_id,
                                session_id=self.session.thread_id,
                                tags=[
                                    "channel:voice",
                                    "voice:asr",
                                    f"asr_action:{decision.action}",
                                ],
                                output={
                                    "action": decision.action,
                                    "reason": decision.reason,
                                    "characters": len(text),
                                },
                                metadata={
                                    "session_id": self.session.session_id,
                                    "stt_model": self.settings.VOICE_REALTIME_STT_MODEL,
                                    "duration_ms": evidence.duration_ms if evidence else None,
                                    "active_ms": evidence.active_ms if evidence else None,
                                },
                                level="WARNING" if decision.action == "review" else "DEFAULT",
                                scores={
                                    "asr_accepted": False,
                                    **(
                                        {"asr_duration_ms": evidence.duration_ms}
                                        if evidence is not None
                                        else {}
                                    ),
                                },
                            )
                            await self.emit("transcript.final", input_id=input_id, text="")
                            if decision.action == "review" and not self.wake_transcript_pending:
                                review = VoiceTranscriptReview.model_validate(
                                    {"input_id": input_id, "text": text, "reason": decision.reason}
                                )
                                await self.emit("transcript.review", **review.model_dump())
                            logger.info(
                                "Voice input assessed session_id=%s model=%s action=%s reason=%s "
                                "characters=%d duration_ms=%s active_ms=%s",
                                self.session.session_id,
                                self.settings.VOICE_REALTIME_STT_MODEL,
                                decision.action,
                                decision.reason,
                                len(text),
                                evidence.duration_ms if evidence else None,
                                evidence.active_ms if evidence else None,
                            )
                            continue
                        await self.emit("transcript.final", input_id=input_id, text=text)
                        was_pending = self.wake_transcript_pending
                        confirmed = await self.confirm_wake(text, allow_command=quiet_wake is None)
                        asr_endpoint_ms = (
                            max(0, round((asr_completed_at - speech_stopped_at) * 1000))
                            if speech_stopped_at is not None
                            else None
                        )
                        will_submit = confirmed is not None and (
                            (was_pending and not self.wake_transcript_pending)
                            or (bool(confirmed) and not is_non_actionable_voice_text(confirmed))
                        )
                        turn_trace_id = None
                        if will_submit and self.settings.LANGFUSE_TRACE_VOICE:
                            turn_trace_id = (
                                self.pending_speech.trace_id
                                if self.pending_speech
                                else new_langfuse_trace_id()
                            )
                        record_langfuse_event(
                            "voice.asr",
                            enabled=self.settings.LANGFUSE_TRACE_VOICE,
                            trace_id=turn_trace_id,
                            user_id=self.session.user_id,
                            session_id=self.session.thread_id,
                            tags=["channel:voice", "voice:asr", "asr_action:accept"],
                            output={
                                "action": decision.action,
                                "reason": decision.reason,
                                "characters": len(text),
                                "wake_confirmed": confirmed is not None,
                                "quiet_wake": quiet_wake is not None,
                                "asr_endpoint_ms": asr_endpoint_ms,
                            },
                            metadata={
                                "session_id": self.session.session_id,
                                "stt_model": self.settings.VOICE_REALTIME_STT_MODEL,
                                "duration_ms": evidence.duration_ms if evidence else None,
                                "active_ms": evidence.active_ms if evidence else None,
                                "wake_pending_before": was_pending,
                            },
                            scores={
                                "asr_accepted": True,
                                "asr_wake_confirmed": confirmed is not None,
                                **(
                                    {"asr_duration_ms": evidence.duration_ms}
                                    if evidence is not None
                                    else {}
                                ),
                                **(
                                    {"asr_endpoint_ms": asr_endpoint_ms}
                                    if asr_endpoint_ms is not None
                                    else {}
                                ),
                            },
                        )
                        if confirmed is None:
                            return
                        if was_pending and not self.wake_transcript_pending:
                            if quiet_wake and not is_non_actionable_voice_text(quiet_wake.command):
                                review = VoiceTranscriptReview.model_validate(
                                    {
                                        "input_id": input_id,
                                        "text": quiet_wake.command,
                                        "reason": "insufficient_audio",
                                    }
                                )
                                await self.emit("transcript.review", **review.model_dump())
                            await self.submit(
                                "" if is_non_actionable_voice_text(confirmed) else confirmed,
                                input_id,
                                source="ws_asr",
                                wake_greeting=True,
                                trace_id=turn_trace_id,
                                speech_stopped_at=speech_stopped_at,
                                asr_completed_at=asr_completed_at,
                            )
                        elif confirmed and not is_non_actionable_voice_text(confirmed):
                            await self._collect_speech(
                                confirmed,
                                input_id,
                                turn_trace_id,
                                speech_stopped_at,
                                asr_completed_at,
                            )
                case "session.finished":
                    self.close_reason = "asr_finished"
                    return

    async def confirm_wake(self, text: str, *, allow_command: bool = True) -> str | None:
        if not self.wake_transcript_pending:
            return text
        keyword = self.session.wake_word or ""
        candidate = self.wake_prefix_pending + text
        match = match_wake_prefix(candidate, keyword)
        if match and match.complete:
            self.wake_transcript_pending = False
            self.wake_prefix_pending = ""
            self.session.wake_status = "accepted"
            await self.repo.save_session(self.session)
            command = (
                match.command
                if allow_command and not is_non_actionable_voice_text(match.command)
                else ""
            )
            await self.emit("wake.accepted", keyword=keyword, command=command)
            return command
        if match and not match.command:
            self.wake_prefix_pending = candidate
            return ""
        if not self.settings.VOICE_WAKE_CONFIRM_WITH_ASR:
            self.wake_transcript_pending = False
            self.session.wake_status = "accepted"
            await self.repo.save_session(self.session)
            await self.emit("wake.accepted", keyword=keyword, command=text, transcript_match=False)
            return text
        await self.reject_wake()
        return None

    async def reject_wake(self) -> None:
        self.session.wake_status = "rejected"
        self.session.status = "closed"
        await self.repo.save_session(self.session)
        await self.emit(
            "wake.rejected", keyword=self.session.wake_word, recoverable=True, urgent=True
        )
        self.close_reason = "false_wake"
        self.closed.set()

    async def speak(self, turn: VoiceTurn, text_queue: asyncio.Queue[Any]) -> None:
        retries = 0
        with langfuse_observation(
            "voice.tts",
            as_type="span",
            enabled=self.settings.LANGFUSE_TRACE_VOICE,
            trace_id=self.turn_traces.get(turn.response_id),
            user_id=self.session.user_id,
            session_id=self.session.thread_id,
            tags=["channel:voice", "voice:tts"],
            metadata={
                "session_id": self.session.session_id,
                "response_id": turn.response_id,
                "tts_model": self.settings.VOICE_REALTIME_TTS_MODEL,
                "voice": self.session.voice,
            },
        ) as tts_obs:
            try:
                async with contextlib.AsyncExitStack() as tts_connections:
                    tts = await tts_connections.enter_async_context(
                        self.provider.synthesizer(self.session)
                    )
                    self.mark_timing(turn.response_id, "tts_ready")
                    async for text in SpeechText().stream(text_queue):
                        if turn.response_id in self.invalid:
                            turn.audio_status = "cancelled"
                            return
                        # Keep filler sample receipts and segment numbering, but never feed
                        # the phrase back into checkpoint delivery notes after interruption.
                        filler = self.filler_response_id == turn.response_id and not turn.segments
                        if filler and turn.generated_text:
                            self.filler_response_id = None
                            continue
                        segment = AudioSegment(
                            index=len(turn.segments) + 1, text="" if filler else text
                        )
                        started_emitted = False
                        if not filler:
                            self.mark_timing(turn.response_id, "first_speech")
                            turn.segments.append(segment)
                            await self.emit(
                                "audio.segment.started",
                                response_id=turn.response_id,
                                segment_index=segment.index,
                                text=text,
                            )
                            started_emitted = True
                        for attempt in range(3):
                            try:
                                async for pcm in self.provider.synthesize(tts, text):
                                    if filler and not started_emitted and turn.generated_text:
                                        # Formal answer arrived before any filler audio was ready;
                                        # drop the stale filler so formal playback is not queued.
                                        self.filler_response_id = None
                                        break
                                    if not started_emitted:
                                        self.mark_timing(turn.response_id, "first_speech")
                                        turn.segments.append(segment)
                                        await self.emit(
                                            "audio.segment.started",
                                            response_id=turn.response_id,
                                            segment_index=segment.index,
                                            text=text,
                                        )
                                        started_emitted = True
                                    await self.emit_audio(pcm, turn, segment)
                                break
                            except (TimeoutError, SpeechProviderError) as error:
                                if (
                                    segment.samples
                                    or attempt == 2
                                    or isinstance(error, SpeechProviderError)
                                    and not error.retryable
                                ):
                                    raise
                                retries += 1
                                logger.warning(
                                    "Retrying undelivered voice segment response_id=%s "
                                    "segment_index=%s attempt=%s error_type=%s",
                                    turn.response_id,
                                    segment.index,
                                    attempt + 2,
                                    type(error).__name__,
                                )
                                await tts_connections.aclose()
                                tts = await tts_connections.enter_async_context(
                                    self.provider.synthesizer(self.session)
                                )
                        if turn.response_id in self.invalid:
                            turn.audio_status = "cancelled"
                            return
                        if not started_emitted:
                            continue
                        segment.complete = True
                        await self.emit(
                            "audio.segment.done",
                            response_id=turn.response_id,
                            segment_index=segment.index,
                            samples=segment.samples,
                        )
                    if turn.response_id in self.invalid:
                        turn.audio_status = "cancelled"
                        return
                    turn.audio_status = "completed"
            except asyncio.CancelledError:
                turn.audio_status = "cancelled"
                raise
            except Exception as error:
                if turn.response_id in self.invalid:
                    turn.audio_status = "cancelled"
                    return
                segment = turn.segments[-1] if turn.segments else None
                logger.error(
                    "Voice synthesis failed response_id=%s segment_index=%s chars=%s "
                    "samples=%s error_type=%s",
                    turn.response_id,
                    segment.index if segment else None,
                    len(segment.text) if segment else 0,
                    segment.samples if segment else 0,
                    type(error).__name__,
                )
                turn.audio_status = "failed"
                turn.error_code = "tts_failed"
                await self.emit(
                    "error", response_id=turn.response_id, code="tts_failed", recoverable=True
                )
            finally:
                latencies = self.latency_ms(turn.response_id)
                total_samples = sum(seg.samples for seg in turn.segments)
                tts_audio_ms = round(total_samples / 24000 * 1000)
                spoken_chars = sum(len(seg.text.strip()) for seg in turn.segments)
                speech_rate_cps = (
                    round(spoken_chars / (total_samples / 24000), 2)
                    if turn.audio_status == "completed" and total_samples > 0 and spoken_chars > 0
                    else None
                )
                tts_obs.update(
                    output={
                        "audio_status": turn.audio_status,
                        "segments_count": len(turn.segments),
                        "total_samples": total_samples,
                        "tts_audio_ms": tts_audio_ms,
                        "speech_rate_cps": speech_rate_cps,
                        "retries": retries,
                        "error_code": turn.error_code,
                    },
                    metadata={"latency_ms": latencies},
                    level=(
                        "ERROR"
                        if turn.audio_status == "failed"
                        else ("WARNING" if turn.audio_status == "cancelled" else "DEFAULT")
                    ),
                )
                tts_obs.online_score("tts_succeeded", turn.audio_status == "completed")
                tts_obs.online_score("tts_retries", retries)
                if speech_rate_cps is not None:
                    tts_obs.online_score("tts_speech_rate_cps", speech_rate_cps, trace_level=True)
                if "first_audio_ms" in latencies:
                    tts_obs.online_score(
                        "tts_first_audio_ms", latencies["first_audio_ms"], trace_level=True
                    )
                if "text_to_audio_ms" in latencies:
                    tts_obs.online_score(
                        "tts_text_to_audio_ms", latencies["text_to_audio_ms"], trace_level=True
                    )

    async def enqueue_speech(self, text_queue: asyncio.Queue[Any], text: str | None) -> bool:
        tts_task = self.tts_task
        if tts_task is None or tts_task.done():
            return False
        put_task = asyncio.create_task(text_queue.put(text))
        try:
            done, _ = await asyncio.wait((put_task, tts_task), return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            put_task.cancel()
            await asyncio.gather(put_task, return_exceptions=True)
            raise
        if put_task in done:
            return True
        put_task.cancel()
        await asyncio.gather(put_task, return_exceptions=True)
        return False

    async def generate(
        self,
        turn: VoiceTurn,
        resume: dict | None,
        text_queue: asyncio.Queue[Any],
        source: VoiceInputSource = "ws_text",
    ) -> None:
        from app.services.chat import build_run_input

        streamed: set[str | None] = set()
        final_ai = None
        token_mode = uses_streaming_chat(self.session.agent_id)
        filler: asyncio.TimerHandle | None = None
        filler_stage: str | None = None
        notices = list(self.deferred_notices)

        async def output(text: str):
            nonlocal filler
            if turn.response_id in self.invalid:
                return
            if text:
                if filler is not None:
                    filler.cancel()
                    filler = None
                self.mark_timing(turn.response_id, "first_text")
                self.mark_timing(turn.response_id, "answer_first_text")
                turn.generated_text += text
                await self.emit("text.delta", response_id=turn.response_id, text=text)
                await self.enqueue_speech(text_queue, text)

        try:
            if turn.response_id == self.wake_greeting_response_id and not turn.input_text:
                await self.emit(
                    "response.started", response_id=turn.response_id, turn_id=turn.turn_id
                )
                await output(self.wake_greeting)
                turn.execution_status = "completed"
                return
            async with asyncio.timeout(180), thread_guard(self.repo, self.session.thread_id):
                data = StreamInput(
                    message=turn.input_text,
                    model=self.session.model,
                    thread_id=self.session.thread_id,
                    user_id=self.session.user_id,
                )
                build_started = time.monotonic()
                kwargs, run_id = await build_run_input(
                    data,
                    self.agent,
                    self.session.agent_id,
                    self.repo,
                    auto_resume=False,
                    authenticated_user_id=self.authenticated_user_id,
                    channel="voice",
                    model_purpose="ws_asr" if source == "ws_asr" else "ws_text",
                    trace_id=self.turn_traces.get(turn.response_id),
                )
                build_ms = int((time.monotonic() - build_started) * 1000)
                if token_mode:
                    kwargs["config"]["configurable"]["voice_enable_thinking"] = (
                        self.settings.VOICE_LLM_ENABLE_THINKING
                    )
                turn.run_id = str(run_id)
                # A conversation socket can carry ASR, typed input and explicit confirmations.
                kwargs["config"].setdefault("metadata", {}).update(
                    execution_response_id=turn.response_id,
                    input_source=source,
                )
                if resume is not None and "memory_confirmation" in resume:
                    kwargs["config"]["configurable"]["memory_confirmation"] = resume[
                        "memory_confirmation"
                    ]
                    resume = None
                state_started = time.monotonic()
                if resume is not None:
                    state = await self.agent.aget_state(kwargs["config"])
                    pending_ids = {
                        i.id for task in state.tasks for i in getattr(task, "interrupts", ())
                    }
                    if not set(resume) <= pending_ids:
                        raise ValueError("Stale approval")
                    kwargs["input"] = Command(resume=resume)
                else:
                    state = await self.agent.aget_state(kwargs["config"])
                    if any(getattr(task, "interrupts", ()) for task in state.tasks):
                        await self.restore_approvals()
                        turn.execution_status = "waiting_approval"
                        return
                    kwargs["input"]["messages"][-1].id = f"voice-input-{turn.turn_id}"
                    if notices:
                        kwargs["config"]["metadata"]["voice_task_notice"] = notices
                        for notice in notices:
                            if self.deferred_notices and self.deferred_notices[0] == notice:
                                self.deferred_notices.popleft()
                state_ms = int((time.monotonic() - state_started) * 1000)
                logger.info(
                    "Voice turn prepared response_id=%s run_id=%s build_ms=%d state_ms=%d",
                    turn.response_id,
                    turn.run_id,
                    build_ms,
                    state_ms,
                )
                await self.emit(
                    "response.started",
                    response_id=turn.response_id,
                    turn_id=turn.turn_id,
                    run_id=turn.run_id,
                )
                if turn.response_id == self.wake_greeting_response_id:
                    await output(self.wake_greeting)
                async for event in graph_events(
                    self.agent,
                    kwargs,
                    str(run_id),
                    user_message=turn.input_text,
                    inherit_location=True,
                ):
                    if event.type == "interrupt":
                        self.pending[event.content["interrupt_id"]] = event.content["value"]
                        await self.emit("approval.required", **event.content)
                    elif event.type == "token" and token_mode and not event.namespace:
                        streamed.add(event.message_id)
                        await output(event.content)
                    elif event.type == "message":
                        message = event.content
                        if message.type == "ai":
                            if message.tool_calls and turn.generated_text:
                                self._reclassify_pre_tool_preface(turn, text_queue)
                            for tool in message.tool_calls:
                                await self.emit(
                                    "tool.started",
                                    response_id=turn.response_id,
                                    tool_call_id=tool.get("id"),
                                    name=tool.get("name"),
                                )
                            if not message.tool_calls and not event.namespace:
                                final_ai = message
                                if token_mode and event.message_id not in streamed:
                                    await output(message.content)
                        elif message.type == "tool":
                            await self.emit(
                                "tool.finished",
                                response_id=turn.response_id,
                                tool_call_id=message.tool_call_id,
                            )
                        elif message.type == "custom":
                            data = message.custom_data
                            if key := _media_key(data):
                                self.media_responses[key] = turn.response_id
                            if data.get("type") == "execution.progress":
                                running_stages = {
                                    step.get("stage")
                                    for step in data.get("steps", [])
                                    if step.get("status") == "running"
                                }
                                if turn.generated_text and (running_stages - {"chat.answer"}):
                                    # Tools inside voice_chat emit progress events rather than
                                    # top-level AI tool_calls messages; demote leaked preface here.
                                    self._reclassify_pre_tool_preface(turn, text_queue)
                                elif (
                                    not turn.generated_text
                                    and turn.response_id not in self.filler_played_responses
                                ):
                                    if running_stages & _SLOW_STEPS and filler_stage != "slow":
                                        if filler is not None:
                                            filler.cancel()
                                        filler_stage = "slow"
                                        filler = asyncio.get_running_loop().call_later(
                                            _FILLER_DELAY, self._play_filler, turn, text_queue
                                        )
                                    elif "email.prepare" in running_stages and filler_stage not in {
                                        "slow",
                                        "email",
                                    }:
                                        if filler is not None:
                                            filler.cancel()
                                        filler_stage = "email"
                                        filler = asyncio.get_running_loop().call_later(
                                            _EMAIL_FILLER_DELAY, self._play_filler, turn, text_queue
                                        )
                                    elif "chat.answer" in running_stages and filler is None:
                                        filler_stage = "chat"
                                        filler = asyncio.get_running_loop().call_later(
                                            _CHAT_FILLER_DELAY, self._play_filler, turn, text_queue
                                        )
                            await self.emit(
                                "agent.custom",
                                response_id=turn.response_id,
                                data=message.custom_data,
                            )
                    elif event.type == "error":
                        raise ValueError("Agent emitted an invalid message")
                if not token_mode and not self.pending:
                    saver = getattr(self.agent, "checkpointer", None)
                    if saver:
                        checkpoint = await saver.aget_tuple(kwargs["config"])
                        history = (
                            messages_from_checkpoint(checkpoint.checkpoint) if checkpoint else []
                        )
                        for message in reversed(history):
                            if isinstance(message, AIMessage) and not message.tool_calls:
                                if not message.additional_kwargs.get("voice_delivery"):
                                    from app.services.messages import langchain_to_chat_message

                                    final_ai = langchain_to_chat_message(message)
                                    break
                    if final_ai:
                        await output(final_ai.content)
                if (
                    not self.pending
                    and turn.response_id not in self.invalid
                    and turn.generated_text.strip()
                ):
                    self.completed_text_responses.add(turn.response_id)
                turn.execution_status = "waiting_approval" if self.pending else "completed"
        except asyncio.CancelledError:
            turn.execution_status = "cancelled"
            turn.interrupted = True
            raise
        except Exception as exc:
            logger.error(
                "Voice agent run failed turn_id=%s error_type=%s", turn.turn_id, type(exc).__name__
            )
            turn.execution_status = "failed"
            turn.error_code = "agent_failed"
            await self.emit(
                "error", response_id=turn.response_id, code="agent_failed", recoverable=True
            )
        finally:
            if filler is not None:
                filler.cancel()
            self.turn_locations.pop(turn.response_id, None)
            self.location_requests.pop(turn.response_id, None)
            await self.repo.save_turn(turn)

    def _detach_cleanup_task(self, task: asyncio.Task[Any]) -> None:
        self.cleanup_tasks.add(task)

        def _done(finished: asyncio.Task[Any]) -> None:
            self.cleanup_tasks.discard(finished)
            if finished.cancelled():
                return
            if exc := finished.exception():
                logger.warning(
                    "Detached voice cleanup task failed session_id=%s error_type=%s",
                    self.session.session_id,
                    type(exc).__name__,
                )

        task.add_done_callback(_done)

    async def _finish_tts(
        self,
        turn: VoiceTurn,
        tts_task: asyncio.Task[None],
        queue: asyncio.Queue[Any],
        cancelled: asyncio.Event,
    ) -> None:
        if turn.interrupted or turn.response_id in self.invalid:
            turn.audio_status = "cancelled"
            if tts_task.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await tts_task
            else:
                if not tts_task.cancelling():
                    tts_task.cancel()
                self._detach_cleanup_task(tts_task)
            return
        if not tts_task.done():
            await self.enqueue_speech(queue, None)
        if tts_task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await tts_task
            return
        cancel_wait = asyncio.create_task(cancelled.wait())
        try:
            done, _ = await asyncio.wait(
                (tts_task, cancel_wait), return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            cancel_wait.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cancel_wait
        if tts_task in done:
            with contextlib.suppress(asyncio.CancelledError):
                await tts_task
        else:
            turn.audio_status = "cancelled"
            if not tts_task.cancelling():
                tts_task.cancel()
            self._detach_cleanup_task(tts_task)

    async def execute(
        self, turn: VoiceTurn, resume: dict | None, source: VoiceInputSource = "ws_text"
    ) -> None:
        if turn.response_id in self.invalid:
            await self._emit_done(turn)
            return
        self.current = turn
        if self.session.language == "auto" and turn.input_text and source in {"ws_text", "ws_asr"}:
            normalized_ack = "".join(ch for ch in turn.input_text.casefold() if ch.isalnum())
            if not (self.has_language_turn and _SHORT_LATIN_ACK_RE.fullmatch(normalized_ack)):
                self.prompts = voice_prompts(self.session.language, turn.input_text)
                self.has_language_turn = True
        self.mark_timing(turn.response_id, "accepted")
        turn.status = "running"
        turn.execution_status = "running"
        turn.audio_status = "running"
        cancelled = self.turn_cancelled.setdefault(turn.response_id, asyncio.Event())
        queue: asyncio.Queue[Any] = asyncio.Queue(self.settings.VOICE_QUEUE_SIZE)
        turn_trace_id = self.turn_traces.get(turn.response_id)
        with (
            voice_commit_scope(self.committing),
            lazy_device_location_scope(lambda: self._resolve_location(turn)),
            capture_evidence(
                enabled=bool(
                    self.scorer
                    and turn_trace_id
                    and self.settings.LANGFUSE_TRACE_VOICE
                    and self.settings.ONLINE_JUDGE_MODEL
                )
            ) as evidence,
            langfuse_observation(
                "voice.turn",
                as_type="chain",
                enabled=self.settings.LANGFUSE_TRACE_VOICE,
                trace_id=turn_trace_id,
                user_id=self.session.user_id,
                session_id=self.session.thread_id,
                tags=["channel:voice", f"activation:{self.session.activation}"],
                input={"input_chars": len(turn.input_text)},
                metadata={
                    "session_id": self.session.session_id,
                    "turn_id": turn.turn_id,
                    "response_id": turn.response_id,
                    "agent_id": self.session.agent_id,
                    "input_source": source,
                },
            ) as turn_obs,
        ):
            self.traced_turns.add(turn.response_id)
            tts_task = asyncio.create_task(self.speak(turn, queue))
            self.tts_task = tts_task
            self.agent_task = asyncio.create_task(self.generate(turn, resume, queue, source))
            try:
                try:
                    await asyncio.shield(self.agent_task)
                except asyncio.CancelledError:
                    if not self.agent_task.done():
                        raise
                    # A task cancelled before its first step never enters generate().
                    if self.agent_task.cancelled() and turn.execution_status == "running":
                        turn.execution_status = "cancelled"
                await self._finish_tts(turn, tts_task, queue, cancelled)
            finally:
                self.awaiting_post_tool_answer.discard(turn.response_id)
                if self.tts_task is tts_task:
                    self.tts_task = None
                self.turn_cancelled.pop(turn.response_id, None)
            if not turn.interrupted:
                turn.status = (
                    "failed"
                    if turn.execution_status == "failed" or turn.audio_status == "failed"
                    else turn.execution_status
                )
            turn_latencies = self.latency_ms(turn.response_id)
            turn_obs.update(
                output={
                    "status": turn.status,
                    "execution_status": turn.execution_status,
                    "audio_status": turn.audio_status,
                    "interrupted": turn.interrupted,
                    "error_code": turn.error_code,
                    "generated_chars": len(turn.generated_text),
                    "segments_count": len(turn.segments),
                },
                metadata={"latency_ms": turn_latencies, "run_id": turn.run_id},
                level=(
                    "ERROR"
                    if turn.status == "failed"
                    else ("WARNING" if turn.interrupted else "DEFAULT")
                ),
            )
            turn_obs.online_score("turn_succeeded", turn.status == "completed", trace_level=True)
            turn_obs.online_score("user_interrupted", turn.interrupted, trace_level=True)
            if turn.response_id == self.wake_greeting_response_id and not turn.input_text:
                turn_obs.online_score("turn_wake_greeting", True, trace_level=True)
            if turn.generated_text.strip():
                turn_obs.online_score(
                    "voice_ux", score_voice_friendliness(turn.generated_text), trace_level=True
                )
            if "first_text_ms" in turn_latencies:
                turn_obs.online_score(
                    "turn_first_text_ms", turn_latencies["first_text_ms"], trace_level=True
                )
        await self.repo.save_turn(turn)
        await self._emit_done(turn, evidence)

    async def _emit_done(self, turn: VoiceTurn, evidence: EvaluationEvidence | None = None) -> None:
        await self.emit(
            "response.done",
            response_id=turn.response_id,
            status=turn.status,
            execution_status=turn.execution_status,
            audio_status=turn.audio_status,
            error_code=turn.error_code,
        )
        if (
            self.scorer
            and self.settings.LANGFUSE_TRACE_VOICE
            and turn.response_id in self.traced_turns
        ):
            trace_id = self.turn_traces.get(turn.response_id)
            completed_text = turn.response_id in self.completed_text_responses
            self.completed_text_responses.discard(turn.response_id)
            if turn.response_id == self.wake_greeting_response_id and not turn.input_text:
                self.scorer.notify(self.session.thread_id, trace_id)
            else:
                judgeable = turn.status == "completed" or (
                    turn.execution_status == "completed" and completed_text
                )
                self.scorer.notify(
                    self.session.thread_id,
                    trace_id,
                    user=turn.input_text if judgeable else "",
                    answer=turn.generated_text if judgeable else "",
                    evidence=evidence,
                )

    async def worker(self) -> None:
        while not self.closed.is_set():
            turn, resume, source = await self.inputs.get()
            await self.execute(turn, resume, source)

    async def timer(self) -> None:
        while True:
            await asyncio.sleep(1)
            if (
                self.wake_transcript_pending
                and time.monotonic() - self.wake_confirmation_started
                > self.settings.VOICE_WAKE_CONFIRM_SECONDS
            ):
                await self.reject_wake()
                return
            now = datetime.now(UTC)
            if now >= self.session.expires_at or (
                self.expires_at and now.timestamp() >= self.expires_at
            ):
                self.close_reason = "expired"
                return
            if time.monotonic() - self.activity > self.settings.VOICE_IDLE_SECONDS:
                if not self.agent_task or self.agent_task.done():
                    self.close_reason = "idle_timeout"
                    return

    async def stop(self, reason: str = "server_closed") -> None:
        self.close_reason = reason
        self.closed.set()

    async def run(self) -> None:
        tasks: list[asyncio.Task] = []
        worker = None
        try:
            async with asyncio.timeout(10):
                raw = await self.ws.receive_text()
                if len(raw.encode()) > 16384:
                    raise ValueError("Control event is too large")
                first = client_event_adapter.validate_json(raw)
                if not isinstance(first, Configure):
                    raise ValueError("session.configure must be the first event")
            self.remember(first.event_id)
            self.session.status = "connected"
            self.session.connection_id = self.connection_id
            await self.repo.save_session(self.session)
            recognition = (
                self.provider.recognize(self.session)
                if self.session.input_mode != "text"
                else contextlib.nullcontext()
            )
            async with recognition as asr:
                self.wake_confirmation_started = time.monotonic()
                tasks = [asyncio.create_task(self.sender()), asyncio.create_task(self.receiver())]
                if asr is not None:
                    if self.session.turn_detection == "server_vad":
                        tasks.append(asyncio.create_task(self._submit_speech()))
                    tasks.extend(
                        [
                            asyncio.create_task(self.upload(asr)),
                            asyncio.create_task(self.recognize(asr)),
                        ]
                    )
                tasks.extend(
                    [asyncio.create_task(self.timer()), asyncio.create_task(self.closed.wait())]
                )
                worker = asyncio.create_task(self.worker())
                await self.emit(
                    "session.ready",
                    protocol_version=1,
                    input_mode=self.session.input_mode,
                    transcript_review=True,
                    location_updates=True,
                    input_format="pcm16_16000_mono",
                    output_format="pcm16_24000_mono",
                    audio_header_bytes=45,
                )
                if self.session.activation == "wake_word" and not self.wake_transcript_pending:
                    await self.emit("wake.accepted", keyword=self.session.wake_word)
                if self.session.input_mode != "transcription":
                    await self.restore_approvals()
                self.ready = True
                done, _ = await asyncio.wait([*tasks, worker], return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        except (ValueError, ValidationError):
            self.close_reason = "invalid_protocol"
        except Exception as exc:
            logger.error(
                "Realtime voice connection failed session_id=%s error_type=%s",
                self.session.session_id,
                type(exc).__name__,
            )
            self.close_reason = "upstream_error"
        finally:
            self.closed.set()
            self.pending_speech = None
            for request in self.location_requests.values():
                request.cancel()
            self.location_requests.clear()
            self.turn_locations.clear()
            self.latest_location = None
            for turn in self.turns.values():
                if turn.status in ("queued", "running") or any(
                    s.played_samples < s.samples for s in turn.segments
                ):
                    self.invalid.add(turn.response_id)
                    turn.interrupted = True
                    turn.status = "cancelled"
                    turn.audio_status = "cancelled"
                    if turn.execution_status == "queued":
                        turn.execution_status = "cancelled"
            if self.announce_task:
                self.announce_task.cancel()
            if self.tts_task:
                self.tts_task.cancel()
            for cleanup_task in list(self.cleanup_tasks):
                cleanup_task.cancel()
            if (
                self.agent_task
                and uses_streaming_chat(self.session.agent_id)
                and not self.committing.is_set()
            ):
                self.agent_task.cancel()
            if self.speech_hint_task:
                self.speech_hint_task.cancel()
                tasks.append(self.speech_hint_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            with contextlib.suppress(Exception):
                await self.ws.send_json(
                    {
                        "type": "session.closed",
                        "reason": self.close_reason,
                        "session_id": self.session.session_id,
                    }
                )
                await self.ws.close(
                    code=1000
                    if self.close_reason
                    in {
                        "client_closed",
                        "idle_timeout",
                        "expired",
                        "server_closed",
                        "false_wake",
                    }
                    else 1011
                )
            if self.agent_task:
                await asyncio.gather(self.agent_task, return_exceptions=True)
            if worker:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            if self.tts_task:
                await asyncio.gather(self.tts_task, return_exceptions=True)
            if self.cleanup_tasks:
                for cleanup_task in list(self.cleanup_tasks):
                    cleanup_task.cancel()
                await asyncio.gather(*list(self.cleanup_tasks), return_exceptions=True)
            for turn in self.turns.values():
                await self.repo.save_turn(turn)
            self.session.status = (
                "closed"
                if self.close_reason in {"client_closed", "server_closed", "expired", "false_wake"}
                else "disconnected"
            )
            await self.repo.save_session(self.session)
