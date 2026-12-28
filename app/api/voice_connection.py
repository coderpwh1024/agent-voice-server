"""Concurrent audio, agent execution and playback for one mobile connection."""

import asyncio
import contextlib
import logging
import time
from collections import OrderedDict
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
    VoiceSession,
    VoiceTranscriptReview,
    VoiceTurn,
    client_event_adapter,
    decode_audio,
    encode_audio,
)
from app.services.agent_runner import graph_events, thread_guard
from app.services.location import needs_device_location
from app.services.messages import messages_from_checkpoint
from app.services.voice.input_filter import (
    AudioActivity,
    assess_voice_input,
    is_non_actionable_voice_text,
)
from app.services.voice.providers.alibaba_realtime import AlibabaRealtime
from app.services.voice.providers.errors import SpeechProviderError
from app.services.voice.speech_output import SpeechText
from app.services.voice.wake_word import WakeMatch, match_wake_prefix

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from evaluations.voice_sync import VoiceScorer

type VoiceInputSource = Literal["ws_text", "ws_asr", "ws_approval", "ws_memory_confirmation"]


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
        self.started = time.monotonic()
        self.activity = self.started
        self.seen: OrderedDict[str, None] = OrderedDict()
        self.turns: dict[str, VoiceTurn] = {}
        self.turn_traces: dict[str, str] = {}
        self.traced_turns: set[str] = set()
        self.pending_cancellations: dict[str, tuple[float, int]] = {}
        self.timings: dict[str, dict[str, float]] = {}
        self.invalid: set[str] = set()
        self.current: VoiceTurn | None = None
        self.agent_task: asyncio.Task | None = None
        self.tts_task: asyncio.Task | None = None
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

    async def emit_audio(self, pcm: bytes, turn: VoiceTurn, segment: AudioSegment) -> None:
        for offset in range(0, len(pcm), 4096):
            if turn.response_id in self.invalid or self.closed.is_set():
                return
            self.mark_timing(turn.response_id, "first_audio")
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
            await self.outgoing.put((10, self.sequence, (turn.response_id, frame)))
            segment.samples += len(part) // 2
            self.activity = time.monotonic()

    async def sender(self) -> None:
        while True:
            _, _, item = await self.outgoing.get()
            async with asyncio.timeout(5):
                if isinstance(item, tuple):
                    response_id, frame = item
                    if response_id not in self.invalid:
                        await self.ws.send_bytes(frame)
                        self._mark_delivery(response_id, "first_audio_sent")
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

    def _mark_delivery(self, response_id: str, stage: str) -> None:
        # The sender and the phone can both finish after the turn span has closed.
        if stage in self.timings.get(response_id, {}):
            return
        self.mark_timing(response_id, stage)
        trace_id = self.turn_traces.get(response_id)
        if trace_id and self.settings.LANGFUSE_TRACE_VOICE:
            latencies = self.latency_ms(response_id)
            if stage == "first_audio_sent" and "e2e_first_audio_ms" in latencies:
                record_online_score(
                    "turn_e2e_ttfa_ms", latencies["e2e_first_audio_ms"], trace_id=trace_id
                )
            elif stage == "first_playback_ack" and "first_playback_ack_ms" in latencies:
                record_online_score(
                    "first_playback_ack_ms", latencies["first_playback_ack_ms"], trace_id=trace_id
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
            if stage not in {"accepted", "speech_stopped", "asr_completed"}
        }
        if "first_audio" in timings and "first_text" in timings:
            result["text_to_audio_ms"] = round(
                (timings["first_audio"] - timings["first_text"]) * 1000
            )
        start = timings.get("speech_stopped", accepted)
        if "asr_completed" in timings:
            result["asr_endpoint_ms"] = max(0, round((timings["asr_completed"] - start) * 1000))
        if "first_audio_sent" in timings:
            result["e2e_first_audio_ms"] = max(
                0, round((timings["first_audio_sent"] - start) * 1000)
            )
        return result

    async def cancel_response(self, response_id: str | None, reason: str) -> None:
        if not response_id or response_id in self.invalid:
            return
        turn = self.turns.get(response_id)
        if turn is None:
            return
        if turn.status not in {"queued", "running"} and all(
            s.played_samples == s.samples for s in turn.segments
        ):
            return
        self.pending_cancellations[response_id] = (
            time.monotonic(),
            sum(max(0, s.samples - s.played_samples) for s in turn.segments),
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
        if self.current is turn:
            if self.tts_task and not self.tts_task.done():
                self.tts_task.cancel()
            if (
                uses_streaming_chat(self.session.agent_id)
                and self.agent_task
                and not self.agent_task.done()
            ):
                self.agent_task.cancel()
        await self.emit(
            "response.cancelled",
            urgent=True,
            response_id=response_id,
            reason=reason,
            execution_status=turn.execution_status,
        )
        await self.repo.save_turn(turn)

    def _record_cancellation(self, response_id: str, reason: str) -> None:
        pending = self.pending_cancellations.pop(response_id, None)
        if pending is None:
            return
        started, unplayed_samples = pending
        cutoff_ms = max(0, round((time.monotonic() - started) * 1000))
        overrun_ms = round(unplayed_samples / 24000 * 1000)
        record_langfuse_event(
            "voice.barge_in",
            enabled=self.settings.LANGFUSE_TRACE_VOICE,
            trace_id=self.turn_traces.get(response_id),
            user_id=self.session.user_id,
            session_id=self.session.thread_id,
            tags=["channel:voice", "voice:barge_in", f"barge_in:{reason}"],
            output={
                "reason": reason,
                "cutoff_ms": cutoff_ms,
                "overrun_ms": overrun_ms,
                "unplayed_samples": unplayed_samples,
            },
            level="WARNING",
            scores={"barge_in_cutoff_ms": cutoff_ms, "barge_in_overrun_ms": overrun_ms},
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
        request_location: bool = False,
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
        await self.cancel_response(self.current.response_id if self.current else None, "new_input")
        turn = VoiceTurn(
            session_id=self.session.session_id,
            thread_id=self.session.thread_id,
            input_id=input_id,
            input_text=text.strip(),
        )
        self.mark_timing(turn.response_id, "accepted")
        if speech_stopped_at is not None and asr_completed_at is not None:
            self.timings[turn.response_id].update(
                speech_stopped=speech_stopped_at, asr_completed=asr_completed_at
            )
        if self.settings.LANGFUSE_TRACE_VOICE:
            self.turn_traces[turn.response_id] = trace_id or new_langfuse_trace_id()
        await self.repo.save_turn(turn)
        self.turns[turn.response_id] = turn
        if needs_device_location(turn.input_text):
            location = device_location if device_location is not None else self.latest_location
            if location is not None and location.is_fresh():
                self.turn_locations[turn.response_id] = location
            elif request_location and self.location_status not in {"denied", "unavailable"}:
                self.location_requests[turn.response_id] = (
                    asyncio.get_running_loop().create_future()
                )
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
        if turn.response_id in self.location_requests:
            await self.emit("location.request", request_id=turn.response_id, input_id=turn.input_id)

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
                    turn = self.turns.get(str(event.response_id))
                    if turn and event.segment_index <= len(turn.segments):
                        segment = turn.segments[event.segment_index - 1]
                        if segment.played_samples <= event.played_samples <= segment.samples:
                            if event.played_samples > 0:
                                self._mark_delivery(turn.response_id, "first_playback_ack")
                            segment.played_samples = event.played_samples
                            if segment.complete and segment.samples == segment.played_samples:
                                await self.repo.save_turn(turn)
                case PlaybackFinished():
                    turn = self.turns.get(str(event.response_id))
                    if (
                        turn
                        and turn.status == "completed"
                        and all(s.complete for s in turn.segments)
                    ):
                        if any(segment.samples for segment in turn.segments):
                            self._mark_delivery(turn.response_id, "first_playback_ack")
                        for segment in turn.segments:
                            segment.played_samples = segment.samples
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
            match event.get("type"):
                case "input_audio_buffer.speech_started":
                    self.speech_boundaries[item_id] = (event.get("audio_start_ms"), None)
                    if len(self.speech_boundaries) > 128:
                        self.speech_boundaries.popitem(last=False)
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
                    asr_completed_at = time.monotonic()
                    speech_stopped_at = self.speech_stopped_at.pop(item_id, None)
                    input_id = f"{self.connection_id}:{item_id}"
                    if self.remember(input_id):
                        text = event.get("transcript", "")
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
                                segment.text
                                for segment in self.current.segments
                                if segment.played_samples < segment.samples or not segment.complete
                            )
                            if self.current and self.current.response_id not in self.invalid
                            else ""
                        )
                        bounds = self.take_speech_bounds(item_id, event)
                        evidence = self.audio_activity.evidence(*bounds) if bounds else None
                        decision = assess_voice_input(
                            text,
                            self.session.language,
                            self.settings,
                            evidence=evidence,
                            playback_text=playback_text,
                        )
                        quiet_wake = (
                            self.quiet_wake_match(text, bounds)
                            if decision.reason == "insufficient_audio"
                            else None
                        )
                        if decision.action != "accept" and quiet_wake is None:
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
                        turn_trace_id = (
                            new_langfuse_trace_id()
                            if will_submit and self.settings.LANGFUSE_TRACE_VOICE
                            else None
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
                            await self.submit(
                                confirmed,
                                input_id,
                                source="ws_asr",
                                request_location=True,
                                trace_id=turn_trace_id,
                                speech_stopped_at=speech_stopped_at,
                                asr_completed_at=asr_completed_at,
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

    async def speak(self, turn: VoiceTurn, text_queue: asyncio.Queue[str | None]) -> None:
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
                        self.mark_timing(turn.response_id, "first_speech")
                        segment = AudioSegment(index=len(turn.segments) + 1, text=text)
                        turn.segments.append(segment)
                        await self.emit(
                            "audio.segment.started",
                            response_id=turn.response_id,
                            segment_index=segment.index,
                            text=text,
                        )
                        for attempt in range(3):
                            try:
                                async for pcm in self.provider.synthesize(tts, text):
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

    async def enqueue_speech(self, text_queue: asyncio.Queue[str | None], text: str | None) -> bool:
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
        text_queue: asyncio.Queue[str | None],
        source: VoiceInputSource = "ws_text",
    ) -> None:
        from app.services.chat import build_run_input

        streamed: set[str | None] = set()
        final_ai = None
        token_mode = uses_streaming_chat(self.session.agent_id)

        async def output(text: str):
            if turn.response_id in self.invalid:
                return
            if text:
                self.mark_timing(turn.response_id, "first_text")
                turn.generated_text += text
                await self.emit("text.delta", response_id=turn.response_id, text=text)
                await self.enqueue_speech(text_queue, text)

        try:
            if turn.response_id == self.wake_greeting_response_id and not turn.input_text:
                await self.emit(
                    "response.started", response_id=turn.response_id, turn_id=turn.turn_id
                )
                await output(self.settings.VOICE_WAKE_GREETING)
                turn.execution_status = "completed"
                return
            async with asyncio.timeout(180), thread_guard(self.repo, self.session.thread_id):
                location = self.turn_locations.pop(turn.response_id, None)
                request = self.location_requests.get(turn.response_id)

                async def _resolve_location() -> DeviceLocation | None:
                    if request is None:
                        return location
                    try:
                        async with asyncio.timeout(self.settings.VOICE_LOCATION_TIMEOUT_SECONDS):
                            return await request
                    except TimeoutError:
                        logger.info(
                            "Device location request timed out response_id=%s", turn.response_id
                        )
                        return location
                    finally:
                        self.location_requests.pop(turn.response_id, None)

                location = await _resolve_location()
                data = StreamInput(
                    message=turn.input_text,
                    model=self.session.model,
                    thread_id=self.session.thread_id,
                    user_id=self.session.user_id,
                    device_location=location,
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
                    await output(self.settings.VOICE_WAKE_GREETING)
                async for event in graph_events(
                    self.agent, kwargs, str(run_id), user_message=turn.input_text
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
        queue: asyncio.Queue[str | None],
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
        self.mark_timing(turn.response_id, "accepted")
        turn.status = "running"
        turn.execution_status = "running"
        turn.audio_status = "running"
        cancelled = self.turn_cancelled.setdefault(turn.response_id, asyncio.Event())
        queue: asyncio.Queue[str | None] = asyncio.Queue(self.settings.VOICE_QUEUE_SIZE)
        turn_trace_id = self.turn_traces.get(turn.response_id)
        with (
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
            self.scorer.notify(
                self.session.thread_id,
                self.turn_traces.get(turn.response_id),
                user=turn.input_text if turn.status == "completed" else "",
                answer=turn.generated_text if turn.status == "completed" else "",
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
            if self.tts_task:
                self.tts_task.cancel()
            for cleanup_task in list(self.cleanup_tasks):
                cleanup_task.cancel()
            if self.agent_task and uses_streaming_chat(self.session.agent_id):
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
