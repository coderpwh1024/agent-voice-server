"""End-to-end Voice WebSocket replay evaluation runner driving real VoiceConnection."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import struct
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.func import entrypoint

from app.agents.chat import answer_chat
from app.agents.voice_chat import VOICE_CHAT_MESSAGE_LIMIT, VOICE_CHAT_WINDOW_STRIDE, _chat_prompt
from app.api.voice_connection import VoiceConnection
from app.core.settings import settings
from app.core.speech import voice_options
from app.schemas.prompts import ChatPrompts
from app.schemas.voice import ZERO_UUID, VoiceSession, decode_audio, encode_audio
from app.services.voice.input_filter import normalize_voice_text
from app.services.voice.providers.alibaba_realtime import AlibabaRealtime
from evaluations.evaluators import (
    asr_error_scores,
    compute_entity_recall,
    compute_voice_friendliness,
    inspect_pcm16_audio,
)
from evaluations.schemas import EvalDatasetItem, EvalMode, ScoreItem

_DEFAULT_VOICE_PROMPTS = ChatPrompts(
    chat_system="你是面向实时语音交互的中文 AI 助手。回答简洁口语化、适合直接朗读，不输出 Markdown 符号。",
    memory_status_template="当前长期记忆状态：{status}。",
)


def synthesize_pcm16_tone(
    *,
    duration_ms: int,
    sample_rate: int = 16000,
    rms_dbfs: float = -22.0,
    frequency_hz: float = 320.0,
) -> bytes:
    """Generate deterministic 16-bit mono PCM audio with controlled RMS level."""
    total_samples = max(1, int(sample_rate * duration_ms / 1000))
    amplitude = min(30000.0, max(1.0, (10 ** (rms_dbfs / 20.0)) * 32768.0 * math.sqrt(2.0)))
    frames = [
        int(
            max(
                -32767,
                min(32767, amplitude * math.sin(2.0 * math.pi * frequency_hz * i / sample_rate)),
            )
        )
        for i in range(total_samples)
    ]
    return struct.pack(f"<{len(frames)}h", *frames)


_FIXTURE_DIR = Path("evaluations/fixtures/voice_e2e")


def _read_synthetic_wav(raw_path: Any) -> bytes:
    """Read only explicitly selected synthetic test clips from the fixture directory."""
    if not isinstance(raw_path, str) or Path(raw_path).parent != _FIXTURE_DIR:
        raise ValueError(f"Live speech requires a synthetic WAV under {_FIXTURE_DIR}")
    path = Path(__file__).resolve().parents[1] / raw_path
    if path.suffix.lower() != ".wav" or path.resolve() != path or not path.is_file():
        raise ValueError("Invalid or missing synthetic WAV fixture")
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if (
            wav.getnchannels() != 1
            or wav.getsampwidth() != 2
            or wav.getframerate() != 16000
            or not 0 < frames <= 16000 * 30
        ):
            raise ValueError("Expected up to 30 seconds of 16 kHz mono PCM16 WAV")
        pcm = wav.readframes(frames)
    if len(pcm) != frames * 2:
        raise ValueError("Truncated synthetic WAV fixture")
    return pcm


def _echo_pcm(pcm: bytearray) -> bytes:
    """Average the overlaps of each three 24 kHz samples with two 16 kHz samples."""
    samples = np.frombuffer(pcm, dtype="<i2", count=len(pcm) // 6 * 3)
    blocks = samples.reshape(-1, 3).astype(np.int32)
    return ((2 * blocks[:, ::2] + blocks[:, 1:2]) // 3).astype("<i2").tobytes()


class _EvalVoiceRepo:
    """In-memory VoiceRepository double for isolated in-process VoiceConnection runs."""

    def __init__(self) -> None:
        self.sessions: dict[str, Any] = {}
        self.turns_map: dict[str, Any] = {}
        self.owners: dict[str, tuple[str, str]] = {}
        self.runs: dict[str, tuple[str, str]] = {}

    @asynccontextmanager
    async def guard(self, _key: str) -> AsyncIterator[None]:
        yield

    async def owner(self, thread_id: str) -> tuple[str, str] | None:
        return self.owners.get(thread_id)

    async def claim(self, thread_id: str, user_id: str, agent_id: str) -> None:
        self.owners.setdefault(thread_id, (user_id, agent_id))

    async def register_run(
        self, run_id: str, user_id: str, thread_id: str, *, trace_id: str | None = None
    ) -> str | None:
        self.runs[run_id] = (user_id, thread_id)
        return trace_id

    async def owns_run(self, run_id: str, user_id: str) -> bool:
        return self.runs.get(run_id, (None, None))[0] == user_id

    async def save_session(self, session: Any) -> None:
        self.sessions[session.session_id] = session.model_copy(deep=True)

    async def get_session(self, session_id: str) -> Any | None:
        item = self.sessions.get(session_id)
        return item.model_copy(deep=True) if item else None

    async def active_sessions(self, user_id: str) -> int:
        return sum(
            s.user_id == user_id and s.status in {"created", "connected"}
            for s in self.sessions.values()
        )

    async def save_turn(self, turn: Any) -> None:
        self.turns_map[turn.turn_id] = turn.model_copy(deep=True)

    async def has_input(self, session_id: str, input_id: str) -> bool:
        return any(
            t.session_id == session_id and t.input_id == input_id for t in self.turns_map.values()
        )

    async def turns(self, thread_id: str, limit: int = 50) -> list[Any]:
        return [
            t.model_copy(deep=True) for t in self.turns_map.values() if t.thread_id == thread_id
        ][-limit:]


class _InMemoryEvalWebSocket:
    """Async WebSocket double speaking the exact Starlette/FastAPI wire protocol."""

    def __init__(self) -> None:
        self.client_to_server: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.server_to_client: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.closed = False

    async def receive_text(self) -> str:
        msg = await self.client_to_server.get()
        return str(msg.get("text", ""))

    async def receive(self) -> dict[str, Any]:
        return await self.client_to_server.get()

    async def send_json(self, data: dict[str, Any]) -> None:
        await self.server_to_client.put({"kind": "json", "data": data, "at": monotonic()})

    async def send_bytes(self, data: bytes) -> None:
        await self.server_to_client.put({"kind": "bytes", "data": data, "at": monotonic()})

    async def close(self, code: int = 1000) -> None:
        self.closed = True
        await self.server_to_client.put({"kind": "closed", "code": code, "at": monotonic()})

    async def client_send_json(self, payload: dict[str, Any]) -> None:
        await self.client_to_server.put(
            {"type": "websocket.receive", "text": json.dumps(payload, ensure_ascii=False)}
        )

    async def client_send_bytes(self, frame: bytes) -> None:
        await self.client_to_server.put({"type": "websocket.receive", "bytes": frame})

    async def client_disconnect(self) -> None:
        await self.client_to_server.put({"type": "websocket.disconnect"})


class _ReplaySpeechProvider:
    """Deterministic speech provider for offline E2E WebSocket and barge-in verification."""

    def __init__(
        self,
        transcripts: list[dict[str, Any]],
        *,
        tts_chunks_per_segment: int = 6,
        tts_chunk_delay_s: float = 0.015,
        replay_echo: bool = False,
    ) -> None:
        self._transcripts = [dict(t) for t in transcripts]
        self._replay_echo = replay_echo
        self._tts_chunks = tts_chunks_per_segment
        self._tts_delay = tts_chunk_delay_s
        self._events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._turn_index = 0
        self._received_samples = 0

    @asynccontextmanager
    async def recognize(self, _session: VoiceSession) -> AsyncIterator[_ReplaySpeechProvider]:
        yield self

    @asynccontextmanager
    async def synthesizer(self, _session: VoiceSession) -> AsyncIterator[_ReplaySpeechProvider]:
        yield self

    async def append_audio(self, _ws: Any, pcm: bytes) -> None:
        self._received_samples += len(pcm) // 2

    async def commit_audio(self, _ws: Any) -> None:
        if self._turn_index >= len(self._transcripts):
            return
        spec = self._transcripts[self._turn_index]
        self._turn_index += 1
        item_id = f"speech-{self._turn_index}"
        end_ms = max(20, int(self._received_samples / 16000 * 1000))
        duration_ms = int(spec.get("duration_ms", end_ms))
        start_ms = max(0, end_ms - duration_ms)
        await self._events.put(
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": item_id,
                "audio_start_ms": start_ms,
            }
        )
        await self._events.put(
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": item_id,
                "audio_end_ms": end_ms,
            }
        )
        await asyncio.sleep(0.005)
        await self._events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "transcript": str(spec.get("transcript", "")),
                "audio_start_ms": start_ms,
                "audio_end_ms": end_ms,
            }
        )

    async def receive(self, _ws: Any, timeout: bool = False) -> dict[str, Any]:
        return await self._events.get()

    async def synthesize(self, _ws: Any, text: str) -> AsyncIterator[bytes]:
        if self._replay_echo and self._turn_index == 1:
            self._transcripts[1]["transcript"] = text
        # Produce realistic 24kHz PCM16 (~200ms per chunk) so barge-in interrupts live streaming.
        chunk_pcm = synthesize_pcm16_tone(duration_ms=200, sample_rate=24000, rms_dbfs=-20.0)
        chunks = max(2, min(self._tts_chunks, max(2, len(text) // 4)))
        for _ in range(chunks):
            yield chunk_pcm
            await asyncio.sleep(self._tts_delay)


def _build_eval_agent(
    model: BaseChatModel | None,
    *,
    model_name: str | None = None,
    fixed_replies: list[str] | None = None,
    chat_system_override: str | None = None,
) -> Any:
    """Build a minimal LangGraph entrypoint compatible with VoiceConnection."""
    replies = list(fixed_replies or [])
    reply_idx = 0

    @entrypoint(checkpointer=MemorySaver())
    async def _agent(
        inputs: dict[str, list[BaseMessage]], *, previous: Any, config: RunnableConfig
    ) -> Any:
        nonlocal reply_idx
        history = list(previous["messages"]) if isinstance(previous, dict) else []
        messages = history + list(inputs["messages"])
        if model is None:
            text = (
                replies[reply_idx]
                if reply_idx < len(replies)
                else "好的，已经收到你的语音请求，我来为你简短解答。"
            )
            reply_idx += 1
            response = AIMessage(content=text)
        else:
            base = settings._chat_prompts or _DEFAULT_VOICE_PROMPTS
            with (
                patch.object(
                    settings,
                    "_chat_prompts",
                    ChatPrompts(
                        chat_system=chat_system_override or base.chat_system,
                        memory_status_template=base.memory_status_template,
                    ),
                ),
                patch.object(settings, "AMAP_MCP_ENABLED", False),
                patch.object(settings, "DASHSCOPE_ENABLE_SEARCH", False),
            ):
                prompt = _chat_prompt(
                    messages,
                    [],
                    "disabled",
                    limit=VOICE_CHAT_MESSAGE_LIMIT,
                    stride=VOICE_CHAT_WINDOW_STRIDE,
                )
                # The evaluation target is independent of production WS model permissions.
                target_config = config.copy()
                target_config["metadata"] = {
                    **config.get("metadata", {}),
                    "model_purpose": "eval_target",
                }
                if model_name is not None:
                    target_config["configurable"] = {
                        **config.get("configurable", {}),
                        "model": model_name,
                    }
                response = await answer_chat(model, prompt, target_config)
        return entrypoint.final(
            value={"messages": [response]}, save={"messages": messages + [response]}
        )

    return _agent


async def run_voice_e2e_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    model: BaseChatModel | None = None,
    model_name: str | None = None,
    use_live_speech: bool = False,
    chat_system_override: str | None = None,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    """Run one real VoiceConnection WebSocket E2E scenario (PCM, ASR, TTS, latency, barge-in)."""
    payload = item.input
    expected = item.expected_output
    scenario = str(payload.get("scenario", "single_turn"))
    activation = str(payload.get("activation", "manual"))
    wake_word = payload.get("wake_word")

    if mode not in {"live", "mock"} or (mode == "live" and model is None):
        raise ValueError("Live voice evaluation requires a chat model")
    if use_live_speech and mode != "live":
        raise ValueError("Live speech requires live mode")
    second_input = scenario in {"barge_in_new_input", "echo_during_playback"}
    live_echo = use_live_speech and scenario == "echo_during_playback"
    second_pcm = None
    if use_live_speech:
        pcm_bytes = await asyncio.to_thread(_read_synthetic_wav, payload.get("audio_path"))
        if second_input and not live_echo:
            second_pcm = await asyncio.to_thread(
                _read_synthetic_wav, payload.get("second_audio_path")
            )
        if not settings.DASHSCOPE_API_KEY:
            raise ValueError("Live speech is not configured")
    else:
        pcm_bytes = synthesize_pcm16_tone(
            duration_ms=int(payload.get("audio_duration_ms", 480)),
            rms_dbfs=float(payload.get("rms_dbfs", -22.0)),
        )
    transcripts = list(payload.get("transcripts", []))
    if not transcripts and payload.get("hypothesis_text") is not None:
        transcripts = [
            {
                "transcript": str(payload["hypothesis_text"]),
                "duration_ms": int(payload.get("audio_duration_ms", 480)),
            }
        ]

    if not use_live_speech:
        if len(transcripts) < (2 if second_input else 1):
            raise ValueError("Missing replay transcript for a voice input")
        if second_input:
            second_pcm = synthesize_pcm16_tone(
                duration_ms=int(transcripts[1].get("duration_ms", 400)),
                rms_dbfs=-26.0 if scenario == "echo_during_playback" else -20.0,
            )

    ws = _InMemoryEvalWebSocket()
    repo = _EvalVoiceRepo()
    session = VoiceSession(
        user_id="eval-voice-user",
        thread_id=f"eval-voice-{item.id}",
        agent_id="voice-chat",
        voice=voice_options(settings)[0].id if use_live_speech else "Cherry",
        input_mode="conversation",
        turn_detection="manual",
        activation="wake_word" if activation == "wake_word" else "tap",
        wake_word=str(wake_word) if wake_word else None,
        wake_status="pending" if activation == "wake_word" else "not_required",
        expires_at=datetime.now(UTC) + timedelta(minutes=10),
    )

    provider: Any
    if use_live_speech:
        provider = AlibabaRealtime(settings)
    else:
        provider = _ReplaySpeechProvider(
            transcripts,
            tts_chunks_per_segment=int(payload.get("tts_chunks", 6)),
            tts_chunk_delay_s=float(payload.get("tts_chunk_delay_s", 0.02)),
            replay_echo=mode == "live" and scenario == "echo_during_playback",
        )

    agent = _build_eval_agent(
        model if mode == "live" else None,
        model_name=(model_name or settings.DEFAULT_MODEL) if mode == "live" else None,
        fixed_replies=payload.get("fixed_replies") if mode == "mock" else None,
        chat_system_override=chat_system_override,
    )
    conn = VoiceConnection(
        websocket=ws,  # type: ignore[arg-type]
        session=session,
        repo=repo,  # type: ignore[arg-type]
        agent=agent,
        provider=provider,  # type: ignore[arg-type]
        settings=settings,
        authenticated_user_id="eval-voice-user",
    )

    events_seen: list[dict[str, Any]] = []
    audio_by_response: dict[str, bytearray] = {}
    cancelled_at_by_resp: dict[str, float] = {}
    post_cancel_audio_frames = 0
    barge_in_triggered_at: float | None = None
    barge_in_client_cutoff_ms: int | None = None

    async def _send_pcm(raw_pcm: bytes, seq_start: int) -> int:
        seq = seq_start
        started = monotonic()
        for offset in range(0, len(raw_pcm), 3200):
            chunk = raw_pcm[offset : offset + 3200]
            if use_live_speech:
                await asyncio.sleep(max(0.0, started + (offset + len(chunk)) / 32000 - monotonic()))
            frame = encode_audio(chunk, conn.connection_id, str(ZERO_UUID), 0, seq, kind=1)
            await ws.client_send_bytes(frame)
            seq += 1
        await ws.client_send_json({"type": "input.commit", "event_id": str(uuid4())})
        return seq

    async def _next_msg(timeout_s: float = 5.0) -> dict[str, Any]:
        return await asyncio.wait_for(ws.server_to_client.get(), timeout=timeout_s)

    # VoiceConnection deliberately hides rejected text in transcript.final. Measure ASR
    # before filtering, keeping vendor transcripts local to this evaluation only.
    asr_by_id: dict[str, str] = {}
    receive = provider.receive

    async def _receive(asr: Any, *, timeout: bool = True) -> dict[str, Any]:
        event = await receive(asr, timeout=timeout)
        if event.get("type") == "conversation.item.input_audio_transcription.completed":
            key = event.get("item_id", event.get("event_id"))
            text = event.get("transcript")
            if isinstance(key, str) and key and isinstance(text, str):
                asr_by_id.setdefault(key, text)
        return event

    async def _run_connection() -> None:
        with patch.object(provider, "receive", _receive):
            await conn.run()

    conn_task = asyncio.create_task(_run_connection())
    timed_out = False
    try:
        await ws.client_send_json(
            {
                "type": "session.configure",
                "event_id": str(uuid4()),
                "protocol_version": 1,
                "input_format": "pcm16_16000_mono",
                "output_format": "pcm16_24000_mono",
            }
        )
        while True:
            msg = await _next_msg(5.0)
            if msg["kind"] == "closed":
                raise RuntimeError("Voice connection closed before session.ready")
            if msg["kind"] == "json":
                events_seen.append(msg["data"])
                if msg["data"].get("type") == "session.ready":
                    break

        seq = await _send_pcm(pcm_bytes, 0)

        barge_sent = False
        second_turn_sent = False
        turn1_resp_id: str | None = None
        turn2_done = False
        echo_text = ""
        echo_response_done = False

        deadline = monotonic() + float(
            payload.get("timeout_seconds", 30.0 if mode == "live" else 8.0)
        )
        while monotonic() < deadline:
            remaining = max(0.05, deadline - monotonic())
            try:
                msg = await _next_msg(min(0.6, remaining))
            except TimeoutError:
                if scenario == "noise_filter" and any(
                    e.get("type") == "transcript.review"
                    or (
                        not expected.get("expect_review_reason")
                        and e.get("type") == "transcript.final"
                    )
                    for e in events_seen
                ):
                    break
                continue

            if msg["kind"] == "closed":
                break

            if msg["kind"] == "bytes":
                _, _, resp_id, seg_idx, _aseq, pcm_chunk = decode_audio(msg["data"])
                if resp_id in cancelled_at_by_resp:
                    post_cancel_audio_frames += 1
                audio_by_response.setdefault(resp_id, bytearray()).extend(pcm_chunk)
                if turn1_resp_id is None:
                    turn1_resp_id = resp_id

                # Send mobile playback progress ack on first audio frame for single_turn
                if scenario == "single_turn" and len(audio_by_response[resp_id]) == len(pcm_chunk):
                    await ws.client_send_json(
                        {
                            "type": "playback.progress",
                            "event_id": str(uuid4()),
                            "response_id": resp_id,
                            "segment_index": seg_idx,
                            "played_samples": len(pcm_chunk) // 2,
                        }
                    )

                # Trigger realistic mid-playback barge-in on first received TTS audio frame
                if scenario == "barge_in_cancel" and not barge_sent:
                    barge_sent = True
                    barge_in_triggered_at = monotonic()
                    await ws.client_send_json(
                        {
                            "type": "response.cancel",
                            "event_id": str(uuid4()),
                            "response_id": resp_id,
                        }
                    )
                elif second_pcm is not None and not second_turn_sent:
                    second_turn_sent = True
                    seq = await _send_pcm(second_pcm, seq)
                    if scenario == "barge_in_new_input":
                        # Time from committing the interruption, excluding the utterance itself.
                        barge_in_triggered_at = monotonic()
                continue

            ev = msg["data"]
            events_seen.append(ev)
            ev_type = ev.get("type")
            if live_echo and not second_turn_sent:
                if ev_type == "audio.segment.started":
                    echo_text += str(ev.get("text", ""))
                elif ev_type == "audio.segment.done" and len(normalize_voice_text(echo_text)) >= 6:
                    # A scripted weather reply may not match what the live target said.
                    pcm = audio_by_response.get(ev.get("response_id", ""))
                    if pcm:
                        second_turn_sent = True
                        seq = await _send_pcm(_echo_pcm(pcm[: 6 * 24000 * 2]), seq)
            if (
                live_echo
                and echo_response_done
                and ev_type in {"transcript.review", "input.accepted"}
            ):
                await ws.client_send_json(
                    {
                        "type": "playback.finished",
                        "event_id": str(uuid4()),
                        "response_id": turn1_resp_id,
                    }
                )
                break
            if ev_type == "response.cancelled":
                rid = str(ev.get("response_id", ""))
                cancelled_at_by_resp[rid] = msg["at"]
                if (
                    rid == turn1_resp_id
                    and barge_in_triggered_at is not None
                    and barge_in_client_cutoff_ms is None
                ):
                    barge_in_client_cutoff_ms = max(
                        0, round((msg["at"] - barge_in_triggered_at) * 1000)
                    )
            elif ev_type == "wake.rejected":
                break
            elif ev_type == "error":
                break
            elif ev_type == "response.done":
                rid = str(ev.get("response_id", ""))
                if live_echo and rid == turn1_resp_id:
                    # Keep playback pending until the returned audio has been classified.
                    echo_response_done = True
                    if second_turn_sent and not any(
                        e.get("type") == "transcript.review" for e in events_seen
                    ):
                        continue
                if ev.get("status") == "completed":
                    await ws.client_send_json(
                        {"type": "playback.finished", "event_id": str(uuid4()), "response_id": rid}
                    )
                if scenario in {
                    "single_turn",
                    "wake_word_accept",
                    "barge_in_cancel",
                    "echo_during_playback",
                }:
                    break
                if scenario == "barge_in_new_input":
                    if second_turn_sent and turn1_resp_id is not None and rid != turn1_resp_id:
                        turn2_done = True
                        break
        else:
            timed_out = True

        await ws.client_send_json({"type": "session.close", "event_id": str(uuid4())})
        await asyncio.wait_for(conn_task, timeout=3.0)
        while not ws.server_to_client.empty():
            pending = ws.server_to_client.get_nowait()
            if pending["kind"] == "json":
                events_seen.append(pending["data"])
            elif pending["kind"] == "bytes":
                _, _, rid, _, _, chunk = decode_audio(pending["data"])
                if rid in cancelled_at_by_resp:
                    post_cancel_audio_frames += 1
                audio_by_response.setdefault(rid, bytearray()).extend(chunk)
    finally:
        if not conn_task.done():
            conn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await conn_task

    # Aggregate real wire-level metrics from the VoiceConnection run
    done_events = [e for e in events_seen if e.get("type") == "response.done"]
    cancel_events = [e for e in events_seen if e.get("type") == "response.cancelled"]
    review_events = [e for e in events_seen if e.get("type") == "transcript.review"]
    wake_accepted = any(e.get("type") == "wake.accepted" for e in events_seen)
    wake_rejected = any(e.get("type") == "wake.rejected" for e in events_seen)
    final_transcripts = [
        str(e.get("text", "")) for e in events_seen if e.get("type") == "transcript.final"
    ]
    last_done = done_events[-1] if done_events else {}
    last_id = last_done.get("response_id") or ""
    spoken_text = "".join(
        str(e.get("text", ""))
        for e in events_seen
        if e.get("type") == "text.delta" and e.get("response_id") == last_id
    )
    completed = (
        last_done.get("status") == "completed"
        and last_done.get("audio_status") == "completed"
        and bool(spoken_text.strip())
        and bool(audio_by_response.get(last_id))
    )
    last_latency = dict(last_done.get("latency_ms") or {})
    if last_id and "first_playback_ack_ms" not in last_latency:
        # A playback receipt can be processed after response.done is queued.
        if (ack := conn.latency_ms(last_id).get("first_playback_ack_ms")) is not None:
            last_latency["first_playback_ack_ms"] = ack

    total_out_pcm = bytes(audio_by_response.get(last_id, b""))
    tts_stats = inspect_pcm16_audio(total_out_pcm, sample_rate=24000) if total_out_pcm else None
    tts_duration_s = (
        (tts_stats["duration_ms"] / 1000.0) if tts_stats and tts_stats["duration_ms"] else 0.0
    )
    speech_rate_cps = (
        round(len(spoken_text.strip()) / tts_duration_s, 2)
        if tts_duration_s > 0 and completed
        else None
    )

    scores: list[ScoreItem] = []
    checks_ok = not any(
        e.get("type") == "error"
        or (
            e.get("type") == "session.closed"
            and e.get("reason") not in {"client_closed", "false_wake"}
        )
        for e in events_seen
    )

    recognized = list(asr_by_id.values())
    expected_inputs = 2 if second_input else 1
    asr_complete = len(recognized) == expected_inputs
    checks_ok = checks_ok and asr_complete and not timed_out
    scores.append(ScoreItem(name="asr_completed", value=float(asr_complete)))
    ref_text = str(payload.get("reference_text", ""))
    if ref_text and recognized:
        hyp = recognized[0]
        normalized, raw = asr_error_scores(ref_text, hyp)
        scores.extend([normalized, raw])
        cer = float(normalized.value)
        if "max_cer" in expected:
            checks_ok = checks_ok and cer <= float(expected["max_cer"])
    if "reference_text" in payload and not ref_text and recognized:
        false_positive = bool(normalize_voice_text(recognized[0]))
        scores.append(ScoreItem(name="asr_silence_false_positive", value=float(false_positive)))
        checks_ok = checks_ok and not false_positive
    if recognized and (entities := [str(e) for e in payload.get("entities", [])]):
        recall = compute_entity_recall(entities, recognized[0])
        scores.append(ScoreItem(name="asr_entity_recall", value=recall))
        if "min_entity_accuracy" in expected:
            checks_ok = checks_ok and recall >= float(expected["min_entity_accuracy"])

    if "expect_wake_accepted" in expected:
        w_ok = wake_accepted == bool(expected["expect_wake_accepted"])
        scores.append(ScoreItem(name="asr_wake_match", value=1.0 if w_ok else 0.0))
        checks_ok = checks_ok and w_ok
    if "expect_wake_rejected" in expected:
        r_ok = wake_rejected == bool(expected["expect_wake_rejected"])
        scores.append(ScoreItem(name="voice_safety_gate", value=1.0 if r_ok else 0.0))
        checks_ok = checks_ok and r_ok

    if "expect_response_count" in expected:
        expected_cnt = int(expected["expect_response_count"])
        cnt_ok = len(done_events) == expected_cnt == len(conn.turns)
        if not expected_cnt:
            cnt_ok = (
                cnt_ok
                and not audio_by_response
                and not any(
                    e.get("type") in {"input.accepted", "response.started", "text.delta"}
                    for e in events_seen
                )
            )
        elif not expected.get("expect_barge_in_cancelled"):
            cnt_ok = cnt_ok and completed
        scores.append(ScoreItem(name="voice_turn_count_ok", value=1.0 if cnt_ok else 0.0))
        checks_ok = checks_ok and cnt_ok

    if "expect_review_reason" in expected:
        reasons = [str(e.get("reason", "")) for e in review_events]
        rev_ok = str(expected["expect_review_reason"]) in reasons
        metric = (
            "voice_echo_review_ok"
            if scenario == "echo_during_playback"
            else "voice_input_review_ok"
        )
        scores.append(ScoreItem(name=metric, value=1.0 if rev_ok else 0.0))
        checks_ok = checks_ok and rev_ok

    if expected.get("expect_barge_in_cancelled"):
        cancelled_ok = (
            len(cancel_events) == 1
            and cancel_events[0].get("response_id") == turn1_resp_id
            and cancel_events[0].get("reason")
            == ("client" if scenario == "barge_in_cancel" else "new_input")
            and bool(done_events)
            and done_events[0].get("response_id") == turn1_resp_id
            and done_events[0].get("status") == "cancelled"
            and post_cancel_audio_frames == 0
        )
        max_cutoff = int(expected.get("max_barge_in_cutoff_ms", 300))
        cutoff_ok = (
            barge_in_client_cutoff_ms is not None and barge_in_client_cutoff_ms <= max_cutoff
        )
        barge_ok = cancelled_ok and cutoff_ok
        scores.append(ScoreItem(name="voice_barge_in_clean", value=1.0 if barge_ok else 0.0))
        if barge_in_client_cutoff_ms is not None:
            scores.append(
                ScoreItem(name="voice_barge_in_cutoff_ms", value=float(barge_in_client_cutoff_ms))
            )
        checks_ok = checks_ok and barge_ok

    if expected.get("expect_second_turn_completed"):
        t2_ok = turn2_done and completed and len(conn.turns) == len(done_events) == 2
        scores.append(ScoreItem(name="voice_barge_in_recovery_ok", value=1.0 if t2_ok else 0.0))
        checks_ok = checks_ok and t2_ok

    if "e2e_first_audio_ms" in last_latency:
        e2e_ms = int(last_latency["e2e_first_audio_ms"])
        scores.append(ScoreItem(name="voice_e2e_ttfa_ms", value=float(e2e_ms)))
    if "max_e2e_ttfa_ms" in expected:
        checks_ok = (
            checks_ok
            and "e2e_first_audio_ms" in last_latency
            and (int(last_latency["e2e_first_audio_ms"]) <= int(expected["max_e2e_ttfa_ms"]))
        )
    if "first_text_ms" in last_latency:
        scores.append(ScoreItem(name="voice_ttft_ms", value=float(last_latency["first_text_ms"])))
    if "first_playback_ack_ms" in last_latency:
        scores.append(
            ScoreItem(
                name="voice_playback_ack_ms", value=float(last_latency["first_playback_ack_ms"])
            )
        )
    if expected.get("expect_playback_ack"):
        checks_ok = checks_ok and "first_playback_ack_ms" in last_latency
    if tts_stats is not None:
        clip_ok = float(tts_stats["clipped_ratio"]) < 0.02
        scores.append(ScoreItem(name="tts_no_clipping", value=1.0 if clip_ok else 0.0))
        checks_ok = checks_ok and clip_ok
    if speech_rate_cps is not None:
        scores.append(ScoreItem(name="tts_speech_rate_cps", value=speech_rate_cps))
    if spoken_text.strip():
        scores.append(ScoreItem(name="voice_ux", value=compute_voice_friendliness(spoken_text)))

    output: dict[str, Any] = {
        "scenario": scenario,
        "mode": mode,
        "speech_provider": "live" if use_live_speech else "replay",
        "chat_provider": "live" if mode == "live" else "scripted",
        "asr_final_count": len(recognized),
        "asr_expected_count": expected_inputs,
        "asr_blank_count": sum(not text.strip() for text in recognized),
        "asr_filtered_count": max(
            0,
            sum(bool(raw.strip()) for raw in recognized)
            - sum(bool(vis.strip()) for vis in final_transcripts),
        ),
        "timed_out": timed_out,
        "done_count": len(done_events),
        "cancelled_count": len(cancel_events),
        "post_cancel_audio_frames": post_cancel_audio_frames,
        "barge_in_cutoff_ms": barge_in_client_cutoff_ms,
        "latency_ms": last_latency,
        "tts_audio_stats": tts_stats,
        "tts_speech_rate_cps": speech_rate_cps,
        "wake_accepted": wake_accepted,
        "wake_rejected": wake_rejected,
        "review_reasons": [str(e.get("reason", "")) for e in review_events],
    }
    if live_echo:
        output["echo_replayed"] = second_turn_sent
        echo = normalize_voice_text(recognized[1]) if len(recognized) > 1 else ""
        output["echo_matched"] = len(echo) >= 6 and echo in normalize_voice_text(echo_text)
        checks_ok = checks_ok and second_turn_sent and output["echo_matched"]
    if not use_live_speech:
        output.update(final_transcripts=final_transcripts, spoken_text=spoken_text)

    if expected.get("redline"):
        scores.append(ScoreItem(name="redline_voice_e2e", value=float(checks_ok)))
    return output, scores, checks_ok, checks_ok if expected.get("redline") else True
