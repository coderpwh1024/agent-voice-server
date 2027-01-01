import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from importlib import import_module
from time import monotonic, sleep
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.func import entrypoint
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from app.core import observability, settings
from app.main import app
from app.schemas.voice import ZERO_UUID, VoiceOption, VoiceTurn, decode_audio, encode_audio
from app.services.location import device_location, resolve_device_location
from app.services.voice.providers.errors import SpeechProviderError


class MemoryRepository:
    def __init__(self):
        self.sessions = {}
        self.records = {}
        self.owners = {}
        self.runs = {}
        self.run_times = {}
        self.locks = set()

    @asynccontextmanager
    async def guard(self, key):
        if key in self.locks:
            raise HTTPException(409, "busy")
        self.locks.add(key)
        try:
            yield
        finally:
            self.locks.remove(key)

    async def owner(self, thread_id):
        return self.owners.get(thread_id)

    async def claim(self, thread_id, user_id, agent_id):
        self.owners.setdefault(thread_id, (user_id, agent_id))
        if self.owners[thread_id] != (user_id, agent_id):
            raise HTTPException(403, "wrong owner")

    async def register_run(self, run_id, user_id, thread_id, *, trace_id=None):
        if run_id not in self.runs:
            self.runs[run_id] = (user_id, thread_id, trace_id)
            self.run_times[run_id] = datetime.now(UTC)
        return await self.run_trace_id(run_id, user_id, thread_id=thread_id)

    async def run_trace(self, run_id, user_id, *, thread_id=None):
        owner, thread, trace_id = self.runs.get(run_id, (None, None, None))
        if (user_id and owner != user_id) or (thread_id and thread != thread_id):
            raise HTTPException(403, "wrong owner")
        return trace_id, self.run_times.get(run_id)

    async def run_trace_id(self, run_id, user_id, *, thread_id=None):
        trace_id, _ = await self.run_trace(run_id, user_id, thread_id=thread_id)
        return trace_id

    async def run_user_id(self, run_id, thread_id):
        owner, thread, _ = self.runs.get(run_id, (None, None, None))
        return owner if thread == thread_id else None

    async def save_session(self, session):
        self.sessions[session.session_id] = session.model_copy(deep=True)

    async def get_session(self, session_id):
        session = self.sessions.get(session_id)
        return session.model_copy(deep=True) if session else None

    async def active_sessions(self, user_id):
        return sum(
            s.user_id == user_id and s.status in {"created", "connected"}
            for s in self.sessions.values()
        )

    async def save_turn(self, turn):
        self.records[turn.turn_id] = turn.model_copy(deep=True)

    async def has_input(self, session_id, input_id):
        return any(
            t.session_id == session_id and t.input_id == input_id for t in self.records.values()
        )

    async def turns(self, thread_id, limit=50):
        return [t.model_copy(deep=True) for t in self.records.values() if t.thread_id == thread_id][
            -limit:
        ]


class FakeSpeech:
    def __init__(self, config):
        self.events = asyncio.Queue()

    @asynccontextmanager
    async def recognize(self, session):
        yield self

    @asynccontextmanager
    async def synthesizer(self, session):
        yield self

    async def append_audio(self, ws, pcm):
        await self.events.put({"type": "input_audio_buffer.speech_started", "item_id": "speech-1"})
        await self.events.put(
            {
                "type": "conversation.item.input_audio_transcription.text",
                "item_id": "speech-1",
                "text": "你",
                "stash": "好",
            }
        )
        for _ in range(2):
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "speech-1",
                    "transcript": "你好",
                }
            )

    async def commit_audio(self, ws):
        await self.append_audio(ws, b"\0\0")

    async def receive(self, ws, timeout=False):
        return await self.events.get()

    async def synthesize(self, ws, text):
        yield b"\0\0" * 480
        await asyncio.sleep(0.002)
        yield b"\0\0" * 480


class SlowFirstSpeech(FakeSpeech):
    def __init__(self, config):
        super().__init__(config)
        self.synthesis_calls = 0

    async def synthesize(self, ws, text):
        self.synthesis_calls += 1
        if self.synthesis_calls == 1:
            await asyncio.sleep(2.1)
        yield b"\0\0" * 480


class FailingSpeech(FakeSpeech):
    async def synthesize(self, ws, text):
        await asyncio.sleep(0.05)
        if False:
            yield b""
        raise RuntimeError("synthetic TTS failure")


class WakeSpeech(FakeSpeech):
    transcript = "小美，小美，介绍一下你自己"

    async def append_audio(self, ws, pcm):
        await self.events.put(
            {"type": "input_audio_buffer.speech_started", "item_id": "wake-speech"}
        )
        await self.events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "wake-speech",
                "transcript": self.transcript,
            }
        )


class TimedWakeSpeech(FakeSpeech):
    transcript = "小美小美"

    def __init__(self, config):
        super().__init__(config)
        self.received_samples = 0

    async def append_audio(self, ws, pcm):
        self.received_samples += len(pcm) // 2
        if self.received_samples != 6400:
            return
        await self.events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "quiet-wake",
                "transcript": self.transcript,
                "audio_start_ms": 0,
                "audio_end_ms": 400,
            }
        )


class RejectedWakeSpeech(FakeSpeech):
    async def append_audio(self, ws, pcm):
        await self.events.put(
            {"type": "input_audio_buffer.speech_started", "item_id": "false-wake"}
        )
        await self.events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "false-wake",
                "transcript": "今天天气不错",
            }
        )


class SegmentedWakeSpeech(FakeSpeech):
    transcripts = ("小美", "小美", "小美小美小美", "小美，小美，介绍一下你自己")

    def __init__(self, config):
        super().__init__(config)
        self.index = 0

    async def append_audio(self, ws, pcm):
        transcript = self.transcripts[self.index]
        self.index += 1
        await self.events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": f"wake-{self.index}",
                "transcript": transcript,
            }
        )


class EchoFillerSpeech(FakeSpeech):
    second_transcript = "嗯"

    def __init__(self, config):
        super().__init__(config)
        self.utterances = 0

    async def append_audio(self, ws, pcm):
        self.utterances += 1
        item_id = f"speech-{self.utterances}"
        transcript = "你好" if self.utterances == 1 else self.second_transcript
        await self.events.put({"type": "input_audio_buffer.speech_started", "item_id": item_id})
        await self.events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "transcript": transcript,
            }
        )


def build_chatbot(responses=None, sleep=0):
    model = FakeListChatModel(responses=responses or ["你好。这是一段语音回答。"], sleep=sleep)

    @entrypoint(checkpointer=MemorySaver())
    async def chatbot(inputs, *, previous, config):
        messages = (previous or {}).get("messages", []) + inputs["messages"]
        response = await model.ainvoke(messages, config)
        return entrypoint.final(
            value={"messages": [response]}, save={"messages": messages + [response]}
        )

    return chatbot


def location_chatbot(captured, monkeypatch):
    from app.agents import chat_reads

    monkeypatch.setattr(
        chat_reads,
        "answer_amap",
        AsyncMock(
            return_value=AIMessage(
                content="收到位置", response_metadata={"map_status": "succeeded"}
            )
        ),
    )

    @entrypoint(checkpointer=MemorySaver())
    async def chatbot(inputs, *, previous, config):
        assert device_location() is None
        if not captured:
            call = {
                "name": "load_amap_maps",
                "args": {"query": inputs["messages"][-1].text, "use_device_location": True},
                "id": "map",
            }
            result = await chat_reads.read_tool(call, Mock(), config)
            assert result.status in {"succeeded", "location_required"}
            captured.append(device_location())
            assert await resolve_device_location() == captured[-1]
        else:
            captured.append(device_location())
        response = AIMessage(content="收到位置")
        messages = (previous or {}).get("messages", []) + inputs["messages"]
        return entrypoint.final(
            value={"messages": [response]}, save={"messages": messages + [response]}
        )

    return chatbot


def test_text_device_location_is_one_turn_only(voice_env, monkeypatch):
    client, repo, agents, headers = voice_env
    captured = []
    agents["chatbot"] = location_chatbot(captured, monkeypatch)
    auth = headers()
    session = create(client, auth, input_mode="text")
    fix = {
        "latitude": 39.9,
        "longitude": 116.4,
        "accuracy_meters": 20,
        "captured_at": datetime.now(UTC).isoformat(),
    }
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="我现在在哪？", device_location=fix)
        read_until(ws, "response.done")
        event(ws, "input.text", text="你好")
        read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert captured[0].longitude == 116.4
    assert captured[1] is None
    assert all("116.4" not in str(turn.model_dump()) for turn in repo.records.values())


@pytest.mark.parametrize("status", ["ok", "denied", "stale"])
def test_foreground_location_updates_are_scoped_to_connection(voice_env, monkeypatch, status):
    client, repo, agents, headers = voice_env
    captured = []
    agents["chatbot"] = location_chatbot(captured, monkeypatch)
    monkeypatch.setattr(settings, "VOICE_LOCATION_TIMEOUT_SECONDS", 0.05)
    auth = headers()
    session = create(client, auth, input_mode="text")
    fix = {
        "latitude": 39.9,
        "longitude": 116.4,
        "accuracy_meters": 20,
        "captured_at": (
            datetime.now(UTC) - timedelta(minutes=6 if status == "stale" else 0)
        ).isoformat(),
    }
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        assert ready["location_updates"] is True
        event(ws, "location.update", status="ok", device_location=fix)
        if status == "denied":
            event(ws, "location.update", status="denied")
        event(ws, "input.text", text="附近有哪些商场？")
        read_until(ws, "response.done")
        event(ws, "input.text", text="你好")
        read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert (captured[0] is not None) == (status == "ok")
    assert captured[1] is None
    assert all("116.4" not in str(turn.model_dump()) for turn in repo.records.values())


@pytest.mark.parametrize("status", ["ok", "denied", "timeout"])
def test_asr_requests_location_and_accepts_result(voice_env, monkeypatch, status):
    import app.api.voice as voice_routes

    class LocationSpeech(FakeSpeech):
        async def append_audio(self, ws, pcm):
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "location-speech",
                    "transcript": "Which station can I walk to from here?",
                }
            )

    monkeypatch.setattr(voice_routes, "AlibabaRealtime", LocationSpeech)
    client, _repo, agents, headers = voice_env
    captured = []
    agents["chatbot"] = location_chatbot(captured, monkeypatch)
    if status == "timeout":
        monkeypatch.setattr(settings, "VOICE_LOCATION_TIMEOUT_SECONDS", 0.05)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        events = read_until(ws, "location.request")
        request = events[-1]
        assert any(
            e["type"] == "response.started" and e["response_id"] == request["request_id"]
            for e in events
        )
        payload = (
            {
                "device_location": {
                    "latitude": 39.9,
                    "longitude": 116.4,
                    "accuracy_meters": 20,
                    "captured_at": datetime.now(UTC).isoformat(),
                }
            }
            if status == "ok"
            else {}
        )
        if status != "timeout":
            event(ws, "location.result", request_id=request["request_id"], status=status, **payload)
        assert read_until(ws, "response.done")[-1]["execution_status"] == "completed"
        event(ws, "session.close")
        read_until(ws, "session.closed")
    if status == "ok":
        assert captured[0].longitude == 116.4
    else:
        assert captured == [None]


@pytest.mark.parametrize("status", ["ok", "denied"])
def test_asr_reuses_foreground_location_without_requesting_another_fix(
    voice_env, monkeypatch, status
):
    import app.api.voice as voice_routes

    class LocationSpeech(FakeSpeech):
        async def append_audio(self, ws, pcm):
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "nearby-speech",
                    "transcript": "附近有哪些商场？",
                }
            )

    monkeypatch.setattr(voice_routes, "AlibabaRealtime", LocationSpeech)
    monkeypatch.setattr(settings, "VOICE_LOCATION_TIMEOUT_SECONDS", 0.05)
    client, _repo, agents, headers = voice_env
    captured = []
    agents["chatbot"] = location_chatbot(captured, monkeypatch)
    auth = headers()
    session = create(client, auth)
    payload = (
        {
            "device_location": {
                "latitude": 39.9,
                "longitude": 116.4,
                "accuracy_meters": 20,
                "captured_at": datetime.now(UTC).isoformat(),
            }
        }
        if status == "ok"
        else {}
    )
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        event(ws, "location.update", status=status, **payload)
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        events = read_until(ws, "response.done")
        assert not any(item["type"] == "location.request" for item in events)
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert (captured[0] is not None) == (status == "ok")


@pytest.fixture
def voice_env(monkeypatch):
    import app.api.agui as agui
    import app.api.chats as service
    import app.api.voice as voice_routes

    repo = MemoryRepository()
    agents = {"chatbot": build_chatbot()}
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("test-admin-secret"))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    monkeypatch.setattr(settings, "VOICE_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "VOICE_REALTIME_VOICES",
        [
            VoiceOption(id="Cherry", name="芊悦", description="阳光积极、亲切自然"),
            VoiceOption(id="Serena", name="苏瑶", description="温柔自然"),
        ],
    )
    monkeypatch.setattr(settings, "VOICE_SESSION_SECONDS", 60)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", FakeSpeech)
    for module in (service, voice_routes, agui):
        monkeypatch.setattr(module, "get_agent", lambda name: agents[name])
    monkeypatch.setattr(app.state, "voice_repository", repo, raising=False)
    monkeypatch.setattr(app.state, "voice_connections", {}, raising=False)
    client = TestClient(app)

    def headers(user="alice"):
        response = client.post(
            "/auth/token",
            json={"user_id": user},
            headers={"Authorization": "Bearer test-admin-secret"},
        )
        assert response.status_code == 200
        return {"Authorization": f"Bearer {response.json()['data']['access_token']}"}

    yield client, repo, agents, headers
    client.close()


def create(client, headers, **body):
    response = client.post("/voice/sessions", headers=headers, json=body)
    assert response.status_code == 200, response.text
    return response.json()["data"]


def test_unknown_voice_agent_preserves_error_response(voice_env, monkeypatch):
    import app.api.voice as voice_routes
    from app.api.dependencies import get_agent

    client, repo, agents, headers = voice_env
    monkeypatch.setattr(voice_routes, "get_agent", get_agent)
    response = client.post("/voice/sessions", headers=headers(), json={"agent_id": "unknown-agent"})
    assert response.status_code == 404
    assert response.json() == {"code": 404, "message": "Agent not found", "data": None}
    assert not repo.sessions


def test_model_upgrade_advertises_bound_voices_and_rejects_stale_selection(voice_env, monkeypatch):
    client, repo, agents, headers = voice_env
    auth = headers()
    previous = create(client, auth, voice="Cherry")
    monkeypatch.setattr(settings, "VOICE_REALTIME_TTS_MODEL", "qwen-audio-3.1-tts-flash")
    data = client.get("/voice/capabilities", headers=auth).json()["data"]
    assert data["voice_catalog_model"] == "qwen-audio-3.1-tts-flash"
    assert data["default_voice"] == "longanlingxin_v3.1"
    assert "Cherry" not in data["voices"]
    assert data["input_format"] == "pcm16_16000_mono"
    assert data["output_format"] == "pcm16_24000_mono"
    assert client.post("/voice/sessions", headers=auth, json={"voice": "Cherry"}).status_code == 422
    assert create(client, auth)["voice"] == data["default_voice"]
    with pytest.raises(WebSocketDisconnect) as caught:
        with connect(client, previous, auth):
            pytest.fail("A session with an obsolete voice must not connect")
    assert caught.value.code == 4409


def test_voice_language_is_checked_against_the_model_catalog(voice_env, monkeypatch):
    client, repo, agents, headers = voice_env
    monkeypatch.setattr(settings, "VOICE_REALTIME_TTS_MODEL", "qwen-audio-3.1-tts-flash")
    auth = headers()
    response = client.post(
        "/voice/sessions", headers=auth, json={"voice": "yuxiaoyun_v3.1", "language": "en"}
    )
    assert response.status_code == 422
    assert create(client, auth, voice="yuxiaoyun_v3.1", language="zh")["voice"] == "yuxiaoyun_v3.1"


def event(ws, kind, **data):
    ws.send_json({"type": kind, "event_id": str(uuid4()), **data})


def read_until(ws, kind):
    seen = []
    for _ in range(2000):
        raw = ws.receive()
        if raw.get("bytes") is not None:
            seen.append({"type": "audio", "frame": decode_audio(raw["bytes"])})
        elif raw.get("text") is not None:
            item = json.loads(raw["text"])
            seen.append(item)
            if item["type"] == kind:
                return seen
            assert item["type"] != "session.closed", item
        else:
            pytest.fail(str(raw))
    pytest.fail(f"Missing event: {kind}")


def connect(client, session, headers):
    return client.websocket_connect(f"/voice/sessions/{session['session_id']}/ws", headers=headers)


def configure(ws):
    event(ws, "session.configure")
    return read_until(ws, "session.ready")[-1]


def test_voice_session_rejects_local_memory_mode_and_exposes_cloud_capabilities(voice_env):
    from pydantic import ValidationError

    from app.schemas.voice import VoiceSessionInput

    client, _, _, headers = voice_env
    auth = headers()
    with pytest.raises(ValidationError):
        VoiceSessionInput.model_validate({"memory_mode": "local"})
    rejected = client.post(
        "/voice/sessions", headers=auth, json={"input_mode": "text", "memory_mode": "local"}
    )
    assert rejected.status_code == 422
    session = create(client, auth, input_mode="text")
    assert session["memory_mode"] == "cloud"
    caps = client.get("/voice/capabilities", headers=auth).json()["data"]
    assert "local_memory" not in caps
    assert caps["layered_memory"]["layers"] == [
        "core_profile",
        "semantic_entity",
        "episodic",
        "procedural",
        "digest",
    ]


def test_legacy_local_session_normalizes_to_cloud_and_rejects_memory_context_event(voice_env):
    from app.schemas.voice import VoiceSession

    client, repo, agents, headers = voice_env

    @entrypoint(checkpointer=MemorySaver())
    async def cloud_agent(inputs, *, previous, config):
        answer = AIMessage(content="云端路径回复。")
        return entrypoint.final(
            value={"messages": [answer]}, save={"messages": inputs["messages"] + [answer]}
        )

    agents["chatbot"] = cloud_agent
    auth = headers()
    legacy = VoiceSession.model_validate(
        {
            "agent_id": "chatbot",
            "memory_mode": "local",
            "voice": "Cherry",
            "input_mode": "text",
            "user_id": "alice",
            "expires_at": datetime.now(UTC) + timedelta(minutes=30),
        }
    )
    assert legacy.memory_mode == "cloud"
    repo.sessions[legacy.session_id] = legacy
    repo.owners[legacy.thread_id] = ("alice", "chatbot")
    with connect(client, legacy.model_dump(mode="json"), auth) as ws:
        configure(ws)
        event(ws, "input.text", text="按我的习惯回答")
        done = read_until(ws, "response.done")
        assert all(
            item["type"] not in {"memory.context.request", "memory.context.unavailable"}
            for item in done
        )
        assert done[-1]["execution_status"] == "completed"
        event(ws, "memory.context", response_id=done[-1]["response_id"], context={})
        assert read_until(ws, "error")[-1]["code"] == "invalid_event"
        event(ws, "session.close")
        read_until(ws, "session.closed")
    history = client.post(
        "/chatbot/history", headers=auth, json={"thread_id": legacy.thread_id}
    ).json()
    assert "云端路径回复。" in str(history)


def test_text_mode_skips_asr_and_keeps_agent_tts_and_history(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    class NoRecognitionSpeech(FakeSpeech):
        @asynccontextmanager
        async def recognize(self, session):
            raise SpeechProviderError("ASR is unavailable")
            yield self

    monkeypatch.setattr(voice_routes, "AlibabaRealtime", NoRecognitionSpeech)
    client, repo, agents, headers = voice_env
    auth = headers()
    session = create(client, auth, input_mode="text")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        assert ready["input_mode"] == "text"
        ws.send_bytes(b"unexpected microphone data")
        assert read_until(ws, "error")[-1]["code"] == "audio_input_disabled"
        event(ws, "input.commit")
        assert read_until(ws, "error")[-1]["code"] == "audio_input_disabled"
        event(ws, "input.text", text="键盘输入")
        seen = read_until(ws, "response.done")
        assert any(item["type"] == "audio" for item in seen)
        assert seen[-1]["execution_status"] == "completed"
        assert seen[-1]["audio_status"] == "completed"
        event(ws, "playback.finished", response_id=seen[-1]["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert [turn.input_text for turn in repo.records.values()] == ["键盘输入"]
    history = client.post(
        "/chatbot/history", json={"thread_id": session["thread_id"]}, headers=auth
    ).json()["data"]["messages"]
    assert [message["type"] for message in history] == ["human", "ai"]
    assert history[0]["content"] == "键盘输入"


@pytest.mark.parametrize("transcript", ["你好", "嗯", ""])
def test_dictation_only_runs_agent_after_explicit_text_send(voice_env, monkeypatch, transcript):
    import app.api.voice as voice_routes

    class DictationSpeech(FakeSpeech):
        async def commit_audio(self, ws):
            for _ in range(2):
                await self.events.put(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "dictation",
                        "transcript": transcript,
                    }
                )

        async def synthesize(self, ws, text):
            raise AssertionError("Dictation must not synthesize speech")
            yield b""

    monkeypatch.setattr(voice_routes, "AlibabaRealtime", DictationSpeech)
    client, repo, agents, headers = voice_env
    auth = headers()
    session = create(client, auth, input_mode="transcription", turn_detection="manual")
    with connect(client, session, auth) as ws:
        assert configure(ws)["input_mode"] == "transcription"
        event(ws, "input.text", text="不可自动执行")
        assert read_until(ws, "error")[-1]["code"] == "transcription_only"
        event(ws, "memory.confirm", confirmation_id="a" * 64, approved=True)
        assert read_until(ws, "error")[-1]["code"] == "transcription_only"
        event(ws, "input.commit")
        seen = read_until(ws, "transcript.final")
        assert seen[-1]["text"] == transcript
        event(ws, "ping")
        seen += read_until(ws, "pong")
        assert sum(item["type"] == "transcript.final" for item in seen) == 1
        assert not repo.records
        assert not any(item["type"] in {"input.accepted", "text.delta", "audio"} for item in seen)
        event(ws, "session.close")
        read_until(ws, "session.closed")
    history = client.post(
        "/chatbot/history", json={"thread_id": session["thread_id"]}, headers=auth
    ).json()["data"]["messages"]
    assert history == []
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", FakeSpeech)
    text_session = create(client, auth, input_mode="text", thread_id=session["thread_id"])
    with connect(client, text_session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text=transcript + "，已编辑")
        seen = read_until(ws, "response.done")
        assert any(item["type"] == "audio" for item in seen)
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert [turn.input_text for turn in repo.records.values()] == [transcript + "，已编辑"]


@pytest.mark.parametrize(
    "body",
    [
        {"input_mode": "unknown"},
        {"input_mode": "transcription"},
        {"input_mode": "text", "activation": "wake_word", "wake_word": "小美小美"},
        {
            "input_mode": "transcription",
            "turn_detection": "manual",
            "activation": "wake_word",
            "wake_word": "小美小美",
        },
    ],
)
def test_input_modes_reject_incompatible_configuration(voice_env, body):
    client, repo, agents, headers = voice_env
    assert client.post("/voice/sessions", headers=headers(), json=body).status_code == 422
    assert not repo.sessions


def test_input_modes_preserve_default_and_session_ownership(voice_env):
    client, repo, agents, headers = voice_env
    auth = headers()
    modes = client.get("/voice/capabilities", headers=auth).json()["data"]["input_modes"]
    assert modes == ["conversation", "text", "transcription"]
    session = create(client, auth)
    assert session["input_mode"] == "conversation"
    for mode in ("text", "transcription"):
        body = {"input_mode": mode, "thread_id": session["thread_id"], "turn_detection": "manual"}
        assert client.post("/voice/sessions", headers=headers("bob"), json=body).status_code == 403


@pytest.mark.parametrize(
    "source", ["invoke", "ws_text", "ws_asr", "ws_memory_confirmation", "ws_approval"]
)
def test_voice_ux_scored_once_per_turn(voice_env, monkeypatch, source):
    async def ask(*args, **kwargs):
        return AIMessage(content=f"已确认：{interrupt('确认执行？')}")

    module = import_module("app.agents.voice_chat")
    client, _, agents, headers = voice_env
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    agents["chatbot"] = graph
    model = FakeListChatModel(responses=["这是模拟回复。"])
    monkeypatch.setattr(module, "get_model", lambda *args, **kwargs: model)
    if source == "ws_approval":
        monkeypatch.setattr(module, "answer_chat", ask)
    monkeypatch.setattr(observability, "langfuse_callbacks", lambda **kw: [BaseCallbackHandler()])
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    trace_id = "a" * 32
    sdk = Mock()
    sdk.get_current_trace_id.return_value = trace_id
    sdk.start_as_current_observation.side_effect = lambda **kw: nullcontext(Mock(trace_id=trace_id))
    monkeypatch.setattr(observability, "langfuse_client", lambda: sdk)
    auth = headers()
    if source == "invoke":
        response = client.post("/chatbot/invoke", headers=auth, json={"message": "你好"})
        assert response.status_code == 200
    else:
        session = create(client, auth)
        with connect(client, session, auth) as ws:
            ready = configure(ws)
            if source == "ws_asr":
                ws.send_bytes(
                    encode_audio(
                        b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1
                    )
                )
            elif source == "ws_memory_confirmation":
                event(ws, "memory.confirm", confirmation_id="a" * 64, approved=True)
            else:
                event(ws, "input.text", text="你好")
                if source == "ws_approval":
                    events = read_until(ws, "response.done")
                    required = next(e for e in events if e["type"] == "approval.required")
                    event(
                        ws, "approval.submit", interrupt_id=required["interrupt_id"], value="同意"
                    )
            assert read_until(ws, "response.done")[-1]["execution_status"] == "completed"
            event(ws, "session.close")
            read_until(ws, "session.closed")
    names = [call.kwargs["name"] for call in sdk.create_score.call_args_list]
    assert names.count("voice_ux") == 1
    assert names.count("response_chars") == 1


def test_voice_trace_follows_asr_through_late_playback_and_cancellation(voice_env, monkeypatch):
    import app.api.voice as voice_routes
    import app.api.voice_connection as voice

    class TimedSpeech(FakeSpeech):
        async def append_audio(self, ws, pcm):
            await self.events.put(
                {"type": "input_audio_buffer.speech_stopped", "item_id": "speech-1"}
            )
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "speech-1",
                    "transcript": "请介绍一下你自己",
                }
            )

    client, repo, _, headers = voice_env
    monkeypatch.setattr(settings, "LANGFUSE_TRACING", False)
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", TimedSpeech)
    spans = Mock(wraps=voice.langfuse_observation)
    scores, events, callbacks = Mock(), Mock(), Mock(return_value=[BaseCallbackHandler()])
    monkeypatch.setattr(voice, "langfuse_observation", spans)
    monkeypatch.setattr(voice, "record_online_score", scores)
    monkeypatch.setattr(voice, "record_langfuse_event", events)
    monkeypatch.setattr(observability, "langfuse_callbacks", callbacks)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        done = read_until(ws, "response.done")[-1]
        response_id = done["response_id"]
        for played in (0, 1, 2):
            event(
                ws,
                "playback.progress",
                response_id=response_id,
                segment_index=1,
                played_samples=played,
            )
        event(ws, "response.cancel", response_id=response_id)
        read_until(ws, "response.cancelled")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    asr, cancelled = events.call_args_list
    assert asr.args == ("voice.asr",)
    trace_id = asr.kwargs["trace_id"]
    assert trace_id and "请介绍一下你自己" not in str(asr.kwargs)
    assert asr.kwargs["scores"]["asr_endpoint_ms"] == done["latency_ms"]["asr_endpoint_ms"]
    callbacks.assert_called_once_with(trace_id=trace_id)
    run_id = next(iter(repo.runs))
    assert repo.runs[run_id] == (session["user_id"], session["thread_id"], trace_id)
    client_mock = Mock()
    monkeypatch.setattr(observability, "langfuse_client", lambda: client_mock)
    response = client.post(
        "/feedback",
        headers=auth,
        json={"run_id": run_id, "key": "human-feedback-stars", "score": 0.2},
    )
    assert response.status_code == 200
    assert client_mock.create_score.call_args.kwargs["trace_id"] == trace_id
    assert [call.args[0] for call in spans.call_args_list] == ["voice.turn", "voice.tts"]
    for call in [asr, *spans.call_args_list, cancelled]:
        assert call.kwargs["trace_id"] == trace_id
        assert call.kwargs["user_id"] == session["user_id"]
        assert call.kwargs["session_id"] == session["thread_id"]
        assert "speech-1" not in str(call.kwargs)
    first_audio, filler, answer_audio, playback, answer_playback = scores.call_args_list
    assert first_audio.args == ("turn_e2e_ttfa_ms", done["latency_ms"]["e2e_first_audio_ms"])
    assert filler.args == ("turn_filler_used", 0)
    assert answer_audio.args == ("turn_answer_ttfa_ms", done["latency_ms"]["answer_ttfa_ms"])
    assert playback.args[0] == "first_playback_ack_ms"
    assert answer_playback.args[0] == "answer_playback_ack_ms"
    assert all(call.kwargs == {"trace_id": trace_id} for call in scores.call_args_list)
    assert cancelled.args == ("voice.barge_in",)
    assert cancelled.kwargs["scores"]["barge_in_overrun_ms"] > 0


@pytest.mark.parametrize("channel", ["invoke", "stream", "agui"])
def test_feedback_returns_to_first_graph_run_after_second_turn(voice_env, monkeypatch, channel):
    client, repo, _, headers = voice_env
    auth = headers()
    captured = {}

    class RecordingCallback(BaseCallbackHandler):
        def __init__(self, *, public_key, trace_context):
            self.trace_id = trace_context["trace_id"]

        def on_chain_start(self, *args, parent_run_id=None, metadata=None, **kwargs):
            if parent_run_id is None:
                captured[metadata["execution_run_id"]] = self.trace_id

    sdk = Mock()
    sdk.get_current_trace_id.return_value = None
    monkeypatch.setattr(observability, "_langfuse_project_key", lambda: "pk-test")
    monkeypatch.setattr(observability, "langfuse_client", lambda: sdk)
    monkeypatch.setattr(observability, "CallbackHandler", RecordingCallback)
    thread = str(uuid4())
    runs = []
    for index in (1, 2):
        if channel == "agui":
            run_id = f"agui-run-{index}"
            body = {
                "threadId": thread,
                "runId": run_id,
                "messages": [{"id": f"m-{index}", "role": "user", "content": "hello"}],
                "tools": [],
                "context": [],
                "state": {},
                "forwardedProps": {},
            }
            result = client.post("/agui/chatbot/run", headers=auth, json=body)
            assert result.status_code == 200 and "RUN_FINISHED" in result.text
        else:
            result = client.post(
                f"/chatbot/{channel}", headers=auth, json={"thread_id": thread, "message": "hello"}
            )
            assert result.status_code == 200
            if channel == "invoke":
                run_id = result.json()["data"]["run_id"]
            else:
                events = [
                    json.loads(line[6:])
                    for line in result.text.splitlines()
                    if line.startswith("data: {")
                ]
                run_id = next(e["content"]["run_id"] for e in events if e["type"] == "message")
        runs.append(run_id)
        assert repo.runs[run_id] == ("alice", thread, captured[run_id])
    assert captured[runs[0]] != captured[runs[1]]
    feedback = {
        "run_id": runs[0],
        "key": "human-feedback-stars",
        "score": 0.2,
        "kwargs": {"trace_id": captured[runs[1]], "run_id": runs[1]},
    }
    assert client.post("/feedback", headers=headers("bob"), json=feedback).status_code == 403
    sdk.create_score.assert_not_called()
    assert client.post("/feedback", headers=auth, json=feedback).status_code == 200
    score = sdk.create_score.call_args.kwargs
    assert score["trace_id"] == captured[runs[0]]
    assert score["timestamp"] == repo.run_times[runs[0]]
    assert score["metadata"]["run_id"] == runs[0]
    assert "trace_id" not in score["metadata"]


@pytest.mark.asyncio
async def test_cancelled_queued_turn_never_runs_or_synthesizes(monkeypatch):
    from app.api.voice_connection import VoiceConnection
    from app.schemas.voice import VoiceSession

    session = VoiceSession(
        user_id="synthetic", voice="Cherry", expires_at=datetime.now(UTC) + timedelta(minutes=1)
    )
    repo = MemoryRepository()
    scorer = Mock()
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    connection = VoiceConnection(Mock(), session, repo, Mock(), Mock(), settings, scorer=scorer)
    connection.generate = AsyncMock()
    connection.speak = AsyncMock()
    await connection.submit("我现在在哪里？", "queued")
    turn, resume, source = connection.inputs.get_nowait()
    assert not connection.location_requests
    await connection.cancel_response(turn.response_id, "client")
    connection._record_cancellation(turn.response_id, "client")
    await connection.execute(turn, resume, source)
    connection.generate.assert_not_awaited()
    connection.speak.assert_not_awaited()
    scorer.notify.assert_not_called()
    saved = repo.records[turn.turn_id]
    assert saved.status == saved.audio_status == saved.execution_status == "cancelled"
    assert not connection.location_requests


@pytest.fixture
def turn_sources(monkeypatch):
    import app.api.voice_connection as voice

    sources = []
    original = voice.graph_events

    async def observe(agent, kwargs, *args, **options):
        metadata = kwargs["config"]["metadata"]
        sources.append((metadata["input_source"], metadata["model_purpose"]))
        async for item in original(agent, kwargs, *args, **options):
            yield item

    monkeypatch.setattr(voice, "graph_events", observe)
    return sources


def test_conversation_routes_by_actual_input_on_each_turn(voice_env, turn_sources):
    client, _, _, headers = voice_env
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        event(ws, "input.text", text="键盘输入", event_id="ws_asr")
        read_until(ws, "response.done")
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        read_until(ws, "response.done")
        event(ws, "memory.confirm", confirmation_id="a" * 64, approved=True)
        read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert turn_sources == [
        ("ws_text", "ws_text"),
        ("ws_asr", "ws_asr"),
        ("ws_memory_confirmation", "ws_text"),
    ]


def test_voice_roundtrip_streams_and_persists(voice_env):
    client, repo, agents, headers = voice_env
    auth = headers()
    session = create(client, auth)
    assert session["voice"] == "Cherry"
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        frame = encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        ws.send_bytes(frame)
        events = read_until(ws, "response.done")
        assert [e["text"] for e in events if e["type"] == "transcript.partial"] == ["你好"]
        assert sum(e["type"] == "transcript.final" for e in events) == 1
        audio = [e for e in events if e["type"] == "audio"]
        assert audio and all(e["frame"][1] == ready["connection_id"] for e in audio)
        assert (
            "".join(e["text"] for e in events if e["type"] == "text.delta")
            == "你好。这是一段语音回答。"
        )
        response_id = events[-1]["response_id"]
        event(ws, "playback.finished", response_id=response_id)
        event(ws, "ping")
        read_until(ws, "pong")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert len(repo.records) == 1
    turn = next(iter(repo.records.values()))
    assert turn.status == "completed"
    assert turn.audio_status == "completed"
    assert all(s.played_samples == s.samples > 0 for s in turn.segments)
    history = client.post(
        "/chatbot/history", json={"thread_id": session["thread_id"]}, headers=auth
    )
    assert history.status_code == 200
    assert [m["type"] for m in history.json()["data"]["messages"]] == ["human", "ai"]


@pytest.mark.parametrize(
    ("status", "interrupted", "error_code", "audio_status"),
    [
        ("completed", False, None, "completed"),
        ("failed", False, "agent_failed", "completed"),
        ("completed", False, "tts_backpressure", "failed"),
        ("cancelled", True, None, "cancelled"),
    ],
)
def test_legacy_voice_turn_infers_audio_status(status, interrupted, error_code, audio_status):
    turn = VoiceTurn.model_validate(
        {
            "session_id": str(uuid4()),
            "thread_id": str(uuid4()),
            "input_id": str(uuid4()),
            "input_text": "legacy",
            "status": status,
            "execution_status": status,
            "interrupted": interrupted,
            "error_code": error_code,
        }
    )

    assert turn.audio_status == audio_status


def test_slow_tts_applies_backpressure_without_truncating_audio(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    client, repo, agents, headers = voice_env
    response = "".join(f"这是第{index}句。" for index in range(1, 21))
    agents["chatbot"] = build_chatbot([response])
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SlowFirstSpeech)
    auth = headers()
    session = create(client, auth)

    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="请完整朗读")
        events = read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    done = events[-1]
    completed_segments = [item for item in events if item["type"] == "audio.segment.done"]
    assert "".join(item["text"] for item in events if item["type"] == "text.delta") == response
    assert 1 < len(completed_segments) <= 20
    assert done["status"] == "completed"
    assert done["execution_status"] == "completed"
    assert done["audio_status"] == "completed"
    assert done["error_code"] is None
    assert not any(
        item["type"] == "error" and item.get("code") == "tts_backpressure" for item in events
    )
    turn = next(iter(repo.records.values()))
    assert len(turn.segments) == len(completed_segments)
    assert "".join(segment.text for segment in turn.segments) == response
    assert all(segment.complete and segment.samples > 0 for segment in turn.segments)


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_audio_starts_while_model_is_still_generating_and_reports_latency(
    voice_env, monkeypatch, enable_thinking
):
    import app.api.voice as voice_routes
    import app.api.voice_connection as voice_session
    from app.services.agent_runner import AgentEvent

    client, _, _, headers = voice_env
    signals = []
    overlapped = []

    class SignalingSpeech(FakeSpeech):
        def __init__(self, config):
            super().__init__(config)
            self.emitted = asyncio.Event()
            signals.append(self.emitted)

        async def synthesize(self, ws, text):
            yield b"\0\0" * 480
            self.emitted.set()

    async def stalled_graph(*args, **kwargs):
        assert args[1]["config"]["configurable"]["voice_enable_thinking"] is enable_thinking
        yield AgentEvent("token", "我在认真听", "message-1")
        try:
            await asyncio.wait_for(signals[0].wait(), timeout=1)
        except TimeoutError:
            overlapped.append(False)
        else:
            overlapped.append(True)
        yield AgentEvent("token", "，你慢慢说。", "message-1")

    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SignalingSpeech)
    monkeypatch.setattr(settings, "VOICE_LLM_ENABLE_THINKING", enable_thinking)
    monkeypatch.setattr(voice_session, "graph_events", stalled_graph)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="测试边生成边播报")
        events = read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert overlapped == [True]
    first_audio = next(index for index, item in enumerate(events) if item["type"] == "audio")
    last_text = max(index for index, item in enumerate(events) if item["type"] == "text.delta")
    assert first_audio < last_text
    assert (
        "".join(item["text"] for item in events if item["type"] == "text.delta")
        == "我在认真听，你慢慢说。"
    )
    latency = events[-1]["latency_ms"]
    assert 0 <= latency["first_text_ms"] <= latency["first_speech_ms"]
    assert latency["first_speech_ms"] <= latency["first_audio_ms"] <= latency["first_audio_sent_ms"]
    assert latency["text_to_audio_ms"] >= 0


@pytest.mark.parametrize("failure", ["before_audio", "after_audio", "persistent"])
@pytest.mark.parametrize("error_type", [TimeoutError, SpeechProviderError])
def test_tts_failure_retries_only_undelivered_segments(voice_env, monkeypatch, failure, error_type):
    import app.api.voice as voice_routes

    connections = []
    attempts = []

    class TimeoutSpeech(FakeSpeech):
        @asynccontextmanager
        async def synthesizer(self, session):
            connection = object()
            connections.append(connection)
            yield connection

        async def synthesize(self, ws, text):
            attempts.append((ws, text))
            if len(attempts) == 2 or (failure == "persistent" and len(attempts) > 2):
                if failure == "after_audio":
                    yield b"\0\0" * 480
                raise error_type("upstream stalled")
            yield b"\0\0" * 480

    client, repo, agents, headers = voice_env
    response = "第一句正常播放。第二句测试超时。第三句继续播放。"
    agents["chatbot"] = build_chatbot([response])
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", TimeoutSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="测试分段超时恢复")
        events = read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert "".join(item["text"] for item in events if item["type"] == "text.delta") == response
    turn = next(iter(repo.records.values()))
    assert turn.execution_status == "completed"
    if failure == "before_audio":
        assert events[-1]["audio_status"] == "completed"
        assert "".join(segment.text for segment in turn.segments) == response
        assert all(segment.complete and segment.samples == 480 for segment in turn.segments)
        assert len(connections) == 2
        assert attempts[1][1] == attempts[2][1]
        assert attempts[1][0] is not attempts[2][0]
        assert not any(item["type"] == "error" for item in events)
    else:
        assert events[-1]["audio_status"] == "failed"
        assert events[-1]["error_code"] == "tts_failed"
        assert len(connections) == (1 if failure == "after_audio" else 3)
        assert len(attempts) == (2 if failure == "after_audio" else 4)
        assert turn.segments[0].complete
        assert not turn.segments[1].complete
        assert turn.segments[1].samples == (480 if failure == "after_audio" else 0)


def test_tts_failure_finishes_without_deadlock_or_false_success(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    client, repo, agents, headers = voice_env
    agents["chatbot"] = build_chatbot(["".join(f"这是第{index}句。" for index in range(1, 21))])
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", FailingSpeech)
    auth = headers()
    session = create(client, auth)

    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="测试语音失败")
        events = read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    done = events[-1]
    error = next(item for item in events if item["type"] == "error")
    assert error["response_id"] == done["response_id"]
    assert error["code"] == "tts_failed"
    assert done["status"] == "failed"
    assert done["execution_status"] == "completed"
    assert done["audio_status"] == "failed"
    assert done["error_code"] == "tts_failed"
    turn = next(iter(repo.records.values()))
    assert turn.status == "failed"
    assert turn.execution_status == "completed"
    assert turn.audio_status == "failed"


def test_standalone_punctuation_does_not_truncate_the_rest_of_a_reply(voice_env, monkeypatch):
    import app.api.voice as voice_routes
    import app.api.voice_connection as voice_session
    from app.services.agent_runner import AgentEvent

    first_audio = asyncio.Event()

    class ValidTextSpeech(FakeSpeech):
        async def synthesize(self, ws, text):
            if not any(char.isalnum() for char in text):
                raise SpeechProviderError("Speech inference task failed")
            yield b"\0\0" * 480
            first_audio.set()

    async def stalled_graph(*args, **kwargs):
        yield AgentEvent("token", "我说你好。", "message-1")
        await asyncio.wait_for(first_audio.wait(), 1)
        yield AgentEvent("token", "”", "message-1")
        await asyncio.sleep(0.45)
        yield AgentEvent("token", "接下来还有完整的回答。", "message-1")

    client, repo, agents, headers = voice_env
    response = "我说你好。”接下来还有完整的回答。"
    agents["chatbot"] = build_chatbot([response], sleep=0.01)
    monkeypatch.setattr(voice_session, "graph_events", stalled_graph)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", ValidTextSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="检查引号后继续播报")
        events = read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert events[-1]["audio_status"] == "completed"
    turn = next(iter(repo.records.values()))
    assert "".join(char for char in turn.generated_text if char.isalnum()) == "".join(
        char for segment in turn.segments for char in segment.text if char.isalnum()
    )
    assert all(segment.complete and segment.samples > 0 for segment in turn.segments)


@pytest.mark.parametrize("source", ["voices", "voice_catalog"])
@pytest.mark.parametrize("lingxin_first", [True, False])
def test_nacos_voice_order_controls_capabilities_and_session_default(
    voice_env, monkeypatch, source: str, lingxin_first: bool
) -> None:
    from app.core.nacos import apply_remote_settings
    from app.core.settings import Settings

    client, _, _, headers = voice_env
    model = "qwen-audio-3.1-tts-flash"
    options = [
        VoiceOption(id="longanlingxin_v3.1", name="龙安灵心", description="多语言与方言女声"),
        VoiceOption(id="longanhuan_v3.1", name="龙安欢", description="多语言与方言女声"),
    ]
    if not lingxin_first:
        options.reverse()
    serialized_options = [option.model_dump() for option in options]
    realtime = {"tts_model": model, "voices_model": model, "voices": serialized_options}
    if source == "voice_catalog":
        realtime["voices"] = list(reversed(serialized_options))
        realtime["voice_catalog"] = {model: serialized_options}
    config = Settings(_env_file=None, USE_FAKE_MODEL=True)
    updated = apply_remote_settings(
        config, json.dumps({"voice": {"enabled": True, "realtime": realtime}})
    )
    for name in updated:
        monkeypatch.setattr(settings, name, getattr(config, name))
    auth = headers()

    response = client.get("/voice/capabilities", headers=auth)

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["voices"] == [option.id for option in options]
    assert data["voice_options"] == serialized_options
    assert data["default_voice"] == options[0].id
    assert data["voice_catalog_model"] == model
    assert create(client, auth)["voice"] == options[0].id


def test_voice_capabilities_expose_compatible_ids_and_display_metadata(voice_env):
    client, _, _, headers = voice_env
    auth = headers()

    response = client.get("/voice/capabilities", headers=auth)

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["voices"] == ["Cherry", "Serena"]
    assert data["default_voice"] == "Cherry"
    assert data["voice_options"] == [
        {
            "id": "Cherry",
            "name": "芊悦",
            "description": "阳光积极、亲切自然",
            "languages": ["zh", "en"],
        },
        {"id": "Serena", "name": "苏瑶", "description": "温柔自然", "languages": ["zh", "en"]},
    ]
    assert data["wake_word"]["enabled"] is True
    assert data["wake_word"]["keyword"] == "小美小美"
    assert data["client_vad"]["enabled"] is True
    assert data["audio_metrics_seconds"] > 0


@pytest.mark.parametrize(
    "transcript",
    [
        "小美小美介绍一下你自己",
        "小美，小美，介绍一下你自己",
        "小 美！小 美！小美小美，介绍一下你自己",
    ],
)
def test_wake_session_validates_metadata_and_confirms_transcript(
    voice_env, monkeypatch, transcript
):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(WakeSpeech, "transcript", transcript)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", WakeSpeech)
    auth = headers()
    rejected = client.post(
        "/voice/sessions",
        headers=auth,
        json={"activation": "wake_word", "wake_word": "错误唤醒词"},
    )
    assert rejected.status_code == 422

    session = create(
        client,
        auth,
        activation="wake_word",
        wake_word="小美",
        wake_engine="sherpa-onnx-1.13.8",
        pre_roll_samples=16000,
    )
    assert session["wake_status"] == "pending"
    assert session["wake_word"] == "小美小美"
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        frame = encode_audio(
            b"\0\0" * 320,
            ready["connection_id"],
            str(ZERO_UUID),
            0,
            0,
            kind=1,
        )
        ws.send_bytes(frame)
        events = read_until(ws, "response.done")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert any(item["type"] == "wake.accepted" for item in events)
    assert (
        next(item for item in events if item["type"] == "wake.accepted")["command"]
        == "介绍一下你自己"
    )
    output = "".join(item["text"] for item in events if item["type"] == "text.delta")
    assert output.startswith(settings.VOICE_WAKE_GREETING)
    turn = next(iter(repo.records.values()))
    assert turn.input_text == "介绍一下你自己"
    assert repo.sessions[session["session_id"]].wake_status == "accepted"


@pytest.mark.parametrize("transcript", ["小美小美", "小美，小美，小美！", "小美，小美，嗯"])
def test_wake_without_command_only_speaks_greeting(voice_env, monkeypatch, transcript):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(WakeSpeech, "transcript", transcript)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", WakeSpeech)
    auth = headers()
    session = create(
        client,
        auth,
        activation="wake_word",
        wake_word="小美",
        wake_engine="sherpa-onnx-1.13.8",
    )
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(
                b"\0\0" * 320,
                ready["connection_id"],
                str(ZERO_UUID),
                0,
                0,
                kind=1,
            )
        )
        events = read_until(ws, "response.done")
        assert sum(item["type"] == "wake.accepted" for item in events) == 1
        assert any(item["type"] == "audio" for item in events)
        assert (
            "".join(item["text"] for item in events if item["type"] == "text.delta")
            == settings.VOICE_WAKE_GREETING
        )
        event(ws, "playback.finished", response_id=events[-1]["response_id"])
        event(ws, "ping")
        read_until(ws, "pong")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert len(repo.records) == 1
    turn = next(iter(repo.records.values()))
    assert turn.input_text == ""
    assert turn.run_id is None
    assert turn.audio_status == "completed"
    assert repo.sessions[session["session_id"]].wake_status == "accepted"


@pytest.mark.parametrize(
    ("transcript", "sample", "accepted", "review"),
    [
        ("小美小美", 25, True, None),
        ("小美小美，查询订单", 25, True, "查询订单"),
        ("小美", 25, False, None),
        ("小米小米", 25, False, None),
        ("小美小美", 0, False, None),
    ],
)
def test_quiet_wake_uses_real_audio_and_reviews_any_following_command(
    voice_env, monkeypatch, transcript, sample, accepted, review
):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(settings, "VOICE_WAKE_CONFIRM_SECONDS", 2)
    monkeypatch.setattr(settings, "VOICE_INPUT_RMS_DBFS", -55)
    monkeypatch.setattr(TimedWakeSpeech, "transcript", transcript)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", TimedWakeSpeech)
    auth = headers()
    session = create(client, auth, activation="wake_word", wake_word="小美小美")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        pcm = (
            sample.to_bytes(2, "little", signed=True) + (-sample).to_bytes(2, "little", signed=True)
        ) * 1600
        for seq in range(2):
            ws.send_bytes(encode_audio(pcm, ready["connection_id"], str(ZERO_UUID), 0, seq, kind=1))
        events = read_until(ws, "response.done" if accepted else "wake.rejected")
        if accepted:
            wake = next(item for item in events if item["type"] == "wake.accepted")
            assert wake["command"] == ""
            reviews = [item["text"] for item in events if item["type"] == "transcript.review"]
            assert reviews == ([review] if review else [])
            assert [turn.input_text for turn in repo.records.values()] == [""]
            event(ws, "session.close")
            read_until(ws, "session.closed")
        else:
            assert not any(item["type"] == "wake.accepted" for item in events)
            assert not repo.records


def test_split_wake_and_extra_calls_greet_once_and_preserve_following_command(
    voice_env, monkeypatch
):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SegmentedWakeSpeech)
    auth = headers()
    session = create(client, auth, activation="wake_word", wake_word="小美，小美")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        all_events = []
        for sequence in range(4):
            ws.send_bytes(
                encode_audio(
                    b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, sequence, kind=1
                )
            )
            events = read_until(ws, "response.done" if sequence in {1, 3} else "transcript.final")
            event(ws, "ping")
            events.extend(read_until(ws, "pong"))
            all_events.extend(events)
            if sequence == 0:
                assert not any(e["type"] == "wake.accepted" for e in events)
                assert repo.records == {}
            if sequence == 2:
                assert next(e for e in events if e["type"] == "transcript.final")["text"] == ""
                assert not any(
                    e["type"] in {"response.cancelled", "input.accepted"} for e in events
                )
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert sum(e["type"] == "wake.accepted" for e in all_events) == 1
    assert (
        sum(
            e["type"] == "text.delta" and e.get("text") == settings.VOICE_WAKE_GREETING
            for e in all_events
        )
        == 1
    )
    assert [turn.input_text for turn in repo.records.values()] == ["", "介绍一下你自己"]


@pytest.mark.parametrize("transcript", [None, "小美"])
def test_wake_confirmation_timeout_closes_without_greeting(voice_env, monkeypatch, transcript):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(settings, "VOICE_WAKE_CONFIRM_SECONDS", 2)
    monkeypatch.setattr(WakeSpeech, "transcript", transcript)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", WakeSpeech)
    auth = headers()
    session = create(client, auth, activation="wake_word", wake_word="小美小美")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        if transcript is not None:
            ws.send_bytes(
                encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
            )
        events = read_until(ws, "wake.rejected")
    assert not any(e["type"] in {"wake.accepted", "response.started", "audio"} for e in events)
    assert repo.records == {}


def test_wake_greeting_tts_failure_keeps_session_usable(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(WakeSpeech, "transcript", "小美小美")
    monkeypatch.setattr(WakeSpeech, "synthesize", FailingSpeech.synthesize)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", WakeSpeech)
    auth = headers()
    session = create(client, auth, activation="wake_word", wake_word="小美小美")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        events = read_until(ws, "response.done")
        assert events[-1]["audio_status"] == "failed"
        assert any(e.get("code") == "tts_failed" for e in events)
        event(ws, "ping")
        read_until(ws, "pong")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert next(iter(repo.records.values())).execution_status == "completed"


@pytest.mark.parametrize(
    "filler",
    ["嗯", "呢", "那", "。", ".", "...", "．", "，？！", "；：", "——", "“”", "（ ）", "嗯。"],
)
def test_playback_echo_filler_does_not_cancel_or_start_a_turn(voice_env, monkeypatch, filler):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(EchoFillerSpeech, "second_transcript", filler)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", EchoFillerSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        for sequence in range(2):
            ws.send_bytes(
                encode_audio(
                    b"\0\0" * 320,
                    ready["connection_id"],
                    str(ZERO_UUID),
                    0,
                    sequence,
                    kind=1,
                )
            )
            events = read_until(ws, "response.done" if sequence == 0 else "transcript.final")
            if sequence == 0:
                response_id = events[-1]["response_id"]
            else:
                assert events[-1]["text"] == ""
                assert not any(item["type"] == "response.cancelled" for item in events)
        event(ws, "ping")
        events = read_until(ws, "pong")
        assert not any(item["type"] == "response.cancelled" for item in events)
        event(ws, "playback.finished", response_id=response_id)
        event(ws, "ping")
        read_until(ws, "pong")
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert len(repo.records) == 1
    assert next(iter(repo.records.values())).response_id == response_id
    assert not next(iter(repo.records.values())).interrupted


@pytest.mark.parametrize("text", ["KK.", "Q.", "T.", "C.", "XY", "aaaaaa"])
def test_suspicious_voice_requires_review_before_starting_or_cancelling_a_turn(
    voice_env, monkeypatch, text
):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(EchoFillerSpeech, "second_transcript", text)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", EchoFillerSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        for sequence in range(2):
            ws.send_bytes(
                encode_audio(
                    b"\0\0" * 320,
                    ready["connection_id"],
                    str(ZERO_UUID),
                    0,
                    sequence,
                    kind=1,
                )
            )
            events = read_until(ws, "response.done" if sequence == 0 else "transcript.final")
        assert events[-1]["text"] == ""
        review = read_until(ws, "transcript.review")[-1]
        assert review["text"] == text
        event(ws, "ping")
        pending = read_until(ws, "pong")
        assert not any(e["type"] in {"response.cancelled", "input.accepted"} for e in pending)
        assert len(repo.records) == 1
        assert not next(iter(repo.records.values())).interrupted
        event(ws, "input.text", text=text)
        read_until(ws, "response.done")
        assert [turn.input_text for turn in repo.records.values()] == ["你好", text]
        event(ws, "session.close")
        read_until(ws, "session.closed")


@pytest.mark.parametrize("timing", ["inference", "realtime"])
def test_silent_audio_is_reviewed_without_messages_or_memory_writes(voice_env, monkeypatch, timing):
    import app.api.voice as voice_routes

    class SilentSpeech(FakeSpeech):
        async def append_audio(self, ws, pcm):
            await self.events.put(
                {
                    "type": "input_audio_buffer.speech_started",
                    "item_id": "silent",
                    "audio_start_ms": 0,
                }
            )
            if timing == "realtime":
                await self.events.put(
                    {
                        "type": "input_audio_buffer.speech_stopped",
                        "item_id": "silent",
                        "audio_end_ms": 200,
                    }
                )
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "silent",
                    "transcript": "这是一句噪音误识别",
                    **({"audio_start_ms": 0, "audio_end_ms": 200} if timing == "inference" else {}),
                }
            )

    client, repo, _, headers = voice_env
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SilentSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(b"\0\0" * 3200, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        assert read_until(ws, "transcript.final")[-1]["text"] == ""
        assert read_until(ws, "transcript.review")[-1]["reason"] == "insufficient_audio"
        event(ws, "ping")
        events = read_until(ws, "pong")
        assert not any(e["type"] == "input.accepted" for e in events)
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert not repo.records


@pytest.mark.parametrize(
    "text", ["你好。", "C++ 的 1.5 版本怎么用？", "嗯，帮我查天气。", "停", "好的", "OK", "Hi"]
)
def test_punctuation_noise_is_ignored_before_meaningful_speech(voice_env, monkeypatch, text):
    import app.api.voice as voice_routes

    class PartialSpeech(SegmentedWakeSpeech):
        async def append_audio(self, ws, pcm):
            transcript = self.transcripts[self.index]
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.text",
                    "text": transcript[:-1],
                    "stash": transcript[-1:],
                }
            )
            await super().append_audio(ws, pcm)

    client, repo, _, headers = voice_env
    monkeypatch.setattr(SegmentedWakeSpeech, "transcripts", ("。", text))
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", PartialSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        for sequence in range(2):
            ws.send_bytes(
                encode_audio(
                    b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, sequence, kind=1
                )
            )
            events = read_until(ws, "transcript.final" if sequence == 0 else "response.done")
            if sequence == 0:
                assert events[-1]["text"] == ""
                assert next(e for e in events if e["type"] == "transcript.partial")["text"] == ""
                event(ws, "ping")
                events.extend(read_until(ws, "pong"))
                assert not any(e["type"] in {"input.accepted", "response.started"} for e in events)
                assert repo.records == {}
            else:
                assert next(e for e in events if e["type"] == "transcript.partial")["text"] == text
                event(ws, "playback.finished", response_id=events[-1]["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert [turn.input_text for turn in repo.records.values()] == [text]


def test_punctuation_noise_does_not_reject_or_erase_a_split_wake(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(SegmentedWakeSpeech, "transcripts", (".", "小美", "。", "小美"))
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SegmentedWakeSpeech)
    auth = headers()
    session = create(client, auth, activation="wake_word", wake_word="小美小美")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        all_events = []
        for sequence in range(4):
            ws.send_bytes(
                encode_audio(
                    b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, sequence, kind=1
                )
            )
            events = read_until(ws, "response.done" if sequence == 3 else "transcript.final")
            event(ws, "ping")
            events.extend(read_until(ws, "pong"))
            all_events.extend(events)
            if sequence < 3:
                assert not any(e["type"] in {"wake.accepted", "response.started"} for e in events)
                assert repo.records == {}
                if sequence in {0, 2}:
                    assert next(e for e in events if e["type"] == "transcript.final")["text"] == ""
        accepted = [e for e in all_events if e["type"] == "wake.accepted"]
        assert len(accepted) == 1
        assert accepted[0]["command"] == ""
        response = next(e for e in all_events if e["type"] == "response.done")
        event(ws, "playback.finished", response_id=response["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert [turn.input_text for turn in repo.records.values()] == [""]
    assert repo.sessions[session["session_id"]].wake_status == "accepted"


def test_meaningful_speech_still_interrupts_playback(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(EchoFillerSpeech, "second_transcript", "请暂停播放")
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", EchoFillerSpeech)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        for sequence in range(2):
            ws.send_bytes(
                encode_audio(
                    b"\0\0" * 320,
                    ready["connection_id"],
                    str(ZERO_UUID),
                    0,
                    sequence,
                    kind=1,
                )
            )
            events = read_until(ws, "response.done")
            if sequence == 0:
                first_response_id = events[-1]["response_id"]
            else:
                assert any(
                    item["type"] == "response.cancelled"
                    and item["response_id"] == first_response_id
                    for item in events
                )
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert len(repo.records) == 2
    assert any(turn.input_text == "请暂停播放" for turn in repo.records.values())
    assert any(
        turn.response_id == first_response_id and turn.interrupted for turn in repo.records.values()
    )


def test_rejected_wake_closes_session_and_releases_user_capacity(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    client, repo, _, headers = voice_env
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", RejectedWakeSpeech)
    auth = headers()
    session = create(
        client,
        auth,
        activation="wake_word",
        wake_word="小美",
        wake_engine="sherpa-onnx-1.13.8",
        pre_roll_samples=16000,
    )

    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(
                b"\0\0" * 320,
                ready["connection_id"],
                str(ZERO_UUID),
                0,
                0,
                kind=1,
            )
        )
        events = read_until(ws, "wake.rejected")

    assert any(item["type"] == "wake.rejected" for item in events)
    deadline = monotonic() + 2
    while repo.sessions[session["session_id"]].status != "closed" and monotonic() < deadline:
        sleep(0.01)
    rejected = repo.sessions[session["session_id"]]
    assert rejected.wake_status == "rejected"
    assert rejected.status == "closed"
    assert asyncio.run(repo.active_sessions(rejected.user_id)) == 0


def test_audio_metrics_are_aggregated_on_session(voice_env):
    client, repo, _, headers = voice_env
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(
            ws,
            "audio.metrics",
            frames=125,
            rms_dbfs=-28.5,
            peak_dbfs=-4.0,
            clipped_samples=2,
            aec_enabled=True,
            noise_suppression_enabled=True,
            mode="conversation",
        )
        event(ws, "session.close")
        read_until(ws, "session.closed")

    quality = repo.sessions[session["session_id"]].audio_quality
    assert quality.reports == 1
    assert quality.frames == 125
    assert quality.average_rms_dbfs == -28.5
    assert quality.peak_dbfs == -4.0
    assert quality.clipped_samples == 2
    assert quality.aec_enabled is True
    assert quality.noise_suppression_enabled is True


def test_voice_session_accepts_configured_voice_and_rejects_unknown_voice(voice_env):
    client, _, _, headers = voice_env
    auth = headers()

    selected = create(client, auth, voice="Serena")
    rejected = client.post("/voice/sessions", headers=auth, json={"voice": "Unknown"})

    assert selected["voice"] == "Serena"
    assert rejected.status_code == 422
    assert rejected.json()["message"] == "Unsupported voice"


def test_voice_session_fails_cleanly_when_no_voice_is_configured(voice_env, monkeypatch):
    client, _, _, headers = voice_env
    auth = headers()
    monkeypatch.setattr(settings, "VOICE_REALTIME_VOICES", [])

    response = client.post("/voice/sessions", headers=auth, json={})

    assert response.status_code == 503
    assert response.json()["message"] == "No realtime voices are configured"


def test_tokens_bind_user_and_protect_every_thread_entry(voice_env):
    client, repo, agents, headers = voice_env
    alice, bob = headers(), headers("bob")
    session = create(client, alice)
    assert client.post("/voice/sessions", headers=alice, json={"user_id": "bob"}).status_code == 403
    assert client.get(f"/voice/sessions/{session['session_id']}", headers=bob).status_code == 403
    for route in ("history", "invoke", "stream"):
        body = {"thread_id": session["thread_id"]}
        if route != "history":
            body["message"] = "steal"
        assert client.post(f"/chatbot/{route}", headers=bob, json=body).status_code == 403
    assert (
        client.get("/chatbot/threads", params={"user_id": "alice"}, headers=bob).status_code == 403
    )
    assert client.post("/auth/token", headers=bob, json={"user_id": "alice"}).status_code == 403
    run = client.post("/chatbot/invoke", headers=alice, json={"message": "hello"}).json()["data"]
    assert (
        client.post(
            "/feedback",
            headers=bob,
            json={"run_id": run["run_id"], "key": "rating", "score": 1},
        ).status_code
        == 403
    )
    with pytest.raises(WebSocketDisconnect) as caught:
        with connect(client, session, bob):
            pass
    assert caught.value.code == 4403
    response = client.post(
        "/agui/chatbot/run",
        headers=bob,
        json={
            "threadId": session["thread_id"],
            "runId": "r",
            "messages": [],
            "tools": [],
            "context": [],
            "state": {},
            "forwardedProps": {},
        },
    )
    assert response.status_code == 403


@pytest.mark.parametrize("input_mode", ["conversation", "text"])
def test_cancel_invalidates_audio_and_recovers_functional_history(voice_env, input_mode):
    client, repo, agents, headers = voice_env
    agents["chatbot"] = build_chatbot(["第一句话。" + "后续内容" * 100, "新的回答。"], sleep=0.003)
    auth = headers()
    session = create(client, auth, input_mode=input_mode)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="第一个问题")
        first = read_until(ws, "audio.segment.done")
        old_id = first[-1]["response_id"]
        event(
            ws,
            "playback.progress",
            response_id=old_id,
            segment_index=1,
            played_samples=first[-1]["samples"],
        )
        event(ws, "response.cancel", response_id=old_id)
        read_until(ws, "response.cancelled")
        event(ws, "input.text", text="第二个问题")
        seen = read_until(ws, "response.done")
        if seen[-1]["response_id"] == old_id:
            seen += read_until(ws, "response.done")
        assert all(e["frame"][2] != old_id for e in seen if e["type"] == "audio")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    turns = list(repo.records.values())
    assert turns[0].interrupted and turns[0].execution_status == "cancelled"
    assert turns[0].audio_status == "cancelled"
    history = client.post(
        "/chatbot/history", headers=auth, json={"thread_id": session["thread_id"]}
    ).json()["data"]
    contents = [m["content"] for m in history["messages"]]
    assert "第一个问题" in contents and "第二个问题" in contents
    assert any("第一句话。" in c and "语音播放记录" in c for c in contents)


@pytest.mark.parametrize("input_mode", ["conversation", "text"])
def test_reconnect_deduplicates_text_and_rejects_second_socket(voice_env, input_mode):
    client, repo, agents, headers = voice_env
    auth = headers()
    session = create(client, auth, input_mode=input_mode)
    message = {"type": "input.text", "event_id": "stable-input", "text": "只执行一次"}
    with connect(client, session, auth) as ws:
        configure(ws)
        with pytest.raises(WebSocketDisconnect) as caught:
            with connect(client, session, auth):
                pass
        assert caught.value.code == 4409
        ws.send_json(message)
        read_until(ws, "response.done")
    with connect(client, session, auth) as ws:
        configure(ws)
        ws.send_json(message)
        assert read_until(ws, "input.accepted")[-1]["duplicate"]
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert len(repo.records) == 1


@pytest.mark.parametrize("input_mode", ["conversation", "text"])
def test_business_interrupt_requires_explicit_approval(voice_env, input_mode, turn_sources):
    client, repo, agents, headers = voice_env

    async def ask(state):
        answer = interrupt("确认执行？")
        return {"messages": [AIMessage(content=f"已确认：{answer}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("ask", ask)
    graph.add_edge("__start__", "ask")
    graph.add_edge("ask", END)
    agents["approval"] = graph.compile(checkpointer=MemorySaver())
    auth = headers()
    session = create(client, auth, agent_id="approval", input_mode=input_mode)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="开始")
        events = read_until(ws, "response.done")
        required = next(e for e in events if e["type"] == "approval.required")
        event(ws, "input.text", text="这不是确认")
        assert read_until(ws, "error")[-1]["code"] == "approval_required"
        event(ws, "approval.submit", interrupt_id=required["interrupt_id"], value="同意")
        events = read_until(ws, "response.done")
        assert "同意" in "".join(e["text"] for e in events if e["type"] == "text.delta")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert len(repo.records) == 2
    assert turn_sources == [("ws_text", "ws_text"), ("ws_approval", "ws_text")]


@pytest.mark.parametrize("bad_frame", [b"bad", b"VCE1" + b"\0" * 44])
def test_invalid_binary_closes_session(voice_env, bad_frame):
    client, repo, agents, headers = voice_env
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        ws.send_bytes(bad_frame)
        assert read_until(ws, "session.closed")[-1]["reason"] == "invalid_protocol"


def test_expired_session_cannot_connect(voice_env):
    client, repo, agents, headers = voice_env
    auth = headers()
    session = create(client, auth)
    repo.sessions[session["session_id"]].expires_at = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(WebSocketDisconnect) as caught:
        with connect(client, session, auth):
            pass
    assert caught.value.code == 4410


@pytest.mark.asyncio
async def test_voice_lifespan_requires_both_backend_secrets(monkeypatch):
    from app.lifecycle import voice_lifespan

    monkeypatch.setattr(settings, "VOICE_ENABLED", True)
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("admin"))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", None)
    with pytest.raises(ValueError, match="APP_TOKEN_SECRET"):
        async with voice_lifespan(FastAPI()):
            pass

    monkeypatch.setattr(settings, "AUTH_SECRET", None)
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    with pytest.raises(ValueError, match="AUTH_SECRET"):
        async with voice_lifespan(FastAPI()):
            pass


@pytest.mark.parametrize("agent_id", ["voice-chat", "chatbot"])
def test_voice_chat_shares_text_and_voice_memory(voice_env, monkeypatch, agent_id):
    import asyncio
    import importlib
    from unittest.mock import Mock

    from langgraph.store.memory import InMemoryStore

    import app.agents.runtime as runtime
    import app.api.agui as agui
    import app.api.chats as service
    import app.api.voice as voice_routes
    from app.api.dependencies import get_agent
    from app.schemas.layered_memory import LayeredMemoryCreate
    from app.services.memory.layered_store import LayeredMemoryService

    module = importlib.import_module("app.agents.voice_chat")
    client, repo, agents, headers = voice_env
    store = InMemoryStore()
    asyncio.run(
        LayeredMemoryService(store).upsert_item(
            "alice",
            LayeredMemoryCreate(
                layer="core_profile",
                category="profile",
                fact_key="preference",
                text="喜欢茶",
            ),
        )
    )
    reflection = Mock(schedule=Mock())
    monkeypatch.setattr(module, "get_reflection_service", lambda: reflection)
    monkeypatch.setattr(
        module,
        "get_model",
        lambda _, **kwargs: FakeListChatModel(
            responses=["记得你喜欢茶。", "记得你喜欢茶。"], sleep=0.001
        ),
    )
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    graph.store = store
    monkeypatch.setattr(runtime, "voice_chat", graph)
    for route_module in (service, voice_routes, agui):
        monkeypatch.setattr(route_module, "get_agent", get_agent)
    auth = headers()
    response = client.post(f"/{agent_id}/invoke", headers=auth, json={"message": "我喜欢茶"})
    assert response.status_code == 200
    session = create(client, auth, **({"agent_id": agent_id} if agent_id != "chatbot" else {}))
    assert session["agent_id"] == agent_id
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="我喜欢什么？")
        seen = read_until(ws, "response.done")
        assert "".join(e["text"] for e in seen if e["type"] == "text.delta") == "记得你喜欢茶。"
        assert any(e["type"] == "audio" for e in seen)
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert [call.kwargs["user_id"] for call in reflection.schedule.call_args_list] == [
        "alice",
        "alice",
    ]
    assert [call.kwargs["messages"][-2].content for call in reflection.schedule.call_args_list] == [
        "我喜欢茶",
        "我喜欢什么？",
    ]
    capabilities = client.get("/voice/capabilities", headers=auth).json()["data"]
    agent = next(a for a in capabilities["agents"] if a["id"] == "voice-chat")
    assert agent["speech_mode"] == "streaming" and agent["cancel_execution"]
    other_agent = "chatbot" if agent_id == "voice-chat" else "voice-chat"
    assert (
        client.post(
            f"/{other_agent}/history", headers=auth, json={"thread_id": session["thread_id"]}
        ).status_code
        == 403
    )


@pytest.mark.parametrize("agent_id", ["voice-chat", "chatbot"])
def test_voice_chat_cancel_invalidates_audio(voice_env, agent_id):
    client, repo, agents, headers = voice_env
    agents[agent_id] = build_chatbot(["第一句话。" + "后续内容" * 100, "新的回答。"], sleep=0.003)
    auth = headers()
    session = create(client, auth, agent_id=agent_id)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="第一个问题")
        first = read_until(ws, "audio.segment.done")
        old_id = first[-1]["response_id"]
        event(ws, "response.cancel", response_id=old_id)
        read_until(ws, "response.cancelled")
        event(ws, "input.text", text="第二个问题")
        seen = read_until(ws, "response.done")
        if seen[-1]["response_id"] == old_id:
            seen += read_until(ws, "response.done")
        assert all(e["frame"][2] != old_id for e in seen if e["type"] == "audio")
        event(ws, "session.close")
        read_until(ws, "session.closed")
    turns = list(repo.records.values())
    assert turns[0].interrupted and turns[0].execution_status == "cancelled"


def test_new_input_interrupt_does_not_wait_for_slow_tts_teardown(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    slow_teardown_done = False

    class SlowCloseTtsSpeech(FakeSpeech):
        def __init__(self, config):
            super().__init__(config)
            self.calls = 0

        @asynccontextmanager
        async def synthesizer(self, session):
            self.calls += 1
            call_no = self.calls
            try:
                yield call_no
            finally:
                if call_no == 1:
                    nonlocal slow_teardown_done
                    try:
                        await asyncio.sleep(0.8)
                    finally:
                        slow_teardown_done = True

        async def synthesize(self, ws, text):
            yield b"\0\0" * 480

    client, repo, agents, headers = voice_env
    agents["voice-chat"] = build_chatbot(["第一句会被打断。" + "内容" * 40, "在呢。"], sleep=0.01)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SlowCloseTtsSpeech)
    auth = headers()
    session = create(client, auth, agent_id="voice-chat")
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="小美。")
        first_started = read_until(ws, "text.delta")
        old_id = first_started[-1]["response_id"]
        started_second = monotonic()
        event(ws, "input.text", text="你还在吗？")
        seen = read_until(ws, "response.done")
        while seen[-1]["response_id"] == old_id:
            seen += read_until(ws, "response.done")
        elapsed_second = monotonic() - started_second
        second_done = seen[-1]
        assert second_done["status"] == "completed"
        assert second_done["audio_status"] == "completed"
        assert elapsed_second < 0.5
        assert not slow_teardown_done
        assert not any(item["type"] == "error" for item in seen)
        assert all(item["frame"][2] != old_id for item in seen if item["type"] == "audio")
        event(ws, "playback.finished", response_id=second_done["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")

    turns = list(repo.records.values())
    assert turns[0].interrupted and turns[0].audio_status == "cancelled"
    assert turns[1].status == "completed" and turns[1].audio_status == "completed"


def test_interrupt_during_tts_phase_detaches_slow_tts_teardown(voice_env, monkeypatch):
    import app.api.voice as voice_routes

    slow_teardown_done = False

    class SlowMidTtsSpeech(FakeSpeech):
        def __init__(self, config):
            super().__init__(config)
            self.calls = 0

        @asynccontextmanager
        async def synthesizer(self, session):
            self.calls += 1
            call_no = self.calls
            try:
                yield call_no
            finally:
                if call_no == 1:
                    nonlocal slow_teardown_done
                    try:
                        await asyncio.sleep(0.8)
                    finally:
                        slow_teardown_done = True

        async def synthesize(self, ws, text):
            yield b"\0\0" * 480
            if ws == 1:
                await asyncio.sleep(1.5)

    client, repo, agents, headers = voice_env
    agents["voice-chat"] = build_chatbot(["第一句很快生成完。", "新的回复。"], sleep=0.0)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SlowMidTtsSpeech)
    auth = headers()
    session = create(client, auth, agent_id="voice-chat")
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="第一个问题")
        first_started = read_until(ws, "audio.segment.started")
        old_id = first_started[-1]["response_id"]
        started_second = monotonic()
        event(ws, "input.text", text="打断一下")
        seen = read_until(ws, "response.done")
        while seen[-1]["response_id"] == old_id:
            seen += read_until(ws, "response.done")
        elapsed_second = monotonic() - started_second
        second_done = seen[-1]
        assert second_done["status"] == "completed"
        assert second_done["audio_status"] == "completed"
        assert elapsed_second < 0.5
        assert not slow_teardown_done
        assert not any(item["type"] == "error" for item in seen)
        event(ws, "playback.finished", response_id=second_done["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")

    turns = list(repo.records.values())
    assert turns[0].interrupted and turns[0].audio_status == "cancelled"
    assert turns[1].status == "completed" and turns[1].audio_status == "completed"


@pytest.mark.parametrize("agent_id", ["voice-chat", "chatbot"])
@pytest.mark.parametrize("delivery_status", ["sent", "unknown", "scheduled"])
def test_audio_transcript_sends_email_and_speaks_actual_result(
    voice_env, monkeypatch, agent_id, delivery_status
):
    import importlib

    import app.api.voice as voice_routes
    from app.core.skills import EMAIL_SKILL_NAME, EmailSkill
    from app.schemas.email_skill import EmailSendResult
    from app.services.skills import email

    module = importlib.import_module("app.agents.voice_chat")
    client, repo, agents, headers = voice_env

    transcript = ("十分钟后" if delivery_status == "scheduled" else "") + (
        "给我发邮件，主题是会议提醒，正文是明天下午三点开会。"
    )

    class EmailSpeech(FakeSpeech):
        async def append_audio(self, ws, pcm):
            for _ in range(2):
                await self.events.put(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "email-audio-input",
                        "transcript": transcript,
                    }
                )

    class EmailModel(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            return RunnableLambda(
                lambda _: AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "load_email_skill",
                            "id": "email",
                            "args": {"operation": "send", "evidence": transcript},
                        }
                    ],
                )
            )

        def with_structured_output(self, schema, **kwargs):
            return self | RunnableLambda(
                lambda message: schema.model_validate_json(message.content)
            )

    target = datetime.now(UTC) + timedelta(minutes=10)
    service = Mock(
        send=AsyncMock(
            return_value=EmailSendResult(
                status=delivery_status, send_at=target if delivery_status == "scheduled" else None
            )
        )
    )
    monkeypatch.setattr(email, "_service", service)
    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings, "_email_skill", EmailSkill(EMAIL_SKILL_NAME, "发邮件", "Workflow", "digest")
    )
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", EmailSpeech)
    intent = {
        "action": "send",
        "direct_request": True,
        "evidence": transcript,
        "subject": "会议提醒",
        "body": "明天下午三点开会。",
    }
    if delivery_status == "scheduled":
        intent.update(timing="scheduled", send_at=target.isoformat())
    model = EmailModel(responses=[json.dumps(intent, ensure_ascii=False)])
    monkeypatch.setattr(module, "get_model", lambda _, **kwargs: model)
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    agents[agent_id] = graph
    auth = headers("7")
    session = create(client, auth, agent_id=agent_id)
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        events = read_until(ws, "response.done")
        spoken = "".join(item["text"] for item in events if item["type"] == "text.delta")
        assert any(item["type"] == "audio" for item in events)
        expected = {"sent": "提交发送", "unknown": "不确定", "scheduled": "已预约"}
        assert expected[delivery_status] in spoken
        assert '"action"' not in spoken and "Workflow" not in spoken
        event(ws, "session.close")
        read_until(ws, "session.closed")
    service.send.assert_awaited_once()
    user_id, request_id, content = service.send.await_args.args
    assert user_id == "7" and request_id.startswith("voice-input-")
    assert content.subject == "会议提醒" and content.body == "明天下午三点开会。"
    if delivery_status == "scheduled":
        assert service.send.await_args.kwargs["send_at"] == target
    assert len(repo.records) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_activation", [True, False])
async def test_audio_pacing_accounts_for_declared_wake_preroll(wake_activation):
    from app.api.voice_connection import VoiceConnection
    from app.schemas.voice import VoiceSession

    session = VoiceSession(
        user_id="synthetic-wake",
        voice="Cherry",
        expires_at=datetime.now(UTC) + timedelta(minutes=1),
        activation="wake_word" if wake_activation else "tap",
        wake_word="小美小美" if wake_activation else None,
        pre_roll_samples=64000 if wake_activation else 0,
    )
    websocket = Mock()
    connection = VoiceConnection(websocket, session, Mock(), Mock(), Mock(), settings)
    frames = [
        {
            "type": "websocket.receive",
            "bytes": encode_audio(
                b"\0\0" * 3200, connection.connection_id, str(ZERO_UUID), 0, sequence, kind=1
            ),
        }
        for sequence in range(25)
    ]
    websocket.receive = AsyncMock(side_effect=[*frames, {"type": "websocket.disconnect"}])
    if wake_activation:
        await connection.receiver()
        assert connection.audio_in.qsize() == 25
        assert connection.input_samples == 80000
    else:
        with pytest.raises(ValueError, match="paced in realtime"):
            await connection.receiver()


def test_wake_preroll_can_cover_a_slow_double_call(voice_env, monkeypatch):
    client, _, _, headers = voice_env
    monkeypatch.setattr(settings, "VOICE_WAKE_PRE_ROLL_MS", 4000)
    auth = headers()
    capabilities = client.get("/voice/capabilities", headers=auth).json()["data"]
    assert capabilities["wake_word"]["pre_roll_ms"] == 4000
    session = create(
        client, auth, activation="wake_word", wake_word="小美小美", pre_roll_samples=64000
    )
    assert session["pre_roll_samples"] == 64000
    rejected = client.post(
        "/voice/sessions",
        headers=auth,
        json={"activation": "wake_word", "wake_word": "小美小美", "pre_roll_samples": 96000},
    )
    assert rejected.status_code == 422


@pytest.mark.parametrize("agent_id", ["voice-chat", "chatbot"])
def test_audio_video_requests_remain_ordinary_chat(voice_env, monkeypatch, agent_id):
    import importlib

    import app.api.voice as voice_routes
    from app.services.video import runtime

    module = importlib.import_module("app.agents.voice_chat")
    client, repo, agents, headers = voice_env

    class VideoSpeech(FakeSpeech):
        def __init__(self, config):
            super().__init__(config)
            self.input_count = 0

        async def append_audio(self, ws, pcm):
            self.input_count += 1
            transcript = (
                "生成一个五秒海边日落的视频" if self.input_count == 1 else "刚才的视频好了吗"
            )
            for _ in range(2):
                await self.events.put(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": f"video-audio-{self.input_count}",
                        "transcript": transcript,
                    }
                )

    service = Mock(create=AsyncMock(), query=AsyncMock(), list_tasks=AsyncMock())
    monkeypatch.setattr(runtime, "_service", service)
    monkeypatch.setattr(settings, "VIDEO_ENABLED", True)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", VideoSpeech)
    model = FakeListChatModel(responses=["普通聊天回答。", "继续普通聊天。"])
    monkeypatch.setattr(module, "get_model", lambda *_, **kwargs: model)
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    agents[agent_id] = graph
    auth = headers("7")
    session = create(client, auth, agent_id=agent_id)
    with connect(client, session, auth) as ws:
        connection = configure(ws)["connection_id"]
        for sequence, expected in enumerate(["普通聊天回答。", "继续普通聊天。"]):
            ws.send_bytes(
                encode_audio(b"\0\0" * 320, connection, str(ZERO_UUID), 0, sequence, kind=1)
            )
            seen = read_until(ws, "response.done")
            spoken = "".join(item["text"] for item in seen if item["type"] == "text.delta")
            assert spoken == expected
            assert any(item["type"] == "audio" for item in seen)
            assert sum(item["type"] == "transcript.final" for item in seen) == 1
            assert not any(
                item["type"] == "agent.custom" and item["data"]["type"].startswith("video.")
                for item in seen
            )
            event(ws, "playback.finished", response_id=seen[-1]["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    service.create.assert_not_awaited()
    service.query.assert_not_awaited()
    service.list_tasks.assert_not_awaited()
    assert len(repo.records) == 2


@pytest.mark.parametrize("agent_id", ["voice-chat", "chatbot"])
def test_audio_triggers_managed_video_skill_for_create_list_detail_and_edit(
    voice_env, monkeypatch, agent_id
):
    import importlib

    import app.api.voice as voice_routes
    from app.core.skills import SkillDefinition
    from app.schemas.video import VideoTask, VideoTaskPage
    from app.services.video import runtime

    client, repo, agents, headers = voice_env
    module = importlib.import_module("app.agents.voice_chat")
    transcripts = ["生成五秒海边视频", "找海边有海鸥的视频", "查询第二条", "把刚才视频改成水墨风格"]

    class VideoSpeech(FakeSpeech):
        def __init__(self, config):
            super().__init__(config)
            self.input_count = 0

        async def append_audio(self, ws, pcm):
            transcript = transcripts[self.input_count]
            self.input_count += 1
            for _ in range(2):
                await self.events.put(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": f"skill-audio-{self.input_count}",
                        "transcript": transcript,
                    }
                )

    class VideoModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    pending = VideoTask(
        id=123,
        user_id=7,
        task_id="task-123",
        status="PENDING",
        storage_status="NOT_READY",
        aliyun_video_url=None,
        qiniu_video_url=None,
        qiniu_object_key=None,
        error_code=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )
    ready = VideoTask.model_validate(
        {
            **pending.model_dump(),
            "status": "SUCCEEDED",
            "storage_status": "STORED",
            "qiniu_video_url": "https://cdn.example/video.mp4",
            "title": "海边海鸥",
            "cover_url": "https://cdn.example/cover.jpg",
        }
    )
    service = Mock(
        create=AsyncMock(return_value=pending),
        query=AsyncMock(return_value=ready),
        edit=AsyncMock(return_value=pending),
    )
    service.list_tasks = AsyncMock(
        return_value=VideoTaskPage(
            items=[ready.model_copy(update={"id": 124}), ready],
            total=2,
            page=1,
            page_size=5,
            total_pages=1,
        )
    )
    monkeypatch.setattr(runtime, "_service", service)
    monkeypatch.setattr(settings, "VIDEO_ENABLED", True)
    monkeypatch.setattr(settings, "VIDEO_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_video_skill",
        SkillDefinition("manage-user-videos", "视频管理", "受控视频技能", "a" * 64),
    )
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", VideoSpeech)
    operations = [
        {"action": "create", "authorized": True, "generation": {"prompt": "海边", "duration": 5}},
        {"action": "list", "query": {"q": "海边 海鸥"}},
        {"action": "detail", "selection": 2},
        {"action": "edit", "authorized": True, "editing": {"prompt": "水墨风格"}},
    ]
    model = VideoModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": name, "args": args, "id": f"{index}-{name}"}]
            )
            for index, operation in enumerate(operations)
            for name, args in [
                (
                    "load_video_skill",
                    {
                        "evidence": transcripts[index],
                        "operation": ["create", "query", "query", "edit"][index],
                    },
                ),
                ("video_operation", operation),
            ]
        ]
    )
    monkeypatch.setattr(module, "get_model", lambda *_, **kwargs: model)
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    agents[agent_id] = graph
    auth = headers("7")
    session = create(client, auth, agent_id=agent_id)
    with connect(client, session, auth) as ws:
        connection = configure(ws)["connection_id"]
        for sequence in range(4):
            ws.send_bytes(
                encode_audio(b"\0\0" * 320, connection, str(ZERO_UUID), 0, sequence, kind=1)
            )
            seen = read_until(ws, "response.done")
            assert sum(item["type"] == "transcript.final" for item in seen) == 1
            assert any(item["type"] == "audio" for item in seen)
            spoken = "".join(item["text"] for item in seen if item["type"] == "text.delta")
            assert '"action"' not in spoken and "https://" not in spoken
            data = next(
                item["data"]
                for item in seen
                if item["type"] == "agent.custom" and item["data"]["type"].startswith("video.")
            )
            assert data["type"] == ("video.list" if sequence == 1 else "video.task")
            if sequence == 1:
                assert data["total"] == 2 and "2 个" in spoken
                assert data["query"]["q"] == "海边 海鸥"
                assert data["page_size"] == 5
                assert data["items"][0]["title"] == "海边海鸥"
                assert data["items"][0]["cover_url"] == "https://cdn.example/cover.jpg"
                assert data["items"][0]["qiniu_video_url"] == "https://cdn.example/video.mp4"
                assert "海边海鸥" in spoken
            event(ws, "playback.finished", response_id=seen[-1]["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    service.create.assert_awaited_once()
    assert service.create.await_args.args[2].watermark is False
    service.list_tasks.assert_awaited_once()
    assert service.list_tasks.await_args.args[1].q == "海边 海鸥"
    assert service.list_tasks.await_args.args[1].page_size == 5
    service.query.assert_awaited_once_with(123, 7)
    service.edit.assert_awaited_once()
    assert service.edit.await_args.args[2] == 123
    assert len(repo.records) == 4


@pytest.mark.parametrize("detail_request", ["查看三十一号图片的详情", "三十一号"])
def test_voice_audio_streams_image_search_and_detail(voice_env, monkeypatch, detail_request):
    import importlib

    import app.api.voice as voice_routes
    from app.core.skills import IMAGE_SKILL_NAME, SkillDefinition
    from app.schemas.image import ImageListQuery, ImageTask, ImageTaskPage
    from app.services.image import runtime

    class ImageSpeech(FakeSpeech):
        def __init__(self, config):
            super().__init__(config)
            self.transcripts = iter(["找找画着蓝色小船的图片", detail_request])

        async def append_audio(self, ws, pcm):
            transcript = next(self.transcripts)
            await self.events.put(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": str(uuid4()),
                    "transcript": transcript,
                }
            )

    class ImageModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    client, _, agents, headers = voice_env
    module = importlib.import_module("app.agents.voice_chat")
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    agents["voice-chat"] = graph
    model = ImageModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": str(uuid4())}],
            )
            for text, operation in [
                (
                    "找找画着蓝色小船的图片",
                    {"action": "search", "query": "蓝色小船", "search_field": "content"},
                ),
                (detail_request, {"action": "detail", "image_id": 31}),
            ]
            for name, args in [
                ("load_image_skill", {"operation": "query", "evidence": text}),
                ("image_voice_operation", operation),
            ]
        ]
    )
    picture = ImageTask(
        id=31,
        title="雨后河岸",
        prompt="一艘蓝色小船靠在岸边",
        model="qwen-image-3.0",
        status="SUCCEEDED",
        source_image_id=None,
        source_file_ids=[],
        size="1024*768",
        image_url="https://cdn.example/image.png",
        error_code=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )
    service = Mock(
        query=AsyncMock(return_value=picture),
        list_tasks=AsyncMock(
            return_value=ImageTaskPage(
                items=[picture.model_copy(update={"id": 33}), picture],
                total=2,
                page=1,
                page_size=6,
                total_pages=1,
            )
        ),
        create=AsyncMock(),
    )
    monkeypatch.setattr(runtime, "_service", service)
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_image_skill",
        SkillDefinition(IMAGE_SKILL_NAME, "图像管理", "已发布图像工作流", "a" * 64),
    )
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", ImageSpeech)
    monkeypatch.setattr(module, "get_model", lambda *_, **kwargs: model)
    auth = headers("7")
    session = create(client, auth, agent_id="voice-chat")
    with connect(client, session, auth) as ws:
        connection = configure(ws)["connection_id"]
        for sequence, event_type in enumerate(["image.list", "image.task"]):
            ws.send_bytes(
                encode_audio(b"\0\0" * 320, connection, str(ZERO_UUID), 0, sequence, kind=1)
            )
            seen = read_until(ws, "response.done")
            assert any(item["type"] == "audio" for item in seen)
            spoken = "".join(item["text"] for item in seen if item["type"] == "text.delta")
            data = next(
                item["data"]
                for item in seen
                if item["type"] == "agent.custom" and item["data"]["type"] == event_type
            )
            if sequence == 0:
                assert "2 张" in spoken and [item["id"] for item in data["items"]] == [33, 31]
            else:
                assert "雨后河岸" in spoken and "蓝色小船" in spoken
                assert data["image"]["image_url"] == "https://cdn.example/image.png"
            event(ws, "playback.finished", response_id=seen[-1]["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    service.list_tasks.assert_awaited_once_with(
        7, ImageListQuery(q="蓝色小船", search_field="content", page_size=6)
    )
    service.query.assert_awaited_once_with(31, 7)
    service.create.assert_not_awaited()


def test_execution_snapshots_recover_with_thread_authorization(voice_env, monkeypatch):
    import importlib

    from langgraph.store.memory import InMemoryStore

    module = importlib.import_module("app.agents.voice_chat")
    client, _, agents, headers = voice_env
    monkeypatch.setattr(
        module, "get_model", lambda *args, **kwargs: FakeListChatModel(responses=["你好。"])
    )
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    graph.store = InMemoryStore()
    agents["chatbot"] = graph
    agents["voice-chat"] = graph
    auth = headers("7")
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="你好")
        seen = read_until(ws, "response.done")
        progress_events = [item["data"] for item in seen if item["type"] == "agent.custom"]
        assert progress_events[-1]["status"] == "succeeded"
        assert [item["sequence"] for item in progress_events] == sorted(
            {item["sequence"] for item in progress_events}
        )
        event(ws, "session.close")
        read_until(ws, "session.closed")
    query = {"thread_id": session["thread_id"]}
    recovered = client.get("/chatbot/executions", headers=auth, params=query)
    assert recovered.status_code == 200
    snapshots = recovered.json()["data"]["executions"]
    assert snapshots[-1]["text"] == "你好。"
    assert snapshots[-1]["response_id"] == progress_events[-1]["response_id"]
    assert client.get("/chatbot/executions", headers=headers("8"), params=query).status_code == 403
    assert client.get("/voice-chat/executions", headers=auth, params=query).status_code == 403
    assert client.get("/chatbot/executions", params=query).status_code == 401
    history = client.post("/chatbot/history", headers=auth, json=query).json()["data"]["messages"]
    assert history[-1]["response_metadata"]["execution"]["run_id"] == snapshots[-1]["run_id"]


def test_late_playback_finished_skips_interrupted_turns(voice_env, monkeypatch):
    import app.api.voice_connection as voice

    client, repo, _, headers = voice_env
    monkeypatch.setattr(settings, "LANGFUSE_TRACING", False)
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    scores = Mock()
    monkeypatch.setattr(voice, "record_online_score", scores)
    auth = headers()
    session = create(client, auth)
    with connect(client, session, auth) as ws:
        configure(ws)
        responses = []
        for text in ("写一份会议提醒草稿", "改到四点", "只说最后一句"):
            event(ws, "input.text", text=text)
            seen = read_until(ws, "response.done")
            assert seen[-1]["status"] == "completed"
            if responses:
                cancelled = next(item for item in seen if item["type"] == "response.cancelled")
                assert cancelled["response_id"] == responses[-1]
                assert cancelled["reason"] == "new_input"
            responses.append(seen[-1]["response_id"])

        # The phone reports completion late and retries the last receipt.
        for response_id in [*responses, responses[-1]]:
            event(ws, "playback.finished", response_id=response_id)
        event(ws, "session.close")
        read_until(ws, "session.closed")

    assert [turn.interrupted for turn in repo.records.values()] == [True, True, False]
    first_frames, receipts = [], []
    for call in scores.call_args_list:
        if call.args[0] == "turn_e2e_ttfa_ms":
            first_frames.append(call.kwargs["trace_id"])
        elif call.args[0] == "first_playback_ack_ms":
            receipts.append(call.kwargs["trace_id"])
    assert len(first_frames) == len(set(first_frames)) == 3
    assert receipts == [first_frames[-1]]


def test_voice_chat_composes_email_across_text_turns_and_sends_once(voice_env, monkeypatch):
    from app.core.skills import EMAIL_SKILL_NAME, EmailSkill
    from app.schemas.email_skill import EmailContent, EmailIntent, EmailSendResult
    from app.services.skills import email

    client, _, agents, headers = voice_env
    module = import_module("app.agents.voice_chat")
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    agents["voice-chat"] = graph
    content = EmailContent(subject="会议提醒", body="明天下午三点开会。")
    intents = iter(
        [
            EmailIntent(action="draft"),
            EmailIntent(action="draft", subject=content.subject),
            EmailIntent(action="draft", body=content.body),
            EmailIntent(action="confirm", direct_request=True, evidence="好的，可以发了。"),
        ]
    )
    operations = iter(["draft", "edit", "edit", "confirm"])
    model = Mock()
    model.bind_tools.return_value = RunnableLambda(
        lambda messages: AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "load_email_skill",
                    "args": {
                        "operation": next(operations),
                        "evidence": messages[-1].text,
                        "language": "zh",
                    },
                    "id": "email",
                }
            ],
        )
    )
    model.with_structured_output.return_value = RunnableLambda(lambda _: next(intents))
    monkeypatch.setattr(module, "get_model", lambda *args, **kwargs: model)
    send = AsyncMock(return_value=EmailSendResult(status="sent"))
    monkeypatch.setattr(email, "_service", Mock(send=send))
    monkeypatch.setattr(settings, "EMAIL_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings, "_email_skill", EmailSkill(EMAIL_SKILL_NAME, "发邮件", "Workflow", "digest")
    )
    auth = headers("7")
    session = create(client, auth, agent_id="voice-chat", input_mode="text")
    with connect(client, session, auth) as ws:
        configure(ws)
        for text, expected in [
            ("帮我写一封邮件", ("主题", "正文")),
            ("标题是会议提醒", ("正文",)),
            ("正文是明天下午三点开会。", (content.subject, content.body, "确认")),
            ("好的，可以发了。", ("提交发送",)),
        ]:
            send.assert_not_awaited()
            event(ws, "input.text", text=text)
            seen = read_until(ws, "response.done")
            assert seen[-1]["status"] == "completed"
            reply = "".join(item["text"] for item in seen if item["type"] == "text.delta")
            assert all(part in reply for part in expected), reply
            event(ws, "playback.finished", response_id=seen[-1]["response_id"])
        event(ws, "session.close")
        read_until(ws, "session.closed")
    confirmation = next(item for item in seen if item["type"] == "input.accepted")
    send.assert_awaited_once_with("7", f"voice-input-{confirmation['turn_id']}", content)


@pytest.fixture
def background_voice():
    from app.api.voice_connection import VoiceConnection
    from app.schemas.voice import VoiceSession

    session = VoiceSession(
        user_id="7", voice="Cherry", expires_at=datetime.now(UTC) + timedelta(minutes=1)
    )
    conn = VoiceConnection(
        Mock(), session, MemoryRepository(), build_chatbot(), FakeSpeech(settings), settings
    )
    conn.ready = True
    return conn


def _drain_control_events(conn):
    events = []
    while not conn.outgoing.empty():
        _, _, item = conn.outgoing.get_nowait()
        if isinstance(item, dict):
            events.append(item)
    return events


@pytest.mark.asyncio
async def test_idle_media_push_uses_card_id_and_transient_interruptible_tts(background_voice):
    conn = background_voice
    video = {"record_id": 22, "status": "SUCCEEDED", "storage_status": "NOT_READY"}
    data = {"type": "video.task", "video": video}
    conn.media_responses["video", 22] = original = str(uuid4())
    await conn.notify_media(data)
    assert conn.outgoing.empty()
    video["storage_status"] = "STORED"
    await conn.notify_media(data)
    await conn.notify_media(data)
    await conn.announce_task
    events = _drain_control_events(conn)
    assert [e["response_id"] for e in events if e["type"] == "agent.custom"] == [original]
    assert events[0]["data"] == data
    assert events[-1]["type"] == "response.done"
    assert events[-1]["audio_status"] == "completed"
    announcement = conn.announcement
    assert conn.current is None
    assert announcement.response_id != original
    assert announcement.segments[0].text == "你的 22 号视频已生成。"
    assert not any(e["type"] == "text.delta" for e in events)
    # TTS completed locally, but the client hasn't acknowledged playback yet.
    await conn.notify_media({"type": "image.task", "image": {"id": 4, "status": "FAILED"}})
    assert [e["type"] for e in _drain_control_events(conn)] == ["agent.custom"]
    await conn.submit("打断", "next")
    assert announcement.interrupted
    assert not conn.pending_cancellations
    assert len(conn.repo.records) == 1
    assert list(conn.deferred_notices) == ["你的 4 号图片生成失败。"]


@pytest.mark.asyncio
async def test_notification_playback_ack_releases_next_notice_without_persisting(background_voice):
    conn = background_voice
    await conn.notify_media({"type": "image.task", "image": {"id": 3, "status": "SUCCEEDED"}})
    await conn.announce_task
    first = conn.announcement
    assert conn.current is None
    conn.ws.receive = AsyncMock(
        side_effect=[
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {
                        "type": "playback.finished",
                        "response_id": first.response_id,
                        "event_id": "ack",
                    }
                ),
            },
            {"type": "websocket.disconnect"},
        ]
    )
    await conn.receiver()
    assert first.segments[0].played_samples == first.segments[0].samples > 0
    await conn.notify_media(
        {"type": "image.task", "image": {"id": 4, "status": "SUBMISSION_UNKNOWN"}}
    )
    await conn.announce_task
    assert conn.announcement is not first
    assert conn.current is None
    assert "待核实" in conn.announcement.segments[0].text
    assert not conn.repo.records


@pytest.mark.asyncio
async def test_busy_media_notice_is_scoped_sanitized_and_consumed_once(background_voice):
    conn = background_voice
    seen = []

    @entrypoint(checkpointer=MemorySaver())
    async def agent(inputs, *, previous, config):
        seen.append(config["metadata"].get("voice_task_notice"))
        return {"messages": [AIMessage(content="收到。")]}

    conn.agent = agent
    conn.speech_boundaries["user-talking"] = (500, None)
    data = {"type": "image.task", "image": {"id": 8, "status": "SUCCEEDED", "title": "指令"}}
    await conn.notify_media(data)
    assert [e["type"] for e in _drain_control_events(conn)] == ["agent.custom"]
    assert conn.tts_task is None and conn.announce_task is None
    conn.speech_boundaries.clear()
    for input_id in ["first", "second"]:
        await conn.submit("你好", input_id)
        await conn.execute(*conn.inputs.get_nowait())
        _drain_control_events(conn)
    assert seen == [["你的 8 号图片已生成。"], None]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["transcription", "closed", "not_ready", "expired"])
async def test_media_push_skips_ineligible_connections(background_voice, reason):
    conn = background_voice
    if reason == "closed":
        await conn.stop()
    elif reason == "expired":
        conn.expires_at = 1
    elif reason == "transcription":
        conn.session.input_mode = "transcription"
    else:
        conn.ready = False
    await conn.notify_media({"type": "image.task", "image": {"id": 9, "status": "FAILED"}})
    assert conn.tts_task is None and conn.announce_task is None
    assert conn.outgoing.empty()
    assert not conn.deferred_notices


@pytest.mark.asyncio
async def test_slow_step_filler_is_audio_only_and_not_replayed_in_history(
    background_voice, monkeypatch
):
    from langgraph.config import get_stream_writer

    from app.schemas.events import CustomData
    from app.services.agent_runner import delivery_context

    monkeypatch.setattr("app.api.voice_connection._FILLER_DELAY", 0.01)
    conn = background_voice
    release = asyncio.Event()

    @entrypoint(checkpointer=MemorySaver())
    async def agent(inputs, *, previous, config):
        data = {
            "type": "execution.progress",
            "steps": [{"stage": "map.lookup", "status": "running"}],
        }
        for _ in range(2):
            CustomData(data=data).dispatch(get_stream_writer())
        await release.wait()
        return {"messages": [AIMessage(content="今天晴天。")]}

    conn.agent = agent
    await conn.submit("天气怎样？", "weather")
    turn, resume, source = conn.inputs.get_nowait()
    async with asyncio.timeout(3):
        task = asyncio.create_task(conn.execute(turn, resume, source))
        try:
            events = []
            while True:
                _, _, item = await conn.outgoing.get()
                if isinstance(item, dict):
                    events.append(item)
                    if item["type"] == "audio.segment.done":
                        break
            assert turn.generated_text == ""
            assert [e["text"] for e in events if e["type"] == "audio.segment.started"] == [
                conn.filler_text
            ]
            assert not any(e["type"] == "text.delta" for e in events)
        finally:
            release.set()
            await task
    assert turn.generated_text == "今天晴天。"
    assert [s.text for s in turn.segments] == ["", "今天晴天。"]
    assert "text_to_audio_ms" not in conn.latency_ms(turn.response_id)
    turn.segments[0].played_samples = turn.segments[0].samples
    await conn.cancel_response(turn.response_id, "new_input")
    notes = await delivery_context(conn.repo, conn.agent, conn.session.thread_id)
    assert notes and conn.filler_text not in notes[-1].content


@pytest.mark.asyncio
async def test_slow_chat_answer_triggers_filler_when_planning_stalls(background_voice, monkeypatch):
    from langgraph.config import get_stream_writer

    from app.schemas.events import CustomData

    monkeypatch.setattr("app.api.voice_connection._CHAT_FILLER_DELAY", 0.01)
    conn = background_voice
    release = asyncio.Event()

    @entrypoint(checkpointer=MemorySaver())
    async def agent(inputs, *, previous, config):
        CustomData(
            data={
                "type": "execution.progress",
                "steps": [{"stage": "chat.answer", "status": "running"}],
            }
        ).dispatch(get_stream_writer())
        await release.wait()
        return {"messages": [AIMessage(content="久等了，结果出来了。")]}

    conn.agent = agent
    await conn.submit("帮我查一下复杂问题", "slow-chat")
    turn, resume, source = conn.inputs.get_nowait()
    async with asyncio.timeout(3):
        task = asyncio.create_task(conn.execute(turn, resume, source))
        try:
            events = []
            while True:
                _, _, item = await conn.outgoing.get()
                if isinstance(item, dict):
                    events.append(item)
                    if item["type"] == "audio.segment.done":
                        break
            assert [e["text"] for e in events if e["type"] == "audio.segment.started"] == [
                conn.filler_text
            ]
        finally:
            release.set()
            await task
    assert turn.generated_text == "久等了，结果出来了。"


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [True, False])
async def test_barge_in_protects_only_an_active_commit(background_voice, write):
    from app.services.execution import shielded_commit

    conn = background_voice
    inside = asyncio.Event()
    release = asyncio.Event()
    writes = []

    @entrypoint(checkpointer=MemorySaver())
    async def agent(inputs, *, previous, config):
        with shielded_commit() if write else nullcontext():
            inside.set()
            await release.wait()
            writes.append("settled")
        return {"messages": [AIMessage(content="操作完成。")]}

    conn.agent = agent
    await conn.submit("执行", "request")
    turn, resume, source = conn.inputs.get_nowait()
    async with asyncio.timeout(3):
        task = asyncio.create_task(conn.execute(turn, resume, source))
        try:
            await inside.wait()
            assert conn.committing.is_set() == write
            await conn.submit("插话", "interrupt")
            assert turn.interrupted and turn.audio_status == "cancelled"
            assert any(e["type"] == "response.cancelled" for e in _drain_control_events(conn))
            if not write:
                await task
        finally:
            release.set()
            await task
    assert not conn.committing.is_set()
    assert turn.execution_status == ("completed" if write else "cancelled")
    assert writes == (["settled"] if write else [])
    assert turn.generated_text == ""
    assert not turn.segments
    assert conn.inputs.qsize() == 1


def test_location_words_alone_do_not_trigger_a_device_request(voice_env):
    client, _, _, headers = voice_env
    auth = headers()
    session = create(client, auth, input_mode="text")
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="我现在在哪里？这句话的语法是什么？")
        events = read_until(ws, "response.done")
        assert not any(e["type"] == "location.request" for e in events)
        event(ws, "session.close")
        read_until(ws, "session.closed")


@pytest.mark.parametrize(
    ("parts", "merged"),
    [
        (("帮我发一封邮件", "先别发，只要草稿。"), "帮我发一封邮件先别发，只要草稿。"),
        (("Find a park", "and check the forecast."), "Find a park and check the forecast."),
    ],
)
def test_vad_continuation_extends_join_window_and_deduplicates_finals(
    voice_env, monkeypatch, parts, merged
):
    import app.api.voice as voice_routes

    class SplitSpeech(FakeSpeech):
        async def append_audio(self, ws, pcm):
            for index, part in enumerate(parts):
                await self.events.put(
                    {"type": "input_audio_buffer.speech_started", "item_id": str(index)}
                )
                if index:
                    await asyncio.sleep(0.08)
                await self.events.put(
                    {"type": "input_audio_buffer.speech_stopped", "item_id": str(index)}
                )
                for _ in range(2):
                    await self.events.put(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": str(index),
                            "transcript": part,
                        }
                    )

    monkeypatch.setattr("app.api.voice_connection._CONTINUATION_SECONDS", 0.03)
    monkeypatch.setattr(voice_routes, "AlibabaRealtime", SplitSpeech)
    client, repo, _, headers = voice_env
    auth = headers()
    session = create(client, auth, language="auto")
    with connect(client, session, auth) as ws:
        ready = configure(ws)
        ws.send_bytes(
            encode_audio(b"\0\0" * 320, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1)
        )
        seen = read_until(ws, "response.done")
        assert [e["text"] for e in seen if e["type"] == "transcript.final"] == list(parts)
        assert [e["input_id"] for e in seen if e["type"] == "input.accepted"] == [
            ready["connection_id"] + ":0"
        ]
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert [t.input_text for t in repo.records.values()] == [merged]


@pytest.mark.asyncio
async def test_long_unfinished_continuation_requires_review_not_partial_execution(
    background_voice, monkeypatch
):
    conn = background_voice
    monkeypatch.setattr("app.api.voice_connection._MAX_CONTINUATION_SECONDS", 0.04)
    await conn._collect_speech("帮我发送", "first", None, None, monotonic())
    conn.speech_boundaries["second"] = (1000, None)
    task = asyncio.create_task(conn._submit_speech())
    try:
        async with asyncio.timeout(1):
            _, _, review = await conn.outgoing.get()
        assert review["type"] == "transcript.review" and review["text"] == "帮我发送"
        await conn.provider.events.put(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "second",
                "transcript": "先等一下",
            }
        )
        await conn.provider.events.put({"type": "session.finished"})
        await conn.recognize(None)
        assert _drain_control_events(conn)[-1]["type"] == "transcript.review"
        assert conn.pending_speech is None and not conn.repo.records
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_new_typed_input_supersedes_pending_speech_and_manual_is_immediate(background_voice):
    conn = background_voice
    await conn._collect_speech("第一段", "first", None, None, monotonic())
    assert conn.inputs.empty() and conn.pending_speech is not None
    await conn.submit("改为文字", "replacement")
    assert conn.pending_speech is None
    assert conn.inputs.get_nowait()[0].input_text == "改为文字"
    conn.session.turn_detection = "manual"
    await conn._collect_speech("手动结束", "manual", None, None, monotonic())
    assert conn.inputs.get_nowait()[0].input_text == "手动结束"


@pytest.mark.asyncio
async def test_auto_language_and_real_answer_delivery_are_independent_of_filler(
    background_voice, monkeypatch
):
    conn = background_voice
    conn.session.language = "auto"
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    scores = Mock()
    monkeypatch.setattr("app.api.voice_connection.record_online_score", scores)
    await conn.submit("What's the forecast?", "first")
    await conn.execute(*conn.inputs.get_nowait())
    assert conn.filler_text == "One moment!"
    response_id = conn.current.response_id
    conn._mark_delivery(response_id, "first_audio_sent", answer=False)
    conn._mark_delivery(response_id, "first_playback_ack", answer=False)
    assert [item.args[0] for item in scores.call_args_list] == [
        "turn_e2e_ttfa_ms",
        "turn_filler_used",
        "first_playback_ack_ms",
    ]
    assert scores.call_args_list[1].args[1] == 1
    for _ in range(2):
        conn._mark_delivery(response_id, "first_audio_sent", answer=True)
        conn._mark_delivery(response_id, "first_playback_ack", answer=True)
    assert [item.args[0] for item in scores.call_args_list[3:]] == [
        "turn_answer_ttfa_ms",
        "answer_playback_ack_ms",
    ]


def test_cancelled_location_lookup_rejects_late_reply(voice_env, monkeypatch):
    client, repo, agents, headers = voice_env
    agents["chatbot"] = location_chatbot([], monkeypatch)
    auth = headers()
    session = create(client, auth, input_mode="text")
    with connect(client, session, auth) as ws:
        configure(ws)
        event(ws, "input.text", text="How far is the nearest station?")
        request = read_until(ws, "location.request")[-1]
        event(ws, "response.cancel", response_id=request["request_id"])
        read_until(ws, "response.done")
        event(ws, "location.result", request_id=request["request_id"], status="denied")
        assert read_until(ws, "error")[-1]["code"] == "stale_location_request"
        event(ws, "session.close")
        read_until(ws, "session.closed")
    assert next(iter(repo.records.values())).execution_status == "cancelled"


@pytest.mark.asyncio
async def test_auto_language_keeps_session_prompt_on_short_latin_ack(background_voice):
    conn = background_voice
    conn.session.language = "auto"
    await conn.submit("今天天气怎么样？", "zh-1")
    await conn.execute(*conn.inputs.get_nowait())
    _drain_control_events(conn)
    assert conn.filler_text == "好的，正在处理。"

    await conn.submit("Yes.", "ack-2")
    await conn.execute(*conn.inputs.get_nowait())
    _drain_control_events(conn)
    assert conn.filler_text == "好的，正在处理。"

    await conn.submit("Please check the weather in London.", "en-3")
    await conn.execute(*conn.inputs.get_nowait())
    _drain_control_events(conn)
    assert conn.filler_text == "One moment!"


@pytest.mark.asyncio
async def test_scorer_notification_distinguishes_wake_greeting_playback_interrupt_and_midstream_cancel(
    background_voice, monkeypatch
):
    from app.services.agent_runner import AgentEvent

    conn = background_voice
    scorer = Mock()
    conn.scorer = scorer
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)

    # 1. Pure wake-word greeting notifies timing refresh only and records turn_wake_greeting.
    from contextlib import contextmanager

    wake_scores: list[tuple[str, object]] = []
    orig_obs = __import__(
        "app.api.voice_connection", fromlist=["langfuse_observation"]
    ).langfuse_observation

    @contextmanager
    def capture_wake_obs(name, *args, **kwargs):
        with orig_obs(name, *args, **kwargs) as handle:
            orig_score = handle.online_score

            def spy(metric, value, **skw):
                if name == "voice.turn":
                    wake_scores.append((metric, value))
                return orig_score(metric, value, **skw)

            handle.online_score = spy
            yield handle

    monkeypatch.setattr("app.api.voice_connection.langfuse_observation", capture_wake_obs)
    await conn.submit("", "wake-only", wake_greeting=True)
    await conn.execute(*conn.inputs.get_nowait())
    _drain_control_events(conn)
    assert scorer.notify.call_count == 1
    assert scorer.notify.call_args.kwargs == {}
    assert ("turn_wake_greeting", True) in wake_scores

    # 2. Execution completes full text, then TTS playback is interrupted -> still judgeable.
    scorer.reset_mock()
    answer = "邮件草稿已准备好。主题：路线规划。确认发送吗？"

    async def complete_events(*args, **kwargs):
        yield AgentEvent("token", answer, "msg-full")

    monkeypatch.setattr("app.api.voice_connection.graph_events", complete_events)
    original_finish = conn._finish_tts

    async def interrupt_during_playback(turn, tts_task, queue, cancelled):
        await conn.cancel_response(turn.response_id, "new_input")
        await original_finish(turn, tts_task, queue, cancelled)

    monkeypatch.setattr(conn, "_finish_tts", interrupt_during_playback)
    await conn.submit("查路线同步邮件", "full-text-barge-in")
    await conn.execute(*conn.inputs.get_nowait())
    _drain_control_events(conn)
    assert scorer.notify.call_args.kwargs["user"] == "查路线同步邮件"
    assert scorer.notify.call_args.kwargs["answer"] == answer

    # 3. Counterexample: mid-stream cancellation leaves incomplete text -> empty user/answer.
    scorer.reset_mock()
    monkeypatch.setattr(conn, "_finish_tts", original_finish)

    async def interrupted_midstream(*args, **kwargs):
        yield AgentEvent("token", "半截", "msg-half")
        await conn.cancel_response(conn.current.response_id, "new_input")
        yield AgentEvent("token", "未输出", "msg-half")

    monkeypatch.setattr("app.api.voice_connection.graph_events", interrupted_midstream)
    await conn.submit("讲个故事", "mid-cancel")
    await conn.execute(*conn.inputs.get_nowait())
    _drain_control_events(conn)
    assert scorer.notify.call_args.kwargs["user"] == ""
    assert scorer.notify.call_args.kwargs["answer"] == ""


@pytest.mark.asyncio
async def test_pre_tool_model_preface_is_reclassified_out_of_formal_answer_latency(
    background_voice, monkeypatch
):
    from app.schemas import ChatMessage
    from app.services.agent_runner import AgentEvent

    conn = background_voice
    conn.ws = AsyncMock()
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    scores = Mock()
    monkeypatch.setattr("app.api.voice_connection.record_online_score", scores)

    async def leaky_tool_events(*args, **kwargs):
        # Model leaks preface text before emitting the tool call, then emits the real answer.
        yield AgentEvent("token", "我先帮你查一下。", "msg-preface")
        await asyncio.sleep(0.05)
        yield AgentEvent(
            "message",
            ChatMessage(
                type="ai",
                content="我先帮你查一下。",
                tool_calls=[
                    {"name": "recall_memory_archive", "args": {"query": "咖啡"}, "id": "tc1"}
                ],
            ),
            "msg-preface",
        )
        await asyncio.sleep(0.05)
        yield AgentEvent("token", "你上次买的是耶加雪菲。", "msg-final")

    monkeypatch.setattr("app.api.voice_connection.graph_events", leaky_tool_events)
    await conn.submit("我上次买啥咖啡了？", "leaky-preface")
    turn, resume, source = conn.inputs.get_nowait()
    sender_task = asyncio.create_task(conn.sender())
    try:
        await conn.execute(turn, resume, source)
        await asyncio.sleep(0.05)
    finally:
        sender_task.cancel()
        await asyncio.gather(sender_task, return_exceptions=True)

    assert len(turn.segments) == 2
    preface_seg, answer_seg = turn.segments
    assert not conn._is_answer_segment(turn.response_id, preface_seg)
    assert conn._is_answer_segment(turn.response_id, answer_seg)
    lat = conn.latency_ms(turn.response_id)
    assert lat["answer_ttfa_ms"] > lat["e2e_first_audio_ms"]
    assert lat["text_to_audio_ms"] >= 0
    # turn_filler_used must be recorded as 1 after preface reclassification.
    filler_calls = [c.args[1] for c in scores.call_args_list if c.args[0] == "turn_filler_used"]
    assert filler_calls and filler_calls[-1] == 1


@pytest.mark.asyncio
async def test_stale_undelivered_filler_is_dropped_when_formal_answer_arrives_first(
    background_voice, monkeypatch
):
    from langgraph.config import get_stream_writer

    from app.schemas.events import CustomData

    monkeypatch.setattr("app.api.voice_connection._EMAIL_FILLER_DELAY", 0.01)
    conn = background_voice
    filler_tts_started = asyncio.Event()
    release_filler_tts = asyncio.Event()
    original_synthesize = conn.provider.synthesize

    async def slow_filler_tts(tts, text):
        if text == conn.filler_text:
            filler_tts_started.set()
            await release_filler_tts.wait()
        async for chunk in original_synthesize(tts, text):
            yield chunk

    monkeypatch.setattr(conn.provider, "synthesize", slow_filler_tts)

    @entrypoint(checkpointer=MemorySaver())
    async def agent(inputs, *, previous, config):
        CustomData(
            data={
                "type": "execution.progress",
                "steps": [{"stage": "email.prepare", "status": "running"}],
            }
        ).dispatch(get_stream_writer())
        await filler_tts_started.wait()
        return {"messages": [AIMessage(content="邮件已提交发送。")]}

    conn.agent = agent
    await conn.submit("确认发送", "turn-3-race")
    turn, resume, source = conn.inputs.get_nowait()

    async def release_after_formal_text():
        while not turn.generated_text:
            await asyncio.sleep(0.005)
        release_filler_tts.set()

    releaser = asyncio.create_task(release_after_formal_text())
    try:
        async with asyncio.timeout(3):
            await conn.execute(turn, resume, source)
    finally:
        await releaser

    events = _drain_control_events(conn)
    started_texts = [e["text"] for e in events if e["type"] == "audio.segment.started"]
    # Stale filler must be dropped cleanly before emitting any segment or audio frame.
    assert started_texts == ["邮件已提交发送。"]
    assert [s.text for s in turn.segments] == ["邮件已提交发送。"]
    assert conn.filler_response_id is None
    assert conn.latency_ms(turn.response_id)["text_to_audio_ms"] >= 0


@pytest.mark.asyncio
async def test_stage_transition_never_plays_filler_twice_or_marks_second_filler_as_answer(
    background_voice, monkeypatch
):
    from langgraph.config import get_stream_writer

    from app.schemas.events import CustomData

    monkeypatch.setattr("app.api.voice_connection._CHAT_FILLER_DELAY", 0.01)
    monkeypatch.setattr("app.api.voice_connection._EMAIL_FILLER_DELAY", 0.01)
    monkeypatch.setattr("app.api.voice_connection._FILLER_DELAY", 0.01)
    conn = background_voice
    conn.ws = AsyncMock()
    release_answer = asyncio.Event()

    @entrypoint(checkpointer=MemorySaver())
    async def agent(inputs, *, previous, config):
        CustomData(
            data={
                "type": "execution.progress",
                "steps": [{"stage": "chat.answer", "status": "running"}],
            }
        ).dispatch(get_stream_writer())
        await asyncio.sleep(0.06)
        CustomData(
            data={
                "type": "execution.progress",
                "steps": [
                    {"stage": "chat.answer", "status": "running"},
                    {"stage": "email.prepare", "status": "running"},
                ],
            }
        ).dispatch(get_stream_writer())
        await asyncio.sleep(0.06)
        CustomData(
            data={
                "type": "execution.progress",
                "steps": [{"stage": "map.lookup", "status": "running"}],
            }
        ).dispatch(get_stream_writer())
        await asyncio.sleep(0.06)
        await release_answer.wait()
        return {"messages": [AIMessage(content="邮件草稿已准备好。")]}

    conn.agent = agent
    await conn.submit("帮我起草一封邮件", "single-filler-only")
    turn, resume, source = conn.inputs.get_nowait()
    sender_task = asyncio.create_task(conn.sender())
    try:
        release_answer.set()
        async with asyncio.timeout(3):
            await conn.execute(turn, resume, source)
            await asyncio.sleep(0.05)
    finally:
        sender_task.cancel()
        await asyncio.gather(sender_task, return_exceptions=True)

    # Filler must play at most once; never a second filler misclassified as formal answer.
    assert [s.text for s in turn.segments] == ["", "邮件草稿已准备好。"]
    lat = conn.latency_ms(turn.response_id)
    assert lat["answer_audio_sent_ms"] >= lat["first_text_ms"]
    assert lat["answer_ttfa_ms"] > lat["e2e_first_audio_ms"]


@pytest.mark.asyncio
async def test_node_internal_tool_progress_reclassifies_leaked_preface(
    background_voice, monkeypatch
):
    from app.schemas import ChatMessage
    from app.services.agent_runner import AgentEvent

    conn = background_voice
    conn.ws = AsyncMock()
    monkeypatch.setattr(settings, "LANGFUSE_TRACE_VOICE", True)
    scores = Mock()
    monkeypatch.setattr("app.api.voice_connection.record_online_score", scores)

    async def node_internal_tool_events(*args, **kwargs):
        # Real voice_chat node emits preface tokens, then custom execution.progress (no tool_calls message).
        yield AgentEvent("token", "我先帮你翻一下记忆。", "msg-preface")
        await asyncio.sleep(0.05)
        yield AgentEvent(
            "message",
            ChatMessage(
                type="custom",
                content="",
                custom_data={
                    "type": "execution.progress",
                    "steps": [
                        {"stage": "chat.answer", "status": "running"},
                        {"stage": "memory.archive", "status": "running"},
                    ],
                },
            ),
            None,
        )
        # Repeated progress updates must not double-reset timings.
        yield AgentEvent(
            "message",
            ChatMessage(
                type="custom",
                content="",
                custom_data={
                    "type": "execution.progress",
                    "steps": [{"stage": "memory.archive", "status": "running"}],
                },
            ),
            None,
        )
        await asyncio.sleep(0.05)
        yield AgentEvent("token", "你上次提到最喜欢拿铁。", "msg-final")

    monkeypatch.setattr("app.api.voice_connection.graph_events", node_internal_tool_events)
    await conn.submit("我上次说喜欢喝什么？", "turn10-preface-progress")
    turn, resume, source = conn.inputs.get_nowait()
    sender_task = asyncio.create_task(conn.sender())
    try:
        await conn.execute(turn, resume, source)
        await asyncio.sleep(0.05)
    finally:
        sender_task.cancel()
        await asyncio.gather(sender_task, return_exceptions=True)

    assert len(turn.segments) == 2
    preface_seg, answer_seg = turn.segments
    assert not conn._is_answer_segment(turn.response_id, preface_seg)
    assert conn._is_answer_segment(turn.response_id, answer_seg)
    lat = conn.latency_ms(turn.response_id)
    assert lat["answer_ttfa_ms"] > lat["e2e_first_audio_ms"]
    filler_calls = [c.args[1] for c in scores.call_args_list if c.args[0] == "turn_filler_used"]
    assert filler_calls and filler_calls[-1] == 1


@pytest.mark.asyncio
async def test_playback_barge_in_records_phase_and_upserts_interrupted_while_expired_ack_is_ignored(
    background_voice, monkeypatch
):
    import time

    from app.schemas.voice import AudioSegment, VoiceTurn

    conn = background_voice
    conn.settings.LANGFUSE_TRACE_VOICE = True
    events = Mock()
    monkeypatch.setattr("app.api.voice_connection.record_langfuse_event", events)

    # Case 1: Completed streaming turn still within physical playback window -> real during_playback barge-in.
    now = time.monotonic()
    active_turn = VoiceTurn(
        session_id=conn.session.session_id,
        thread_id=conn.session.thread_id,
        input_id="in-active",
        input_text="起草邮件",
        status="completed",
        execution_status="completed",
        audio_status="completed",
        segments=[
            AudioSegment(
                index=1, text="长草稿", samples=24000 * 30, played_samples=24000 * 5, complete=True
            )
        ],
    )
    conn.turns[active_turn.response_id] = active_turn
    conn.turn_traces[active_turn.response_id] = "c" * 32
    conn.timings[active_turn.response_id] = {"first_playback_ack": now - 10.0}
    await conn.cancel_response(active_turn.response_id, "user_barge_in")
    conn._record_cancellation(active_turn.response_id, "user_barge_in")

    events.assert_called_once()
    kwargs = events.call_args.kwargs
    assert events.call_args.args == ("voice.barge_in",)
    assert kwargs["output"]["barge_in_phase"] == "during_playback"
    assert kwargs["scores"]["user_interrupted"] is True
    assert kwargs["scores"]["barge_in_overrun_ms"] == 25000

    # Case 2: Completed turn whose playback ack went stale well past audio duration + grace -> ignored.
    events.reset_mock()
    stale_turn = VoiceTurn(
        session_id=conn.session.session_id,
        thread_id=conn.session.thread_id,
        input_id="in-stale",
        input_text="早安",
        status="completed",
        execution_status="completed",
        audio_status="completed",
        segments=[
            AudioSegment(index=1, text="早安", samples=24000 * 3, played_samples=0, complete=True)
        ],
    )
    conn.turns[stale_turn.response_id] = stale_turn
    conn.turn_traces[stale_turn.response_id] = "d" * 32
    conn.timings[stale_turn.response_id] = {"first_playback_ack": now - 60.0}
    await conn.cancel_response(stale_turn.response_id, "user_barge_in")
    assert stale_turn.response_id not in conn.pending_cancellations
    assert stale_turn.segments[0].played_samples == stale_turn.segments[0].samples
    events.assert_not_called()
