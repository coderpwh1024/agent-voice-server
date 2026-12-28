"""Start the real FastAPI service with isolated fake-model smoke configuration."""

import json
import os
import secrets
import sys
from unittest.mock import patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.__main__ import main as run_service
from app.core import settings
from app.schemas.llm import FakeModelName
from app.schemas.prompts import ChatPrompts
from app.schemas.voice import ZERO_UUID, decode_audio, encode_audio


def voice_turn() -> None:
    """Run the actual ASGI lifespan and voice routes with only the speech provider replaced."""
    from app.main import app
    from evaluations.voice_e2e import _ReplaySpeechProvider, synthesize_pcm16_tone

    thread = os.environ["SMOKE_THREAD_ID"] + "-voice"
    if (
        not thread.startswith("smoke-test-")
        or settings.POSTGRES_HOST != "127.0.0.1"
        or urlsplit(settings.LANGFUSE_HOST).hostname != "127.0.0.1"
    ):
        raise RuntimeError("The synthetic voice turn requires an isolated smoke stack")
    auth = secrets.token_hex(32)
    settings.AUTH_SECRET = SecretStr(auth)
    settings.APP_TOKEN_SECRET = SecretStr(secrets.token_hex(32))
    settings.DASHSCOPE_API_KEY = SecretStr("synthetic-only")
    settings.VOICE_REALTIME_URL = "wss://127.0.0.1:1/realtime"
    settings.VOICE_ENABLED = True
    settings.LANGFUSE_TRACE_VOICE = True
    settings.LANGFUSE_ONLINE_SCORING = True
    speech = _ReplaySpeechProvider([{"transcript": "请简单介绍一下你自己"}])
    headers = {"Authorization": f"Bearer {auth}"}
    with patch("app.api.voice.AlibabaRealtime", return_value=speech), TestClient(app) as client:
        response = client.post(
            "/voice/sessions",
            headers=headers,
            json={"thread_id": thread, "model": "fake", "turn_detection": "manual"},
        )
        response.raise_for_status()
        sid = response.json()["data"]["session_id"]
        with client.websocket_connect(f"/voice/sessions/{sid}/ws", headers=headers) as ws:
            ws.send_json({"type": "session.configure", "event_id": "configure"})
            ready = ws.receive_json()
            if ready["type"] != "session.ready":
                raise RuntimeError("Voice WebSocket did not become ready")
            pcm = synthesize_pcm16_tone(duration_ms=200)
            ws.send_bytes(encode_audio(pcm, ready["connection_id"], str(ZERO_UUID), 0, 0, kind=1))
            ws.send_json({"type": "input.commit", "event_id": "commit"})
            responses = set()
            while True:
                event = ws.receive()
                if event.get("bytes"):
                    responses.add(decode_audio(event["bytes"])[2])
                    continue
                message = json.loads(event["text"])
                if message["type"] in {"error", "session.closed", "transcript.review"}:
                    raise RuntimeError("Synthetic voice turn failed before response.done")
                if message["type"] == "response.done":
                    break
            rid = message["response_id"]
            if message["status"] != "completed" or responses != {rid}:
                raise RuntimeError("Expected one complete response with audio frames")
            ws.send_json({"type": "playback.finished", "event_id": "played", "response_id": rid})
            ws.send_json({"type": "session.close", "event_id": "close"})
            if ws.receive_json()["type"] != "session.closed":
                raise RuntimeError("Voice WebSocket did not close cleanly")


def main() -> None:
    if not settings.USE_FAKE_MODEL:
        raise ValueError("The smoke server requires USE_FAKE_MODEL=true")
    settings.MODE = "prod"
    settings.DEFAULT_MODEL = FakeModelName.FAKE
    settings.AVAILABLE_MODELS = {FakeModelName.FAKE}
    settings.NACOS_ENABLED = False
    settings.AUTH_SECRET = None
    settings.APP_TOKEN_SECRET = None
    settings.LAYERED_MEMORY_ENABLED = False
    settings.EMAIL_AUTH_ENABLED = False
    settings.EMAIL_SKILL_ENABLED = False
    settings.VIDEO_ENABLED = False
    settings.VIDEO_SKILL_ENABLED = False
    settings.VOICE_ENABLED = False
    settings.FILE_UPLOAD_ENABLED = False
    settings.chat_prompts = ChatPrompts(
        chat_system="You are a deterministic smoke-test chatbot. Do not call external tools.",
        memory_status_template="Memory status: {status}",
    )
    if sys.argv[1:] == ["--voice-turn"]:
        voice_turn()
    else:
        run_service()


if __name__ == "__main__":
    main()
