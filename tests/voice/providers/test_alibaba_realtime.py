import asyncio
import base64
from unittest.mock import AsyncMock

import pytest

from app.core import settings
from app.services.voice.providers.alibaba_realtime import AlibabaRealtime


@pytest.mark.asyncio
async def test_first_audio_deadline_survives_commit_acknowledgement(monkeypatch):
    provider = AlibabaRealtime(settings.model_copy(update={"VOICE_UPSTREAM_TIMEOUT": 1}))
    monkeypatch.setattr(AlibabaRealtime, "FIRST_AUDIO_TIMEOUT", 0.02, raising=False)
    events = asyncio.Queue()
    events.put_nowait({"type": "input_text_buffer.committed"})
    provider.send = AsyncMock()

    async def receive(*args, **kwargs):
        return await events.get()

    provider.receive = receive
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.2) as watchdog:
            async for _ in provider.synthesize(object(), "测试提交已确认但没有声音。"):
                pytest.fail("No audio was sent")
    assert not watchdog.expired()
    assert provider.send.await_count == 2
    assert events.empty()


@pytest.mark.asyncio
async def test_audio_stream_can_outlive_first_audio_deadline(monkeypatch):
    provider = AlibabaRealtime(settings.model_copy(update={"VOICE_UPSTREAM_TIMEOUT": 1}))
    monkeypatch.setattr(AlibabaRealtime, "FIRST_AUDIO_TIMEOUT", 0.02, raising=False)
    provider.send = AsyncMock()
    pcm = b"\0\0" * 480
    events = iter(
        [
            {"type": "response.audio.delta", "delta": base64.b64encode(pcm).decode()},
            {"type": "response.audio.delta", "delta": base64.b64encode(pcm).decode()},
            {"type": "response.done", "response": {"status": "completed"}},
        ]
    )

    async def receive(*args, **kwargs):
        return next(events)

    provider.receive = receive
    stream = provider.synthesize(object(), "测试首包之后继续接收语音。")
    assert await anext(stream) == pcm
    await asyncio.sleep(0.04)
    assert [chunk async for chunk in stream] == [pcm]


@pytest.mark.asyncio
async def test_connection_aborts_transport_immediately_on_cancel(monkeypatch):
    from contextlib import asynccontextmanager

    from pydantic import SecretStr

    import app.services.voice.providers.alibaba_realtime as realtime_module

    captured: dict[str, object] = {}

    class FakeTransport:
        def __init__(self) -> None:
            self.aborted = False

        def abort(self) -> None:
            self.aborted = True

    class HangingCloseWebSocket:
        def __init__(self) -> None:
            self.transport = FakeTransport()
            self.closed = False

        async def close(self) -> None:
            if not self.transport.aborted:
                await asyncio.sleep(2.0)
            self.closed = True

    fake_ws = HangingCloseWebSocket()

    @asynccontextmanager
    async def fake_connect(endpoint, **kwargs):
        captured["endpoint"] = endpoint
        captured["close_timeout"] = kwargs["close_timeout"]
        try:
            yield fake_ws
        finally:
            await fake_ws.close()

    monkeypatch.setattr(realtime_module, "connect", fake_connect)
    provider = AlibabaRealtime(
        settings.model_copy(
            update={
                "DASHSCOPE_API_KEY": SecretStr("test-key"),
                "VOICE_REALTIME_URL": "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
            }
        )
    )
    entered = asyncio.Event()

    async def use_connection() -> None:
        async with provider.connection("qwen-audio-3.1-tts-flash", "tts"):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(use_connection())
    await entered.wait()
    task.cancel()
    async with asyncio.timeout(0.2):
        with pytest.raises(asyncio.CancelledError):
            await task

    assert captured["close_timeout"] == AlibabaRealtime.CLOSE_TIMEOUT
    assert AlibabaRealtime.CLOSE_TIMEOUT <= 0.5
    assert fake_ws.transport.aborted is True
    assert fake_ws.closed is True


@pytest.mark.asyncio
async def test_connection_aborts_if_cancelled_during_close_handshake(monkeypatch):
    from contextlib import asynccontextmanager

    from pydantic import SecretStr

    import app.services.voice.providers.alibaba_realtime as realtime_module

    class FakeTransport:
        def __init__(self) -> None:
            self.aborted = False

        def abort(self) -> None:
            self.aborted = True

    closing = asyncio.Event()

    class SlowCloseWebSocket:
        def __init__(self) -> None:
            self.transport = FakeTransport()

        async def close(self) -> None:
            closing.set()
            await asyncio.Event().wait()

    fake_ws = SlowCloseWebSocket()

    @asynccontextmanager
    async def fake_connect(endpoint, **kwargs):
        try:
            yield fake_ws
        finally:
            await fake_ws.close()

    monkeypatch.setattr(realtime_module, "connect", fake_connect)
    provider = AlibabaRealtime(
        settings.model_copy(
            update={
                "DASHSCOPE_API_KEY": SecretStr("test-key"),
                "VOICE_REALTIME_URL": "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
            }
        )
    )

    async def use_connection() -> None:
        async with provider.connection("qwen-audio-3.1-tts-flash", "tts"):
            return

    task = asyncio.create_task(use_connection())
    await closing.wait()
    task.cancel()
    async with asyncio.timeout(0.2):
        with pytest.raises(asyncio.CancelledError):
            await task

    assert fake_ws.transport.aborted is True
