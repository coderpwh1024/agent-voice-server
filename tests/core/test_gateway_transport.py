import asyncio
import json

import httpx
import pytest

from app.core.gateway_transport import gateway_http_clients

pytestmark = pytest.mark.asyncio
_URL = "http://127.0.0.1:4000/v1/chat/completions"
_BODY = {"model": "primary", "messages": [{"role": "user", "content": "ok"}], "stream": True}


@pytest.mark.parametrize(
    ("status", "expected"),
    [(302, 1), (400, 1), (401, 1), (403, 1), (429, 1), (500, 1), (502, 2), (503, 2), (504, 2)],
)
async def test_gateway_only_replays_an_approved_model_before_output(monkeypatch, status, expected):
    calls = []

    def handle(self, request):
        calls.append((request.url, json.loads(request.content)))
        return httpx.Response(
            status, headers={"location": "https://invalid.example"}, text="provider diagnostic"
        )

    async def ahandle(self, request):
        return handle(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", ahandle)
    client, async_client = gateway_http_clients("standby")
    with client:
        resp = client.post(_URL, json=_BODY)
    async with async_client:
        aresp = await async_client.post(_URL, json=_BODY)
    for response in (resp, aresp):
        assert response.status_code == (502 if status == 302 else status)
        assert "diagnostic" not in response.text
        assert "location" not in response.headers
    sequence = [(httpx.URL(_URL), _BODY), (httpx.URL(_URL), {**_BODY, "model": "standby"})]
    assert calls == sequence[:expected] * 2


async def test_gateway_fallback_success_and_disabled_route(monkeypatch):
    calls = []

    async def send(self, request):
        model = json.loads(request.content)["model"]
        calls.append(model)
        return httpx.Response(
            200 if model == "standby" else 503, json={"model": model, "choices": []}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    for alias in (None, "primary", "standby"):
        sync, client = gateway_http_clients(alias)
        sync.close()
        async with client:
            response = await client.post(_URL, json={**_BODY, "stream": False})
            if alias == "standby":
                assert response.json()["model"] == "standby"
            else:
                assert response.status_code == 503
    assert calls == ["primary", "primary", "primary", "standby"]


@pytest.mark.parametrize("failure", ["cancel", "in_band", "disconnect"])
async def test_gateway_stream_never_replays_or_reads_ahead(monkeypatch, failure):
    events = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            events.append("first")
            yield b'data: {"choices":[{"delta":{"content":"error"}}]}\r\n\r\n'
            events.append("second")
            if failure == "disconnect":
                raise httpx.ReadError("disconnect")
            yield b'data: {"error":{"message":"provider diagnostic"}}\n\n'

        async def aclose(self):
            events.append("closed")

    async def send(self, request):
        events.append("request")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=Stream()
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    sync, client = gateway_http_clients("standby")
    sync.close()
    async with client, client.stream("POST", _URL, json=_BODY) as response:
        lines = response.aiter_lines()
        assert '"content":"error"' in await anext(lines)
        assert events == ["request", "first"]
        if failure != "cancel":
            with pytest.raises(httpx.ReadError) as error:
                async for _ in lines:
                    pass
            assert "diagnostic" not in str(error.value)
    assert events.count("request") == events.count("closed") == 1


async def test_gateway_cancelled_request_does_not_call_standby(monkeypatch):
    started = asyncio.Event()
    models = []

    async def send(self, request):
        models.append(json.loads(request.content)["model"])
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    sync, client = gateway_http_clients("standby")
    sync.close()
    async with client:
        task = asyncio.create_task(client.post(_URL, json=_BODY))
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert models == ["primary"]


async def test_nonstream_error_and_sse_do_not_disclose_deployment(monkeypatch):
    def sse(self, request):
        return httpx.Response(
            200,
            headers={"content-type": "Text/Event-Stream; charset=utf-8"},
            text='data: {"model":"hidden","choices":[]}\n\ndata: [DONE]\n\n',
        )

    async def unexpected(self, request):
        return httpx.Response(200, json={"error": {"message": "provider diagnostic"}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", sse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unexpected)
    client, async_client = gateway_http_clients(None, public_model="public")
    with client:
        result = client.post(_URL, json=_BODY)
        assert "public" in result.text and "hidden" not in result.text
        rejected = client.post(_URL, json={**_BODY, "stream": False})
        assert rejected.status_code == 502 and "hidden" not in rejected.text
    async with async_client:
        for streaming in (True, False):
            error = await async_client.post(_URL, json={**_BODY, "stream": streaming})
            assert error.status_code == 502
            assert "diagnostic" not in error.text
