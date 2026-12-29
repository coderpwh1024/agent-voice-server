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
    [(302, 1), (400, 1), (401, 1), (403, 1), (429, 2), (500, 1), (502, 2), (503, 2), (504, 2)],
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


@pytest.mark.parametrize(
    ("failure", "attempts"),
    [
        (httpx.ConnectTimeout, ["primary", "standby"]),
        (httpx.ReadTimeout, ["primary", "standby"]),
        (httpx.WriteTimeout, ["primary"]),
        (httpx.PoolTimeout, ["primary"]),
    ],
)
async def test_only_pre_response_connect_and_read_timeouts_retry_once(
    monkeypatch, failure, attempts
):
    calls = []

    def handle(self, request):
        calls.append(json.loads(request.content)["model"])
        raise failure("unavailable")

    async def ahandle(self, request):
        handle(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", ahandle)
    sync, client = gateway_http_clients("standby")
    with sync, pytest.raises(failure):
        sync.post(_URL, json=_BODY)
    async with client:
        with pytest.raises(failure):
            await client.post(_URL, json=_BODY)
    assert calls == attempts * 2


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("prefix", [b"", b"data: ", b": keepalive\n\n"])
async def test_body_timeout_only_replays_before_first_raw_byte(monkeypatch, stream, prefix):
    calls = []

    class Stalled(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self):
            if prefix:
                yield prefix
            raise httpx.ReadTimeout("stalled")

        async def __aiter__(self):
            for chunk in self:
                yield chunk

        def close(self):
            calls.append("closed")

        async def aclose(self):
            self.close()

    def handle(self, request):
        model = json.loads(request.content)["model"]
        calls.append(model)
        headers = {"content-type": "text/event-stream" if stream else "application/json"}
        if model == "primary":
            return httpx.Response(200, headers=headers, stream=Stalled())
        data = json.dumps({"model": model, "choices": []})
        return httpx.Response(200, headers=headers, text=f"data: {data}\n\n" if stream else data)

    async def ahandle(self, request):
        return handle(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", ahandle)
    sync, client = gateway_http_clients("standby", public_model="public")
    body = {**_BODY, "stream": stream}
    with sync:
        if prefix:
            with pytest.raises(httpx.ReadTimeout):
                sync.post(_URL, json=body)
        else:
            result = sync.post(_URL, json=body)
            assert "public" in result.text and "standby" not in result.text
    async with client:
        if prefix:
            with pytest.raises(httpx.ReadTimeout):
                await client.post(_URL, json=body)
        else:
            result = await client.post(_URL, json=body)
            assert "public" in result.text and "standby" not in result.text
    assert calls == (["primary", "closed"] + ([] if prefix else ["standby"])) * 2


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


async def test_read_timeout_sse_failover_still_sanitizes_model_and_errors(monkeypatch):
    class TimeoutStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ReadTimeout("slow")
            yield b""

    models = []

    async def send(self, request):
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == "primary":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=TimeoutStream(),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"model":"standby","choices":[{"delta":{"content":"ok"}}]}\n\n'
                'data: {"error":{"message":"secret upstream error"}}\n\n'
            ),
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    sync, async_client = gateway_http_clients("standby", public_model="public")
    sync.close()
    async with async_client, async_client.stream("POST", _URL, json=_BODY) as response:
        lines = response.aiter_lines()
        first = await anext(lines)
        assert json.loads(first.removeprefix("data: "))["model"] == "public"
        assert "standby" not in first
        with pytest.raises(httpx.ReadError) as exc:
            async for _ in lines:
                pass
        assert "secret upstream error" not in str(exc.value)
    assert models == ["primary", "standby"]
