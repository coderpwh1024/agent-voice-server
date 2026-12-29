"""Bounded, same-origin failover before the first response byte."""

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx

# Cached clients may be used in separate event loops by online evaluations.
# Never carry idle sockets across loops or retain them after credential rotation.
_LIMITS = httpx.Limits(max_keepalive_connections=0, max_connections=100)
_TRANSIENT = {429, 502, 503, 504}
_SAFE_ERROR = {"error": {"message": "Model gateway request failed"}}


def _payload(request: httpx.Request) -> dict[str, Any] | None:
    try:
        data = json.loads(request.content)
    except (ValueError, httpx.RequestNotRead):
        return None
    return data if isinstance(data, dict) else None


def _media_type(response: httpx.Response) -> str:
    return response.headers.get("content-type", "").partition(";")[0].strip().lower()


def _error_response(response: httpx.Response) -> httpx.Response:
    return httpx.Response(response.status_code if response.is_error else 502, json=_SAFE_ERROR)


def _alternate[T](
    send: Callable[[httpx.Request], T],
    request: httpx.Request,
    payload: dict[str, Any] | None,
    alias: str | None,
) -> Callable[[], T] | None:
    # Re-enter the transport once. An alternate request already has the fallback
    # model name, so it can never receive another retry.
    if (
        not alias
        or not payload
        or request.method != "POST"
        or not request.url.path.endswith("/chat/completions")
        or not payload.get("model")
        or payload["model"] == alias
    ):
        return None

    def retry() -> T:
        headers = request.headers.copy()
        headers.pop("content-length", None)
        return send(
            httpx.Request(
                "POST",
                request.url,
                headers=headers,
                json={**payload, "model": alias},
                extensions=request.extensions.copy(),
            )
        )

    return retry


def _safe_line(line: str, public_model: str | None) -> bytes:
    # Chat completions use one JSON object per SSE data line, including tool deltas.
    if line.startswith("data:") and line[5:].strip() != "[DONE]":
        try:
            data = json.loads(line[5:])
        except ValueError:
            data = None
        if not isinstance(data, dict) or data.get("error"):
            raise httpx.ReadError("Model gateway stream failed")
        if public_model and "model" in data:
            data["model"] = public_model
            line = "data: " + json.dumps(data, ensure_ascii=False)
    return (line + "\n").encode()


class _Events(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(
        self,
        response: httpx.Response,
        public_model: str | None,
        retry: Callable[[], httpx.Response] | None,
        aretry: Callable[[], Awaitable[httpx.Response]] | None,
    ):
        self.public_model = public_model
        self.response = response
        self.retry = retry
        self.aretry = aretry

    def __iter__(self) -> Iterator[bytes]:
        try:
            for line in self.response.iter_lines():
                self.retry = None
                yield _safe_line(line, self.public_model)
        except httpx.ReadTimeout:
            # Even a partial line or an SSE comment commits the response.
            if self.response.num_bytes_downloaded or self.retry is None:
                raise
            self.response.close()
            self.response = self.retry()
            if not self.response.is_success:
                raise httpx.ReadError("Model gateway stream failed") from None
            for line in self.response.iter_lines():
                yield _safe_line(line, self.public_model)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for line in self.response.aiter_lines():
                self.aretry = None
                yield _safe_line(line, self.public_model)
        except httpx.ReadTimeout:
            if self.response.num_bytes_downloaded or self.aretry is None:
                raise
            await self.response.aclose()
            self.response = await self.aretry()
            if not self.response.is_success:
                raise httpx.ReadError("Model gateway stream failed") from None
            async for line in self.response.aiter_lines():
                yield _safe_line(line, self.public_model)

    def close(self) -> None:
        self.response.close()

    async def aclose(self) -> None:
        await self.response.aclose()


def _stream(
    payload: dict[str, Any] | None,
    response: httpx.Response,
    public_model: str | None,
    *,
    retry: Callable[[], httpx.Response] | None = None,
    aretry: Callable[[], Awaitable[httpx.Response]] | None = None,
) -> httpx.Response | None:
    if (
        payload
        and payload.get("stream")
        and response.is_success
        and _media_type(response) == "text/event-stream"
    ):
        return httpx.Response(
            response.status_code,
            headers={"content-type": "text/event-stream"},
            stream=_Events(response, public_model, retry, aretry),
        )
    return None


def _wants_json(payload: dict[str, Any] | None, response: httpx.Response) -> bool:
    return (
        payload is not None
        and not payload.get("stream")
        and response.is_success
        and _media_type(response) != "text/event-stream"
    )


def _json_result(response: httpx.Response, public_model: str | None) -> httpx.Response:
    # Never expose redirects, diagnostics or cookies, including in-band errors.
    try:
        data = response.json()
    except (ValueError, httpx.ResponseNotRead):
        data = None
    if isinstance(data, dict) and not data.get("error") and "choices" in data:
        if public_model:
            data["model"] = public_model
        return httpx.Response(response.status_code, json=data)
    return _error_response(response)


class _SyncGateway(httpx.HTTPTransport):
    def __init__(self, alias: str | None, public_model: str | None):
        super().__init__(trust_env=False, limits=_LIMITS)
        self.public_model = public_model
        self.alias = alias

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        payload = _payload(request)
        retry = _alternate(self.handle_request, request, payload, self.alias)
        response = None
        try:
            response = super().handle_request(request)
            if stream := _stream(payload, response, self.public_model, retry=retry):
                return stream
            try:
                if _wants_json(payload, response):
                    response.read()
                    return _json_result(response, self.public_model)
                if not retry or response.status_code not in _TRANSIENT:
                    return _error_response(response)
            finally:
                response.close()
        except (httpx.ConnectTimeout, httpx.ReadTimeout):
            if not retry or (response is not None and response.num_bytes_downloaded):
                raise
        return retry()


class _AsyncGateway(httpx.AsyncHTTPTransport):
    def __init__(self, alias: str | None, public_model: str | None):
        super().__init__(trust_env=False, limits=_LIMITS)
        self.public_model = public_model
        self.alias = alias

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        payload = _payload(request)
        retry = _alternate(self.handle_async_request, request, payload, self.alias)
        response = None
        try:
            response = await super().handle_async_request(request)
            if stream := _stream(payload, response, self.public_model, aretry=retry):
                return stream
            try:
                if _wants_json(payload, response):
                    await response.aread()
                    return _json_result(response, self.public_model)
                if not retry or response.status_code not in _TRANSIENT:
                    return _error_response(response)
            finally:
                await response.aclose()
        except (httpx.ConnectTimeout, httpx.ReadTimeout):
            if not retry or (response is not None and response.num_bytes_downloaded):
                raise
        return await retry()


def gateway_http_clients(
    fallback_alias: str | None, *, public_model: str | None = None
) -> tuple[httpx.Client, httpx.AsyncClient]:
    """Use the same origin and virtual key for the sole approved alternate."""
    return (
        httpx.Client(
            transport=_SyncGateway(fallback_alias, public_model),
            trust_env=False,
            follow_redirects=False,
        ),
        httpx.AsyncClient(
            transport=_AsyncGateway(fallback_alias, public_model),
            trust_env=False,
            follow_redirects=False,
        ),
    )
