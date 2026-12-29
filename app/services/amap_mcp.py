"""Connect directly to the official Amap Maps MCP service."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult

from app.core.settings import Settings

logger = logging.getLogger(__name__)
_http_5xx: ContextVar[asyncio.Event | None] = ContextVar("amap_http_5xx", default=None)


class AmapMcpPlaceholderKey(ValueError):
    """The Nacos Amap key still has its initial placeholder value."""


class AmapQuotaExceeded(RuntimeError):
    """The provider rejected the request before or during an MCP session."""


@contextmanager
def _distinguish_server_errors() -> Generator[None, None, None]:
    # MCP maps both 4xx and 5xx to a generic RPC error. The HTTP hook runs in
    # the caller's context, so parallel failures retain their own retry semantics.
    failed = asyncio.Event()
    token = _http_5xx.set(failed)
    try:
        yield
    except Exception as exc:
        if failed.is_set():
            raise ConnectionError("Amap server error") from exc
        raise
    finally:
        _http_5xx.reset(token)


async def call_amap_tool(client: Client, name: str, args: dict[str, Any]) -> CallToolResult:
    with _distinguish_server_errors():
        return await client.call_tool(name, args)


async def _check_response(response: httpx2.Response) -> None:
    if response.is_error:
        logger.error(
            "Amap MCP HTTP failure method=%s status=%s",
            response.request.method,
            response.status_code,
        )
    if response.request.method != "POST":
        return
    if response.is_server_error and (failed := _http_5xx.get()) is not None:
        failed.set()
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return
    await response.aread()
    try:
        payload = response.json()
    except ValueError:
        return
    if (
        not isinstance(payload, dict)
        or "jsonrpc" in payload
        or payload.get("status") not in (0, "0")
    ):
        return
    code = str(payload.get("infocode", ""))
    if len(code) != 5 or not code.isascii() or not code.isdigit():
        return
    logger.error(
        "Amap MCP provider failure http_status=%s provider_code=%s",
        response.status_code,
        code,
    )
    if "DAILY_QUERY_OVER_LIMIT" in str(payload.get("info", "")):
        raise AmapQuotaExceeded
    raise RuntimeError(f"Amap MCP provider error: {code}")


class AmapMcpService:
    def __init__(self, config: Settings) -> None:
        config.require_amap_mcp_configuration()
        url = config.AMAP_MCP_URL
        key = config.AMAP_MAPS_API_KEY
        if not config.AMAP_MCP_ENABLED or url is None or key is None:
            raise ValueError("Amap MCP is not configured")
        self.url = url
        self._api_key = key
        self.timeout = config.AMAP_MCP_TIMEOUT_SECONDS

    @asynccontextmanager
    async def connect(self) -> AsyncGenerator[Client, None]:
        key = self._api_key.get_secret_value().strip()
        if key.upper() == "XXXXXXX":
            raise AmapMcpPlaceholderKey
        logger.info("Connecting to official Amap MCP")
        async with httpx2.AsyncClient(
            params={"key": key},
            timeout=httpx2.Timeout(self.timeout, read=300),
            follow_redirects=False,
            max_redirects=0,
            event_hooks={"response": [_check_response]},
        ) as http_client:
            with _distinguish_server_errors():
                async with Client(
                    streamable_http_client(self.url, http_client=http_client),
                    read_timeout_seconds=self.timeout,
                    mode="legacy",
                ) as client:
                    logger.info("Official Amap MCP session initialized")
                    yield client
