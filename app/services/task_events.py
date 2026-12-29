"""Fan out stored media results to the originating account and conversation."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager, suppress
from datetime import UTC, datetime
from typing import Any

from app.models.image import ImageClaim
from app.models.video import VideoRecord, video_is_terminal, video_task_data
from app.repositories.media import (
    MediaKind,
    MediaPool,
    completed_media,
    completion_signals,
    signal_completion,
)
from app.schemas.execution import ExecutionImage
from app.schemas.image import ImageStatus
from app.schemas.video import VideoTask

logger = logging.getLogger(__name__)


async def publish_media_event(
    kind: MediaKind, record: ImageClaim | VideoRecord, pool: MediaPool
) -> None:
    if not record.thread_id:
        return
    try:
        async with asyncio.timeout(2):
            await signal_completion(pool, kind, record.id)
    except Exception as exc:
        # A failed notification must never repeat a completed external write.
        logger.warning("Media notification unavailable error_type=%s", type(exc).__name__)


async def _deliver(
    signal: str, pool: MediaPool, connections: dict[str, Any], *, images: bool, videos: bool
) -> None:
    match = re.fullmatch(r"(image|video):([1-9][0-9]{0,18})", signal)
    if not connections or not match:
        return
    kind: MediaKind = "image" if match[1] == "image" else "video"
    if not (images if kind == "image" else videos) or int(match[2]) >= 2**63:
        return
    row = await completed_media(pool, kind, int(match[2]))
    if not row:
        return
    if kind == "image":
        if ImageStatus(row["status"]).active:
            return
        data = ExecutionImage.model_validate(row).model_dump(mode="json")
    else:
        video = VideoTask.model_validate(row)
        if not video_is_terminal(video):
            return
        data = video_task_data(video)
    user_id = str(row["user_id"])
    event = {"type": f"{kind}.task", kind: data}
    recipients = [
        conn
        for conn in connections.values()
        if conn.authenticated_user_id == user_id == conn.session.user_id
        and conn.session.thread_id == row["thread_id"]
        and conn.session.expires_at > datetime.now(UTC)
        and conn.session.status != "closed"
    ]
    if recipients:
        await asyncio.gather(
            *(conn.notify_media(event) for conn in recipients), return_exceptions=True
        )


@asynccontextmanager
async def media_notifications(
    conninfo: str, pool: MediaPool, connections: dict[str, Any], *, images: bool, videos: bool
) -> AsyncIterator[None]:
    if not images and not videos:
        yield
        return

    ready = asyncio.Event()

    async def listen() -> None:
        while True:
            try:
                async with aclosing(completion_signals(conninfo, ready)) as signals:
                    async for signal in signals:
                        try:
                            async with asyncio.timeout(3):
                                await _deliver(
                                    signal, pool, connections, images=images, videos=videos
                                )
                        except Exception as exc:
                            logger.warning("Media event skipped error_type=%s", type(exc).__name__)
            except Exception as exc:
                logger.warning("Reconnecting media listener error_type=%s", type(exc).__name__)
            await asyncio.sleep(2)

    listener = asyncio.create_task(listen(), name="media-notifications")
    try:
        # Queries still work if the optional LISTEN connection is temporarily unavailable.
        with suppress(TimeoutError):
            await asyncio.wait_for(ready.wait(), timeout=3)
        yield
    finally:
        listener.cancel()
        with suppress(asyncio.CancelledError):
            await listener
