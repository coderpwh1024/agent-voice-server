"""Read-only media summaries and PostgreSQL completion signals."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, Literal

from psycopg import AsyncConnection
from psycopg.sql import SQL
from psycopg_pool import AsyncConnectionPool

type MediaKind = Literal["image", "video"]
type MediaPool = AsyncConnectionPool[AsyncConnection[dict[str, Any]]]


async def media_statuses(
    pool: MediaPool, kind: MediaKind, user_id: int, task_id: int | None
) -> list[dict[str, Any]]:
    # Include the latest records as well as older jobs still running. No prompts or asset URLs.
    if kind == "image":
        source = SQL("image_work_queue")
        columns = SQL("id, status")
        active = SQL("status IN ('QUEUED','SUBMITTING','PENDING','RUNNING','STORING')")
    else:
        source = SQL("video_generation_tasks")
        columns = SQL("id, status, storage_status")
        active = SQL("""status IN ('QUEUED','SUBMITTING','PENDING','RUNNING')
            OR (status = 'SUCCEEDED' AND storage_status <> 'STORED')""")
    where = SQL("user_id = %s AND is_delete = 0")
    params = [user_id]
    if task_id is not None:
        where += SQL(" AND id = %s")
        params.append(task_id)
    async with pool.connection() as conn:
        rows = await conn.execute(
            SQL("""
                (SELECT {columns} FROM {source} WHERE {where} ORDER BY id DESC LIMIT 5)
                UNION
                (SELECT {columns} FROM {source} WHERE {where} AND ({active})
                    ORDER BY id DESC LIMIT 10)
                ORDER BY id DESC
            """).format(columns=columns, source=source, where=where, active=active),
            params * 2,
        )
        return await rows.fetchall()


async def signal_completion(pool: MediaPool, kind: MediaKind, task_id: int) -> None:
    async with pool.connection() as conn:
        await conn.execute("SELECT pg_notify('voice_media_ready', %s)", (f"{kind}:{task_id}",))


async def completion_signals(conninfo: str, ready: asyncio.Event) -> AsyncGenerator[str]:
    # LISTEN is session-scoped. Never leave a subscribed connection in a request pool.
    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute("LISTEN voice_media_ready")
        ready.set()
        async for notification in conn.notifies():
            yield notification.payload


async def completed_media(pool: MediaPool, kind: MediaKind, task_id: int) -> dict[str, Any] | None:
    """Treat notifications only as hints. Obtain the actual destination and data from the row."""
    async with pool.connection() as conn:
        if kind == "image":
            row = await conn.execute(
                """
                SELECT user_id, thread_id, id, title, status, image_url, source_image_id,
                       error_code, size, create_time, NULL AS loop_root_image_id, NULL AS loop_version
                FROM image_generation_tasks WHERE id = %s AND is_delete = 0 AND thread_id IS NOT NULL
                UNION ALL
                SELECT user_id, thread_id, image_id, title, status, image_url, source_image_id,
                       error_code, size, create_time, root_image_id, version
                FROM image_edit_loop_versions WHERE image_id = %s AND is_delete = 0 AND thread_id IS NOT NULL
                """,
                (task_id, task_id),
            )
        else:
            row = await conn.execute(
                """
                SELECT user_id, thread_id, id, COALESCE(model, request_payload ->> 'model',
                       'happyhorse-1.1-t2v') AS model, first_frame_url, last_frame_url, title,
                       cover_url, task_id, status, storage_status, aliyun_video_url, qiniu_video_url,
                       qiniu_object_key, error_code, create_time, update_time
                FROM video_generation_tasks WHERE id = %s AND is_delete = 0 AND thread_id IS NOT NULL
                """,
                (task_id,),
            )
        return await row.fetchone()
