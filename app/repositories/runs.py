"""Keep each run's owner and Langfuse trace in the same PostgreSQL record."""

import asyncio
from datetime import datetime
from typing import Any, LiteralString, cast

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.sql import SQL
from psycopg_pool import AsyncConnectionPool

from app.core.exceptions import ServiceError
from app.models import SQL_DIRECTORY


class RunRepository:
    def __init__(self, conninfo: str):
        self.conninfo = conninfo
        self.pool = AsyncConnectionPool[AsyncConnection[dict[str, Any]]](
            conninfo,
            min_size=1,
            max_size=8,
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )

    async def open(self) -> None:
        ddl = await asyncio.to_thread(
            SQL_DIRECTORY.joinpath("create_app_runs.sql").read_text, encoding="utf-8"
        )
        await self.pool.open(wait=True)
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(824567121)")
            await conn.execute(SQL(cast(LiteralString, ddl)))

    async def close(self) -> None:
        await self.pool.close()

    async def register_run(
        self, run_id: str, user_id: str, thread_id: str, *, trace_id: str | None = None
    ) -> str | None:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO app_runs(run_id, user_id, thread_id, langfuse_trace_id)
                VALUES (%s, %s, %s, %s) ON CONFLICT (run_id) DO NOTHING
                """,
                (run_id, user_id, thread_id, trace_id),
            )
            if cursor.rowcount == 1:
                return trace_id
        # An AG-UI resume may reuse the ID. Never replace the original owner or trace.
        return await self.run_trace_id(run_id, user_id, thread_id=thread_id)

    async def run_user_id(self, run_id: str, thread_id: str) -> str | None:
        """Recover the generated owner for trusted AG-UI clients resuming a run."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT user_id FROM app_runs WHERE run_id = %s AND thread_id = %s",
                    (run_id, thread_id),
                )
            ).fetchone()
        return row["user_id"] if row else None

    async def run_trace(
        self, run_id: str, user_id: str | None, *, thread_id: str | None = None
    ) -> tuple[str | None, datetime | None]:
        """Return (trace_id, created_at). Only a trusted service principal may omit user_id."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    """
                    SELECT langfuse_trace_id, created_at FROM app_runs
                    WHERE run_id = %s AND (%s::text IS NULL OR user_id = %s)
                      AND (%s::text IS NULL OR thread_id = %s)
                    """,
                    (run_id, user_id, user_id, thread_id, thread_id),
                )
            ).fetchone()
        if row is None and user_id is not None:
            raise ServiceError(403, "Run belongs to another user or thread")
        return (row["langfuse_trace_id"], row["created_at"]) if row else (None, None)

    async def run_trace_id(
        self, run_id: str, user_id: str | None, *, thread_id: str | None = None
    ) -> str | None:
        """Only a trusted service principal may omit user_id."""
        trace_id, _ = await self.run_trace(run_id, user_id, thread_id=thread_id)
        return trace_id
