"""Session locks distinguish interrupted reflection owners from other live replicas."""

import hashlib
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from psycopg import AsyncConnection

OwnerClaim = Callable[[str], AbstractAsyncContextManager[bool]]


@asynccontextmanager
async def reflection_owner(conninfo: str, owner: str) -> AsyncGenerator[OwnerClaim, None]:
    # One dedicated session per process, independent of the checkpoint and Store pools.
    async with await AsyncConnection.connect(conninfo, autocommit=True) as conn:

        @asynccontextmanager
        async def claim(name: str) -> AsyncGenerator[bool, None]:
            digest = hashlib.sha256(f"reflection:{name}".encode()).digest()
            key = int.from_bytes(digest[:8], signed=True)
            row = await (await conn.execute("SELECT pg_try_advisory_lock(%s)", (key,))).fetchone()
            acquired = bool(row and row[0])
            try:
                yield acquired
            finally:
                if acquired and not conn.closed:
                    await conn.execute("SELECT pg_advisory_unlock(%s)", (key,))

        async with claim(owner) as acquired:
            if not acquired:
                raise RuntimeError("Reflection owner is already active")
            yield claim
