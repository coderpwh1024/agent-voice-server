"""Small non-indexed Store cursors for reflection jobs interrupted by a restart."""

import asyncio
import hashlib
import json
import logging
from typing import TYPE_CHECKING
from uuid import uuid4
from weakref import WeakValueDictionary

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore, SearchItem

from app.core.agent_ids import canonical_agent_id
from app.repositories.reflection import OwnerClaim
from app.services.messages import messages_from_checkpoint

if TYPE_CHECKING:
    from app.services.memory.reflection import MemoryReflectionService

logger = logging.getLogger(__name__)
_PREFIX = ("pending_reflections",)


def _key(user_id: str, thread_id: str) -> str:
    return hashlib.sha256(json.dumps([user_id, thread_id]).encode()).hexdigest()


class PendingReflections:
    def __init__(self, store: BaseStore) -> None:
        self.store = store
        self.owner = uuid4().hex
        self.namespace = (*_PREFIX, self.owner)
        self._writing: dict[str, asyncio.Task[None]] = {}
        self._latest: dict[str, str] = {}
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def record(self, user_id: str, thread_id: str, run_id: str) -> asyncio.Task[None]:
        key = _key(user_id, thread_id)
        self._latest[key] = run_id
        if key in self._writing:
            return self._writing[key]

        async def write() -> None:
            try:
                async with self._locks.setdefault(key, asyncio.Lock()):
                    while key in self._latest:
                        latest = self._latest.pop(key)
                        try:
                            async with asyncio.timeout(5):
                                await self.store.aput(
                                    self.namespace,
                                    key,
                                    {"user_id": user_id, "thread_id": thread_id, "run_id": latest},
                                    index=False,
                                )
                        except Exception as exc:
                            logger.warning(
                                "Reflection cursor write failed error_type=%s", type(exc).__name__
                            )
            finally:
                self._writing.pop(key, None)

        task = asyncio.create_task(write(), name="reflection-cursor")
        self._writing[key] = task
        return task

    async def flush(self) -> None:
        await asyncio.gather(*self._writing.values())

    async def complete(self, user_id: str, thread_id: str, run_id: str) -> None:
        key = _key(user_id, thread_id)
        # A later turn can already be debouncing while an earlier model call completes.
        async with self._locks.setdefault(key, asyncio.Lock()):
            item = await self.store.aget(self.namespace, key)
            if item and item.value.get("run_id") == run_id:
                await self.store.adelete(self.namespace, key)

    async def recover(
        self,
        service: "MemoryReflectionService",
        saver: BaseCheckpointSaver,
        agent_id: str,
        claim: OwnerClaim,
    ) -> None:
        """Replay one job at a time, skipping active siblings and retaining transient failures."""
        try:
            # Deleting the last cursor removes its namespace in PostgreSQL.
            owners = []
            while page := await self.store.alist_namespaces(prefix=_PREFIX, offset=len(owners)):
                owners.extend(page)
                if len(page) < 100:
                    break
            for namespace in owners:
                if len(namespace) != 2 or namespace == self.namespace:
                    continue
                async with claim(namespace[1]) as acquired:
                    if acquired:
                        await self._drain(namespace, service, saver, agent_id)
        except Exception as exc:
            logger.warning("Reflection recovery failed error_type=%s", type(exc).__name__)

    async def _drain(
        self,
        namespace: tuple[str, ...],
        service: "MemoryReflectionService",
        saver: BaseCheckpointSaver,
        agent_id: str,
    ) -> None:
        retained = 0
        while rows := await self.store.asearch(namespace, limit=32, offset=retained):
            for row in rows:
                try:
                    if row.namespace == namespace and await self._replay(
                        service, saver, agent_id, row
                    ):
                        await self.store.adelete(namespace, row.key)
                        continue
                except Exception as exc:
                    logger.warning("Reflection replay failed error_type=%s", type(exc).__name__)
                retained += 1

    async def _replay(
        self,
        service: "MemoryReflectionService",
        saver: BaseCheckpointSaver,
        agent_id: str,
        row: SearchItem,
    ) -> bool:
        user = row.value.get("user_id")
        thread = row.value.get("thread_id")
        run = row.value.get("run_id")
        if not isinstance(user, str) or not isinstance(thread, str) or not isinstance(run, str):
            return True
        if not user or not thread or not run or row.key != _key(user, thread):
            return True
        # The graph generates the final checkpoint ID only after the entrypoint returns.
        # Look up this run's committed output, never the input or a later conversation.
        config = RunnableConfig(configurable={"thread_id": thread, "checkpoint_ns": ""})
        filters = {"source": "loop", "user_id": user, "execution_run_id": run}
        checkpoints = [cp async for cp in saver.alist(config, filter=filters, limit=1)]
        if not checkpoints:
            return True
        cp = checkpoints[0]
        agent = cp.metadata.get("agent_id")
        if (
            cp.config.get("configurable", {}).get("thread_id") != thread
            or any(cp.metadata.get(k) != v for k, v in filters.items())
            or not isinstance(agent, str)
            or canonical_agent_id(agent) != agent_id
        ):
            return True
        messages = messages_from_checkpoint(cp.checkpoint)[-12:]
        return await service.reflect_recovered(user, thread, messages, self.store)
