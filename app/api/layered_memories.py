"""Authenticated management endpoints for cloud hierarchical long-term memory."""

import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from app.agents import DEFAULT_AGENT
from app.api.dependencies import get_agent, repository
from app.core import settings
from app.core.exceptions import ServiceError
from app.schemas.api import ApiResponse, api_success
from app.schemas.layered_memory import (
    LayeredCategory,
    LayeredMemoryCreate,
    LayeredMemoryDeleteResult,
    LayeredMemoryItem,
    LayeredMemoryLineage,
    LayeredMemoryList,
    LayeredMemorySummary,
    LayeredMemoryUpdate,
    MemoryLayer,
    MemoryUserId,
    ReflectionRunResult,
)
from app.services.auth import Principal, authorize_thread, bind_user
from app.services.memory.layered_store import LayeredMemoryService
from app.services.memory.reflection import MemoryReflectionService, get_reflection_service
from app.services.messages import messages_from_checkpoint

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/layered-memories", tags=["layered-memories"])


class ReflectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1, max_length=128)


async def layered_access(
    request: Request,
    user_id: Annotated[MemoryUserId | None, Query()] = None,
) -> tuple[LayeredMemoryService, str]:
    identity = request.state.principal
    if identity.admin and user_id is None:
        raise HTTPException(422, "user_id is required for trusted service credentials")
    bound_user = bind_user(identity, user_id)
    if not settings.LAYERED_MEMORY_ENABLED:
        raise HTTPException(503, "Layered cloud memory is disabled")
    agent = get_agent(DEFAULT_AGENT)
    store = getattr(agent, "store", None)
    if store is None:
        raise HTTPException(503, "Layered memory store is unavailable")
    return LayeredMemoryService(store), bound_user


LayeredAccess = Annotated[tuple[LayeredMemoryService, str], Depends(layered_access)]


@router.get("", response_model=ApiResponse[LayeredMemoryList])
async def list_layered_memories(
    access: LayeredAccess,
    layer: MemoryLayer | None = None,
    scope: str | None = None,
    category: LayeredCategory | None = None,
    enabled: bool | None = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
    include_inactive: bool = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> ApiResponse[LayeredMemoryList]:
    service, user_id = access
    return api_success(
        await service.list_items(
            user_id,
            layer=layer,
            scope=scope,
            category=category,
            enabled=enabled,
            q=q,
            include_inactive=include_inactive,
            limit=limit,
        )
    )


@router.get("/summary", response_model=ApiResponse[LayeredMemorySummary])
async def layered_memory_summary(
    access: LayeredAccess,
) -> ApiResponse[LayeredMemorySummary]:
    service, user_id = access
    return api_success(await service.get_summary(user_id))


@router.get("/{memory_id}", response_model=ApiResponse[LayeredMemoryItem])
async def get_layered_memory(
    memory_id: UUID,
    access: LayeredAccess,
) -> ApiResponse[LayeredMemoryItem]:
    service, user_id = access
    item = await service.get_item(user_id, memory_id)
    if item is None or item.is_deleted:
        raise HTTPException(404, "Layered memory not found")
    return api_success(item)


@router.post("", response_model=ApiResponse[LayeredMemoryItem])
async def upsert_layered_memory(
    body: LayeredMemoryCreate,
    access: LayeredAccess,
) -> ApiResponse[LayeredMemoryItem]:
    service, user_id = access
    item, _ = await service.upsert_item(user_id, body)
    return api_success(item)


@router.patch("/{memory_id}", response_model=ApiResponse[LayeredMemoryItem])
async def update_layered_memory(
    memory_id: UUID,
    body: LayeredMemoryUpdate,
    access: LayeredAccess,
) -> ApiResponse[LayeredMemoryItem]:
    service, user_id = access
    try:
        updated = await service.update_item(user_id, memory_id, body)
    except ValueError:
        raise HTTPException(409, "Layered memory revision conflict") from None
    if updated is None:
        raise HTTPException(404, "Layered memory not found")
    return api_success(updated)


@router.delete("/{memory_id}", response_model=ApiResponse[LayeredMemoryDeleteResult])
async def forget_layered_memory(
    memory_id: UUID,
    access: LayeredAccess,
) -> ApiResponse[LayeredMemoryDeleteResult]:
    service, user_id = access
    deleted = await service.forget_item(user_id, memory_id)
    if not deleted:
        raise HTTPException(404, "Layered memory not found")
    return api_success(LayeredMemoryDeleteResult(deleted_count=1))


@router.delete("", response_model=ApiResponse[LayeredMemoryDeleteResult])
async def forget_all_layered_memories(
    access: LayeredAccess,
) -> ApiResponse[LayeredMemoryDeleteResult]:
    service, user_id = access
    return api_success(await service.forget_all(user_id))


@router.get("/{memory_id}/lineage", response_model=ApiResponse[LayeredMemoryLineage])
async def layered_memory_lineage(
    memory_id: UUID,
    access: LayeredAccess,
) -> ApiResponse[LayeredMemoryLineage]:
    service, user_id = access
    lineage = await service.get_lineage(user_id, memory_id)
    if lineage is None:
        raise HTTPException(404, "Layered memory not found")
    return api_success(lineage)


@router.post("/reflect", response_model=ApiResponse[ReflectionRunResult])
async def trigger_reflection(
    body: ReflectRequest,
    request: Request,
    access: LayeredAccess,
) -> ApiResponse[ReflectionRunResult]:
    service, user_id = access
    if not settings.LAYERED_MEMORY_REFLECTION_ENABLED:
        raise HTTPException(503, "Memory reflection is disabled")
    agent = get_agent(DEFAULT_AGENT)
    repo = repository(request)
    # Even a trusted caller may only extract from the target user's own thread.
    target = Principal(user_id=user_id) if repo is not None else request.state.principal
    await authorize_thread(repo, agent, body.thread_id, DEFAULT_AGENT, target)
    saver = getattr(agent, "checkpointer", None)
    if saver is None:
        raise HTTPException(503, "Conversation checkpointer is unavailable")
    checkpoint = await saver.aget_tuple(RunnableConfig(configurable={"thread_id": body.thread_id}))
    if checkpoint:
        metadata = checkpoint.metadata or {}
        if repo is None or "user_id" in metadata or "agent_id" in metadata:
            if metadata.get("user_id") != user_id or metadata.get("agent_id") != DEFAULT_AGENT:
                raise ServiceError(403, "Thread ownership cannot be verified")
    messages = messages_from_checkpoint(checkpoint.checkpoint) if checkpoint else []
    reflection = get_reflection_service() or MemoryReflectionService()
    result = await reflection.reflect_now(
        user_id=user_id,
        thread_id=body.thread_id,
        messages=messages,
        store=service.store,
    )
    return api_success(result)
