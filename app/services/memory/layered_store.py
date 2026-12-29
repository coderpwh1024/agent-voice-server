"""Hierarchical cloud long-term memory backed by LangGraph BaseStore with hot-tier caching."""

import asyncio
import logging
import re
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import monotonic
from typing import Any
from uuid import UUID
from weakref import WeakKeyDictionary

from langgraph.store.base import BaseStore, SearchItem
from pydantic import ValidationError

from app.core import settings
from app.schemas.layered_memory import (
    LayeredCategory,
    LayeredMemoryCreate,
    LayeredMemoryDeleteResult,
    LayeredMemoryItem,
    LayeredMemoryLayerStat,
    LayeredMemoryLineage,
    LayeredMemoryList,
    LayeredMemoryRecallContext,
    LayeredMemorySummary,
    LayeredMemoryUpdate,
    MemoryLayer,
    ProcedureDomain,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_FACT_KEY_HINTS: dict[str, set[str]] = {
    "home_city": {"住", "居住", "搬到", "搬家", "城市", "老家", "地址", "哪", "生活", "所在"},
    "preferred_name": {"叫", "名字", "称呼", "昵称"},
    "response_style": {"回答", "风格", "简短", "简洁", "详细", "语气"},
    "preference": {"喜欢", "偏好", "习惯", "讨厌", "忌口", "爱好", "爱吃", "不吃", "常喝"},
    "status": {"状态", "进度", "目前", "现在", "情况", "进展"},
    "decision": {"决定", "定下来", "方案", "采用", "确认", "敲定"},
}
_TOPIC_HINTS: dict[str, set[str]] = {
    "image": {"图片", "图像", "照片", "画", "海报", "封面", "配图"},
    "video": {"视频", "影片", "短片", "动画", "镜头", "成片"},
    "email": {"邮件", "邮箱", "发信", "预约", "通知"},
    "project": {"项目", "需求", "方案", "版本", "开发", "上线", "评审", "接口", "工作"},
}
_RECENT_RECAP_RE = re.compile(
    r"最近|近期|上次|之前|此前|过去|回顾|总结|盘点|记不记得|还记得|记得我|关于我|聊过|说过|提过|做过|安排|进展|计划|历史|以前",
    re.IGNORECASE,
)

_ALL_LAYERS: tuple[MemoryLayer, ...] = (
    "core_profile",
    "semantic_entity",
    "episodic",
    "procedural",
    "digest",
)
_HOT_LAYERS: frozenset[MemoryLayer] = frozenset({"core_profile", "procedural"})
_LAYER_NAMESPACE: dict[MemoryLayer, str] = {
    "core_profile": "core_profile",
    "semantic_entity": "entities",
    "episodic": "episodes",
    "procedural": "procedures",
    "digest": "digests",
}


def memory_namespace(user_id: str, layer: MemoryLayer) -> tuple[str, ...]:
    return ("layered_memory", user_id, _LAYER_NAMESPACE[layer])


def _lexical_terms(text: str) -> set[str]:
    lowered = text.lower()
    terms = set(_TOKEN_RE.findall(lowered))
    for segment in _CJK_RE.findall(lowered):
        if len(segment) == 1:
            terms.add(segment)
        else:
            for index in range(len(segment) - 1):
                terms.add(segment[index : index + 2])
    return terms


def _cjk_chars(text: str) -> set[str]:
    return {char for segment in _CJK_RE.findall(text) for char in segment}


def _term_matches_entity(label: str, query_terms: set[str]) -> bool:
    lowered = label.lower()
    if lowered in query_terms:
        return True
    return any(len(term) >= 2 and term in lowered for term in query_terms)


def _matches_query(item: LayeredMemoryItem, lowered_q: str, query_terms: set[str]) -> bool:
    fields: list[str] = [item.text, item.scope, *item.aliases]
    for optional in (item.subject, item.fact_key, item.topic, item.procedure_key, item.evidence):
        if optional:
            fields.append(optional)
    if any(lowered_q in field.lower() for field in fields):
        return True
    if not query_terms:
        return False
    item_terms: set[str] = set()
    for field in fields:
        item_terms |= _lexical_terms(field)
    return bool(query_terms & item_terms)


def _score_components(
    item: LayeredMemoryItem,
    query_terms: set[str],
    *,
    query_cjk: set[str] | None = None,
    scope: str | None = None,
    vector_score: float | None = None,
) -> tuple[float, float]:
    """Return (match_signal, total_score) separating query evidence from tie-breaking priors."""
    match_signal = float(vector_score) * 2.0 if vector_score is not None else 0.0
    if query_terms:
        item_terms = _lexical_terms(item.text)
        if item.subject:
            item_terms |= _lexical_terms(item.subject)
        if item.evidence:
            item_terms |= _lexical_terms(item.evidence)
        if item.scope and item.scope != "global":
            item_terms |= _lexical_terms(item.scope)
        for alias in item.aliases:
            item_terms |= _lexical_terms(alias)
        if item.fact_key and item.fact_key in _FACT_KEY_HINTS:
            item_terms |= _FACT_KEY_HINTS[item.fact_key]
        if item.topic and item.topic in _TOPIC_HINTS:
            item_terms |= _TOPIC_HINTS[item.topic]
        overlap = len(query_terms & item_terms)
        if overlap:
            match_signal += overlap / max(1.0, len(query_terms) ** 0.5)
        elif query_cjk:
            item_cjk = _cjk_chars(item.text)
            if item.subject:
                item_cjk |= _cjk_chars(item.subject)
            if item.evidence:
                item_cjk |= _cjk_chars(item.evidence)
            for alias in item.aliases:
                item_cjk |= _cjk_chars(alias)
            if item.fact_key and item.fact_key in _FACT_KEY_HINTS:
                item_cjk |= {
                    ch
                    for hint in _FACT_KEY_HINTS[item.fact_key]
                    for ch in hint
                    if "\u4e00" <= ch <= "\u9fff"
                }
            if item.topic and item.topic in _TOPIC_HINTS:
                item_cjk |= {
                    ch
                    for hint in _TOPIC_HINTS[item.topic]
                    for ch in hint
                    if "\u4e00" <= ch <= "\u9fff"
                }
            char_overlap = len(query_cjk & item_cjk)
            if char_overlap >= 2 or (char_overlap == 1 and item.fact_key is not None):
                match_signal += 0.6 + 0.1 * char_overlap
        if item.subject and _term_matches_entity(item.subject, query_terms):
            match_signal += 1.5
        if any(_term_matches_entity(alias, query_terms) for alias in item.aliases):
            match_signal += 1.2
    prior = 0.0
    if scope and item.scope == scope:
        prior += 0.8
    elif item.scope == "global":
        prior += 0.2
    prior += min(0.5, item.reinforcement_count * 0.05) + item.confidence * 0.2
    return match_signal, match_signal + prior


def score_memory_relevance(
    item: LayeredMemoryItem,
    query_terms: set[str],
    *,
    query_cjk: set[str] | None = None,
    scope: str | None = None,
    vector_score: float | None = None,
) -> float:
    """Compute bounded hybrid relevance score combining lexical, entity, scope and vector signals."""
    _, total = _score_components(
        item,
        query_terms,
        query_cjk=query_cjk,
        scope=scope,
        vector_score=vector_score,
    )
    return total


class _HotTierCache:
    """Bounded in-process TTL cache for O(1) voice hot-path core profile and procedure reads."""

    def __init__(self) -> None:
        self._entries: dict[
            str, tuple[float, list[LayeredMemoryItem], list[LayeredMemoryItem]]
        ] = {}
        self._versions: dict[str, int] = {}

    def version(self, user_id: str) -> int:
        return self._versions.get(user_id, 0)

    def get(
        self, user_id: str, ttl_seconds: float
    ) -> tuple[list[LayeredMemoryItem], list[LayeredMemoryItem]] | None:
        entry = self._entries.get(user_id)
        if entry is None:
            return None
        stored_at, profile, procedures = entry
        if monotonic() - stored_at > ttl_seconds:
            self._entries.pop(user_id, None)
            return None
        return list(profile), list(procedures)

    def put(
        self,
        user_id: str,
        profile: list[LayeredMemoryItem],
        procedures: list[LayeredMemoryItem],
        *,
        expected_version: int | None = None,
    ) -> None:
        if expected_version is not None and self._versions.get(user_id, 0) != expected_version:
            return
        if len(self._entries) > 2048:
            oldest = next(iter(self._entries))
            self._entries.pop(oldest, None)
        self._entries[user_id] = (monotonic(), list(profile), list(procedures))

    def invalidate(self, user_id: str) -> None:
        self._versions[user_id] = self._versions.get(user_id, 0) + 1
        self._entries.pop(user_id, None)
        if len(self._versions) > 4096:
            oldest = next(iter(self._versions))
            self._versions.pop(oldest, None)


_store_caches: WeakKeyDictionary[BaseStore, _HotTierCache] = WeakKeyDictionary()


def _hot_cache_for(store: BaseStore) -> _HotTierCache:
    try:
        cache = _store_caches.get(store)
        if cache is None:
            cache = _HotTierCache()
            _store_caches[store] = cache
        return cache
    except TypeError:
        # Stores without weak-key support must not share user entries across backends.
        return _HotTierCache()


def reset_hot_cache() -> None:
    _store_caches.clear()


_active_layered_context: ContextVar[tuple[str, LayeredMemoryRecallContext] | None] = ContextVar(
    "active_layered_memory_context", default=None
)


@contextmanager
def layered_memory_scope(user_id: str, recall: LayeredMemoryRecallContext | None) -> Iterator[None]:
    token = _active_layered_context.set((user_id, recall) if recall is not None else None)
    try:
        yield
    finally:
        _active_layered_context.reset(token)


def active_layered_procedures(
    user_id: str, domain: ProcedureDomain | None = None
) -> list[LayeredMemoryItem]:
    current = _active_layered_context.get()
    if current is None or current[0] != user_id:
        return []
    return [
        item
        for item in current[1].procedures
        if item.enabled
        and not item.requires_confirmation
        and item.is_active
        and (domain is None or item.procedure_domain in {domain, "general", None})
    ]


def active_layered_memory_facts(user_id: str, *, max_chars: int = 1200) -> list[str]:
    """Return bounded, read-only memory snippets recalled for this user's current turn."""
    current = _active_layered_context.get()
    if current is None or current[0] != user_id or current[1].status != "available":
        return []
    recall = current[1]
    facts: list[str] = []
    used = 0
    for item in (*recall.core_profile, *recall.entities, *recall.episodes, *recall.digests):
        text = item.text.strip()
        if not text or text in facts:
            continue
        if used + len(text) > max_chars:
            remaining = max_chars - used
            if remaining >= 24:
                facts.append(text[:remaining])
            break
        facts.append(text)
        used += len(text)
    return facts


class LayeredMemoryService:
    """Manage hierarchical long-term memory across core, entity, episode, procedure and digest layers."""

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    @staticmethod
    def _parse_item(row: SearchItem | Any) -> LayeredMemoryItem | None:
        value = getattr(row, "value", row)
        if not isinstance(value, dict):
            return None
        try:
            return LayeredMemoryItem.model_validate(value)
        except ValidationError:
            logger.warning("Discarded invalid layered memory record from store")
            return None

    async def _load_layer_items(
        self, user_id: str, layer: MemoryLayer, *, limit: int = 200
    ) -> list[LayeredMemoryItem]:
        rows = await self.store.asearch(memory_namespace(user_id, layer), limit=limit)
        items: list[LayeredMemoryItem] = []
        for row in rows:
            item = self._parse_item(row)
            if item is not None and item.user_id == user_id:
                items.append(item)
        return items

    async def _load_hot_tier(
        self, user_id: str
    ) -> tuple[list[LayeredMemoryItem], list[LayeredMemoryItem], bool]:
        cache = _hot_cache_for(self.store)
        cached = cache.get(user_id, settings.LAYERED_MEMORY_HOT_CACHE_TTL_SECONDS)
        if cached is not None:
            return cached[0], cached[1], True
        version = cache.version(user_id)
        profile_rows, proc_rows = await asyncio.gather(
            self._load_layer_items(user_id, "core_profile", limit=64),
            self._load_layer_items(user_id, "procedural", limit=64),
        )
        active_profile = sorted(
            (item for item in profile_rows if item.is_active),
            key=lambda item: item.updated_at,
            reverse=True,
        )
        active_procs = sorted(
            (
                item
                for item in proc_rows
                if item.is_active and item.enabled and not item.requires_confirmation
            ),
            key=lambda item: item.updated_at,
            reverse=True,
        )
        cache.put(user_id, active_profile, active_procs, expected_version=version)
        return active_profile, active_procs, False

    async def _search_layer(
        self,
        user_id: str,
        layer: MemoryLayer,
        query: str,
        *,
        limit: int = 50,
    ) -> list[tuple[LayeredMemoryItem, float | None]]:
        ns = memory_namespace(user_id, layer)
        rows = await self.store.asearch(
            ns,
            query=query if settings.LAYERED_MEMORY_VECTOR_ENABLED and query.strip() else None,
            limit=limit,
        )
        results: list[tuple[LayeredMemoryItem, float | None]] = []
        for row in rows:
            item = self._parse_item(row)
            if item is not None and item.user_id == user_id:
                results.append((item, getattr(row, "score", None)))
        return results

    async def load_hot_recall(self, user_id: str) -> LayeredMemoryRecallContext:
        """Load only the O(1) cached core profile and active procedures for skill pre-checks."""
        if not settings.LAYERED_MEMORY_ENABLED:
            return LayeredMemoryRecallContext(status="disabled")
        started = monotonic()
        try:
            async with asyncio.timeout(settings.LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS):
                profile, procedures, cache_hit = await self._load_hot_tier(user_id)
            duration_ms = int((monotonic() - started) * 1000)
            logger.info(
                "Hot-tier layered memory loaded cache_hit=%s profile=%d procedures=%d duration_ms=%d",
                cache_hit,
                len(profile[:6]),
                len(procedures),
                duration_ms,
            )
            return LayeredMemoryRecallContext(
                core_profile=profile[:6],
                procedures=procedures,
                status="available",
                cache_hit=cache_hit,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            logger.warning("Hot-tier layered memory load failed error_type=%s", type(exc).__name__)
            return LayeredMemoryRecallContext(
                status="failed", duration_ms=int((monotonic() - started) * 1000)
            )

    async def retrieve_for_turn(
        self,
        user_id: str,
        query: str,
        *,
        scope: str | None = None,
    ) -> LayeredMemoryRecallContext:
        """Fetch core profile, procedures and relevant entities/episodes within voice latency budget."""
        if not settings.LAYERED_MEMORY_ENABLED:
            return LayeredMemoryRecallContext(status="disabled")
        started = monotonic()
        query_terms = _lexical_terms(query)
        query_cjk = _cjk_chars(query)
        try:
            async with asyncio.timeout(settings.LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS):
                (
                    (profile, procedures, cache_hit),
                    entity_rows,
                    episode_rows,
                    digest_rows,
                ) = await asyncio.gather(
                    self._load_hot_tier(user_id),
                    self._search_layer(user_id, "semantic_entity", query, limit=80),
                    self._search_layer(user_id, "episodic", query, limit=80),
                    self._search_layer(user_id, "digest", query, limit=30),
                )
        except TimeoutError:
            duration_ms = int((monotonic() - started) * 1000)
            logger.warning("Layered memory retrieval timed out duration_ms=%d", duration_ms)
            return LayeredMemoryRecallContext(status="timeout", duration_ms=duration_ms)
        except Exception as exc:
            duration_ms = int((monotonic() - started) * 1000)
            logger.error(
                "Layered memory retrieval failed error_type=%s duration_ms=%d",
                type(exc).__name__,
                duration_ms,
            )
            return LayeredMemoryRecallContext(status="failed", duration_ms=duration_ms)

        remaining = settings.LAYERED_MEMORY_MAX_CONTEXT_CHARS
        selected_profile: list[LayeredMemoryItem] = []
        for item in profile[:6]:
            if len(item.text) <= remaining:
                selected_profile.append(item)
                remaining -= len(item.text)

        def _pick(
            rows: list[tuple[LayeredMemoryItem, float | None]],
            max_items: int,
            min_lexical_for_match: bool = True,
        ) -> list[LayeredMemoryItem]:
            nonlocal remaining
            scored: list[tuple[float, LayeredMemoryItem]] = []
            for item, vec_score in rows:
                if not item.is_active:
                    continue
                if scope and item.scope not in {"global", scope}:
                    continue
                match_signal, relevance = _score_components(
                    item, query_terms, query_cjk=query_cjk, scope=scope, vector_score=vec_score
                )
                if (
                    min_lexical_for_match
                    and query_terms
                    and match_signal <= 0.0
                    and vec_score is None
                ):
                    continue
                scored.append((relevance, item))
            scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
            chosen: list[LayeredMemoryItem] = []
            for _, item in scored[:max_items]:
                if len(item.text) <= remaining:
                    chosen.append(item)
                    remaining -= len(item.text)
            return chosen

        selected_entities = _pick(entity_rows, 5, min_lexical_for_match=bool(query_terms))
        selected_episodes = _pick(episode_rows, 4, min_lexical_for_match=True)
        selected_digests = _pick(digest_rows, 2, min_lexical_for_match=True)
        recap_query = bool(_RECENT_RECAP_RE.search(query))
        recap_added = 0
        if recap_query:

            def _top_up_recent(
                rows: list[tuple[LayeredMemoryItem, float | None]],
                chosen: list[LayeredMemoryItem],
                max_items: int,
            ) -> int:
                nonlocal remaining
                if len(chosen) >= max_items:
                    return 0
                existing_ids = {item.id for item in chosen}
                candidates = [
                    item
                    for item, _ in rows
                    if item.is_active
                    and item.id not in existing_ids
                    and (not scope or item.scope in {"global", scope})
                ]
                candidates.sort(
                    key=lambda item: item.event_at or item.updated_at,
                    reverse=True,
                )
                added = 0
                for item in candidates:
                    if len(chosen) >= max_items:
                        break
                    if len(item.text) <= remaining:
                        chosen.append(item)
                        remaining -= len(item.text)
                        added += 1
                return added

            recap_added += _top_up_recent(digest_rows, selected_digests, 2)
            recap_added += _top_up_recent(episode_rows, selected_episodes, 4)
            recap_added += _top_up_recent(entity_rows, selected_entities, 5)

        duration_ms = int((monotonic() - started) * 1000)
        logger.info(
            "Layered memory retrieved cache_hit=%s profile=%d entities=%d episodes=%d "
            "digests=%d procedures=%d recap_fallback=%d duration_ms=%d",
            cache_hit,
            len(selected_profile),
            len(selected_entities),
            len(selected_episodes),
            len(selected_digests),
            len(procedures),
            recap_added,
            duration_ms,
        )
        return LayeredMemoryRecallContext(
            core_profile=selected_profile,
            entities=selected_entities,
            episodes=selected_episodes,
            digests=selected_digests,
            procedures=procedures,
            status="available",
            cache_hit=cache_hit,
            duration_ms=duration_ms,
        )

    async def upsert_item(
        self, user_id: str, payload: LayeredMemoryCreate
    ) -> tuple[LayeredMemoryItem, int]:
        """Insert a layered memory item, superseding conflicting active facts with the same key."""
        now = datetime.now(UTC)
        new_item = LayeredMemoryItem(
            user_id=user_id,
            layer=payload.layer,
            category=payload.category,
            scope=payload.scope,
            text=payload.text,
            evidence=payload.evidence,
            subject=payload.subject,
            aliases=payload.aliases,
            fact_key=payload.fact_key,
            topic=payload.topic,
            procedure_key=payload.procedure_key,
            procedure_domain=payload.procedure_domain,
            enabled=payload.enabled,
            requires_confirmation=payload.requires_confirmation,
            attribution=payload.attribution,
            confidence=payload.confidence,
            intent_status=payload.intent_status,
            task_ref=payload.task_ref,
            source_thread_id=payload.source_thread_id,
            source_turn_id=payload.source_turn_id,
            event_at=payload.event_at,
            valid_from=payload.valid_from or now,
            ingested_at=now,
            updated_at=now,
        )
        superseded_count = 0
        ns = memory_namespace(user_id, payload.layer)
        existing = await self._load_layer_items(user_id, payload.layer, limit=200)
        for old in existing:
            if not old.is_active:
                continue
            same_state = old.enabled == payload.enabled
            if payload.layer == "procedural":
                same_identity = old.procedure_key == payload.procedure_key
                same_flags = (
                    same_state and old.requires_confirmation == payload.requires_confirmation
                )
                # Repeated extraction must preserve the user's activation decision.
                same_state = (
                    old.scope == payload.scope
                    and old.procedure_domain == payload.procedure_domain
                    and (payload.attribution == "reflection" or same_flags)
                )
            elif payload.layer in {"core_profile", "semantic_entity"}:
                same_identity = (
                    old.scope == payload.scope
                    and old.subject == payload.subject
                    and old.fact_key == payload.fact_key
                    and (payload.fact_key is not None or old.text == payload.text)
                )
            elif payload.layer == "digest":
                same_identity = (
                    old.scope == payload.scope
                    and old.subject == payload.subject
                    and old.topic == payload.topic
                )
            else:
                same_identity = old.text == payload.text and old.scope == payload.scope

            if not same_identity:
                continue

            if old.text == payload.text and same_state:
                reinforced = old.model_copy(
                    update={
                        "reinforcement_count": old.reinforcement_count + 1,
                        "confidence": max(old.confidence, payload.confidence),
                        "updated_at": now,
                        "revision": old.revision + 1,
                    }
                )
                await self.store.aput(ns, str(reinforced.id), reinforced.model_dump(mode="json"))
                if payload.layer in _HOT_LAYERS:
                    _hot_cache_for(self.store).invalidate(user_id)
                logger.info(
                    "Layered memory reinforced layer=%s item_id=%s count=%d",
                    payload.layer,
                    reinforced.id,
                    reinforced.reinforcement_count,
                )
                return reinforced, 0

            superseded = old.model_copy(
                update={
                    "valid_to": now,
                    "superseded_by": new_item.id,
                    "updated_at": now,
                    "revision": old.revision + 1,
                }
            )
            await self.store.aput(ns, str(superseded.id), superseded.model_dump(mode="json"))
            superseded_count += 1

        await self.store.aput(ns, str(new_item.id), new_item.model_dump(mode="json"))
        if new_item.layer in _HOT_LAYERS:
            _hot_cache_for(self.store).invalidate(user_id)
        logger.info(
            "Layered memory upserted layer=%s category=%s item_id=%s superseded=%d",
            new_item.layer,
            new_item.category,
            new_item.id,
            superseded_count,
        )
        return new_item, superseded_count

    async def get_item(self, user_id: str, memory_id: UUID) -> LayeredMemoryItem | None:
        key = str(memory_id)
        for layer in _ALL_LAYERS:
            row = await self.store.aget(memory_namespace(user_id, layer), key)
            if row is not None:
                item = self._parse_item(row)
                if item is not None and item.user_id == user_id:
                    return item
        return None

    async def update_item(
        self, user_id: str, memory_id: UUID, patch: LayeredMemoryUpdate
    ) -> LayeredMemoryItem | None:
        existing = await self.get_item(user_id, memory_id)
        if existing is None or existing.is_deleted:
            return None
        if patch.expected_revision is not None and existing.revision != patch.expected_revision:
            raise ValueError("Layered memory revision conflict")
        now = datetime.now(UTC)
        updates: dict[str, Any] = {"updated_at": now, "revision": existing.revision + 1}
        if patch.text is not None:
            updates["text"] = patch.text
        if patch.scope is not None:
            updates["scope"] = patch.scope
        if patch.subject is not None:
            updates["subject"] = patch.subject
        if patch.aliases is not None:
            updates["aliases"] = patch.aliases
        if patch.fact_key is not None:
            updates["fact_key"] = patch.fact_key
        if patch.topic is not None:
            updates["topic"] = patch.topic
        if patch.enabled is not None:
            updates["enabled"] = patch.enabled
        if patch.requires_confirmation is not None:
            updates["requires_confirmation"] = patch.requires_confirmation
        elif existing.layer == "procedural" and patch.enabled is True:
            updates["requires_confirmation"] = False
        if patch.intent_status is not None:
            updates["intent_status"] = patch.intent_status
        updated = existing.model_copy(update=updates)
        await self.store.aput(
            memory_namespace(user_id, existing.layer),
            str(updated.id),
            updated.model_dump(mode="json"),
        )
        if existing.layer in _HOT_LAYERS:
            _hot_cache_for(self.store).invalidate(user_id)
        logger.info(
            "Layered memory updated layer=%s item_id=%s revision=%d",
            updated.layer,
            updated.id,
            updated.revision,
        )
        return updated

    async def forget_item(self, user_id: str, memory_id: UUID) -> bool:
        existing = await self.get_item(user_id, memory_id)
        if existing is None or existing.is_deleted:
            return False
        now = datetime.now(UTC)
        forgotten = existing.model_copy(
            update={
                "is_deleted": True,
                "valid_to": existing.valid_to or now,
                "updated_at": now,
                "revision": existing.revision + 1,
            }
        )
        await self.store.aput(
            memory_namespace(user_id, existing.layer),
            str(forgotten.id),
            forgotten.model_dump(mode="json"),
        )
        if existing.layer in _HOT_LAYERS:
            _hot_cache_for(self.store).invalidate(user_id)
        logger.info("Layered memory forgotten layer=%s item_id=%s", existing.layer, existing.id)
        return True

    async def forget_all(self, user_id: str) -> LayeredMemoryDeleteResult:
        now = datetime.now(UTC)
        deleted = 0
        for layer in _ALL_LAYERS:
            items = await self._load_layer_items(user_id, layer, limit=500)
            ns = memory_namespace(user_id, layer)
            for item in items:
                if item.is_deleted:
                    continue
                forgotten = item.model_copy(
                    update={
                        "is_deleted": True,
                        "valid_to": item.valid_to or now,
                        "updated_at": now,
                        "revision": item.revision + 1,
                    }
                )
                await self.store.aput(ns, str(forgotten.id), forgotten.model_dump(mode="json"))
                deleted += 1
        _hot_cache_for(self.store).invalidate(user_id)
        logger.info("Layered memories cleared count=%d", deleted)
        return LayeredMemoryDeleteResult(deleted_count=deleted)

    async def get_summary(self, user_id: str) -> LayeredMemorySummary:
        batches = await asyncio.gather(
            *(self._load_layer_items(user_id, layer, limit=500) for layer in _ALL_LAYERS)
        )
        layer_stats: list[LayeredMemoryLayerStat] = []
        scope_set: set[str] = set()
        total_active = 0
        total_inactive = 0
        pending_procedures = 0
        for layer, batch in zip(_ALL_LAYERS, batches, strict=True):
            active_count = 0
            inactive_count = 0
            pending_confirmation_count = 0
            latest_updated_at: datetime | None = None
            for item in batch:
                if item.is_deleted:
                    continue
                scope_set.add(item.scope)
                if latest_updated_at is None or item.updated_at > latest_updated_at:
                    latest_updated_at = item.updated_at
                if item.valid_to is None:
                    active_count += 1
                    if item.requires_confirmation:
                        pending_confirmation_count += 1
                else:
                    inactive_count += 1
            total_active += active_count
            total_inactive += inactive_count
            if layer == "procedural":
                pending_procedures = pending_confirmation_count
            layer_stats.append(
                LayeredMemoryLayerStat(
                    layer=layer,
                    active_count=active_count,
                    inactive_count=inactive_count,
                    pending_confirmation_count=pending_confirmation_count,
                    latest_updated_at=latest_updated_at,
                )
            )
        scopes = sorted(scope_set, key=lambda scope: (scope != "global", scope))
        return LayeredMemorySummary(
            total_active=total_active,
            total_inactive=total_inactive,
            pending_procedures=pending_procedures,
            layers=layer_stats,
            scopes=scopes,
            reflection_enabled=settings.LAYERED_MEMORY_REFLECTION_ENABLED,
            archive_recall_enabled=settings.LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED,
            vector_enabled=settings.LAYERED_MEMORY_VECTOR_ENABLED,
        )

    async def list_items(
        self,
        user_id: str,
        *,
        layer: MemoryLayer | None = None,
        scope: str | None = None,
        category: LayeredCategory | None = None,
        enabled: bool | None = None,
        q: str | None = None,
        include_inactive: bool = False,
        limit: int = 100,
    ) -> LayeredMemoryList:
        layers = (layer,) if layer is not None else _ALL_LAYERS
        batches = await asyncio.gather(
            *(self._load_layer_items(user_id, target_layer, limit=500) for target_layer in layers)
        )
        query = q.strip() if q is not None else ""
        lowered_q = query.lower()
        query_terms = _lexical_terms(query) if query else set()
        items: list[LayeredMemoryItem] = []
        counts: dict[MemoryLayer, int] = {}
        for batch in batches:
            for item in batch:
                if item.is_deleted:
                    continue
                if not include_inactive and item.valid_to is not None:
                    continue
                if scope is not None and item.scope != scope:
                    continue
                if category is not None and item.category != category:
                    continue
                if enabled is not None and item.enabled != enabled:
                    continue
                if query and not _matches_query(item, lowered_q, query_terms):
                    continue
                items.append(item)
                counts[item.layer] = counts.get(item.layer, 0) + 1
        items.sort(key=lambda item: item.updated_at, reverse=True)
        layer_counts: dict[MemoryLayer, int] = {
            target_layer: counts[target_layer]
            for target_layer in _ALL_LAYERS
            if target_layer in counts
        }
        return LayeredMemoryList(items=items[:limit], total=len(items), layer_counts=layer_counts)

    async def get_lineage(self, user_id: str, memory_id: UUID) -> LayeredMemoryLineage | None:
        target = await self.get_item(user_id, memory_id)
        if target is None or target.is_deleted:
            return None
        layer_items = await self._load_layer_items(user_id, target.layer, limit=300)
        by_id = {item.id: item for item in layer_items if not item.is_deleted}
        # Walk forward to current head if target was superseded.
        head = target
        visited: set[UUID] = {head.id}
        while (
            head.superseded_by and head.superseded_by in by_id and head.superseded_by not in visited
        ):
            visited.add(head.superseded_by)
            head = by_id[head.superseded_by]
        # Walk backward to build full historical chain.
        chain: list[LayeredMemoryItem] = []
        predecessor_map = {
            item.superseded_by: item for item in by_id.values() if item.superseded_by is not None
        }
        cursor: LayeredMemoryItem | None = head
        seen_back: set[UUID] = set()
        while cursor is not None and cursor.id not in seen_back:
            seen_back.add(cursor.id)
            chain.append(cursor)
            cursor = predecessor_map.get(cursor.id)
        return LayeredMemoryLineage(current=head, history=list(reversed(chain)))

    async def search_archive(
        self,
        user_id: str,
        query: str,
        *,
        scope: str | None = None,
        include_superseded: bool = False,
        limit: int = 10,
    ) -> list[tuple[LayeredMemoryItem, float]]:
        """Search episodes, digests and optionally superseded semantic facts for deep recall."""
        query_terms = _lexical_terms(query)
        query_cjk = _cjk_chars(query)
        layers: list[MemoryLayer] = ["episodic", "digest"]
        if include_superseded:
            layers.extend(["semantic_entity", "core_profile"])
        batches = await asyncio.gather(
            *(self._search_layer(user_id, layer, query, limit=100) for layer in layers)
        )
        scored: list[tuple[float, LayeredMemoryItem]] = []
        for batch in batches:
            for item, vec_score in batch:
                if item.is_deleted:
                    continue
                if not include_superseded and item.valid_to is not None:
                    continue
                if item.layer in {"core_profile", "semantic_entity"} and item.is_active:
                    continue
                if scope and item.scope not in {"global", scope}:
                    continue
                match_signal, score = _score_components(
                    item, query_terms, query_cjk=query_cjk, scope=scope, vector_score=vec_score
                )
                if query_terms and match_signal <= 0.0 and vec_score is None:
                    continue
                scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
        return [(item, score) for score, item in scored[:limit]]


async def layered_memory_events[T](
    events: AsyncGenerator[T, None], user_id: str, recall: LayeredMemoryRecallContext | None
) -> AsyncGenerator[T, None]:
    try:
        while True:
            with layered_memory_scope(user_id, recall):
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        with layered_memory_scope(user_id, recall):
            await events.aclose()
