from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr

from app.agents import DEFAULT_AGENT, get_agent
from app.api.layered_memories import ReflectRequest, trigger_reflection
from app.core import settings
from app.core.exceptions import ServiceError
from app.services.auth import Principal, create_access_token
from app.services.memory.layered_store import LayeredMemoryService, reset_hot_cache


@pytest.fixture
def layered_api(monkeypatch, test_client):
    reset_hot_cache()
    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("service-" + "s" * 32))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    monkeypatch.setattr(settings, "LAYERED_MEMORY_ENABLED", True)
    store = InMemoryStore()
    agent = get_agent(DEFAULT_AGENT)
    prev_store = agent.store
    prev_cp = agent.checkpointer
    agent.store = store
    agent.checkpointer = MemorySaver()
    token_alice, _ = create_access_token("alice")
    token_bob, _ = create_access_token("bob")
    try:
        yield (
            test_client,
            store,
            {"Authorization": f"Bearer {token_alice}"},
            {"Authorization": f"Bearer {token_bob}"},
        )
    finally:
        agent.store = prev_store
        agent.checkpointer = prev_cp
        reset_hot_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["registered", "checkpoint", "no_repository"])
async def test_manual_reflection_checks_service_target_against_thread_owner(
    layered_api, monkeypatch, source
):
    _, store, *_ = layered_api
    repo = AsyncMock()
    repo.owner.return_value = ("alice", DEFAULT_AGENT) if source == "registered" else None
    request = SimpleNamespace(
        state=SimpleNamespace(principal=Principal(admin=True)),
        app=SimpleNamespace(
            state=SimpleNamespace(voice_repository=None if source == "no_repository" else repo)
        ),
    )
    checkpoint = SimpleNamespace(
        metadata={"user_id": "alice", "agent_id": DEFAULT_AGENT}, checkpoint={}
    )
    monkeypatch.setattr(
        get_agent(DEFAULT_AGENT).checkpointer, "aget_tuple", AsyncMock(return_value=checkpoint)
    )
    body = ReflectRequest(thread_id="reflection-test")
    service = LayeredMemoryService(store)
    with pytest.raises(ServiceError) as exc:
        await trigger_reflection(body, request, (service, "bob"))
    assert exc.value.status_code == 403
    result = await trigger_reflection(body, request, (service, "alice"))
    assert result.data.status == "skipped"
    checkpoint.metadata["user_id"] = "bob"
    with pytest.raises(ServiceError) as conflict:
        await trigger_reflection(body, request, (service, "alice"))
    assert conflict.value.status_code == 403


def test_layered_memory_crud_lineage_and_user_isolation(layered_api):
    client, _, auth_alice, auth_bob = layered_api

    assert client.get("/layered-memories").status_code == 401

    first = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "profile",
            "scope": "personal",
            "fact_key": "home_city",
            "text": "住在杭州",
        },
    )
    assert first.status_code == 200
    first_id = first.json()["data"]["id"]

    second = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "profile",
            "scope": "personal",
            "fact_key": "home_city",
            "text": "搬到上海",
        },
    )
    assert second.status_code == 200
    second_id = second.json()["data"]["id"]

    listed = client.get("/layered-memories", headers=auth_alice).json()["data"]
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == second_id

    lineage = client.get(f"/layered-memories/{first_id}/lineage", headers=auth_alice)
    assert lineage.status_code == 200
    assert len(lineage.json()["data"]["history"]) == 2

    # Bob cannot see or modify Alice's memory.
    assert client.get(f"/layered-memories/{second_id}/lineage", headers=auth_bob).status_code == 404
    assert (
        client.patch(
            f"/layered-memories/{second_id}",
            headers=auth_bob,
            json={"text": "篡改"},
        ).status_code
        == 404
    )

    # Optimistic revision conflict returns 409.
    conflict = client.patch(
        f"/layered-memories/{second_id}",
        headers=auth_alice,
        json={"text": "修改", "expected_revision": 99},
    )
    assert conflict.status_code == 409

    ok_patch = client.patch(
        f"/layered-memories/{second_id}",
        headers=auth_alice,
        json={"text": "搬到北京", "expected_revision": 1},
    )
    assert ok_patch.status_code == 200
    assert ok_patch.json()["data"]["revision"] == 2

    deleted = client.delete(f"/layered-memories/{second_id}", headers=auth_alice)
    assert deleted.status_code == 200
    assert deleted.json()["data"]["deleted_count"] == 1
    assert client.get("/layered-memories", headers=auth_alice).json()["data"]["total"] == 0


def test_layered_memory_summary_counts_scopes_and_capability_flags(layered_api, monkeypatch):
    client, _, auth_alice, auth_bob = layered_api
    monkeypatch.setattr(settings, "LAYERED_MEMORY_REFLECTION_ENABLED", True)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_ARCHIVE_RECALL_ENABLED", False)
    monkeypatch.setattr(settings, "LAYERED_MEMORY_VECTOR_ENABLED", True)

    core = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "core_profile",
            "category": "profile",
            "scope": "global",
            "fact_key": "response_style",
            "text": "偏好要点式回答",
        },
    ).json()["data"]
    # Superseded entity creates 1 inactive + 1 active item.
    client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "project",
            "scope": "work",
            "subject": "星河",
            "fact_key": "status",
            "text": "星河项目处于联调期",
        },
    )
    client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "project",
            "scope": "work",
            "subject": "星河",
            "fact_key": "status",
            "text": "星河项目已上线",
        },
    )
    # Disabled procedural item awaiting confirmation + active enabled procedural item.
    client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "procedural",
            "category": "procedure",
            "scope": "personal",
            "procedure_key": "image_review_first",
            "procedure_domain": "image",
            "text": "生成图片前先展示方案",
            "enabled": False,
            "requires_confirmation": True,
        },
    )
    client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "procedural",
            "category": "procedure",
            "scope": "global",
            "procedure_key": "concise_reply",
            "procedure_domain": "chat",
            "text": "尽量三句以内回复",
            "enabled": True,
            "requires_confirmation": False,
        },
    )
    # Logically deleted item must be excluded from summary counts and scopes.
    deleted_ep = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "episodic",
            "category": "episode",
            "scope": "secret_scope",
            "text": "已删除情景",
        },
    ).json()["data"]
    assert (
        client.delete(f"/layered-memories/{deleted_ep['id']}", headers=auth_alice).status_code
        == 200
    )

    # Bob's data must not affect Alice's summary.
    client.post(
        "/layered-memories",
        headers=auth_bob,
        json={
            "layer": "digest",
            "category": "digest",
            "scope": "bob_scope",
            "text": "Bob 的主题摘要",
        },
    )

    resp = client.get("/layered-memories/summary", headers=auth_alice)
    assert resp.status_code == 200
    summary = resp.json()["data"]
    assert [entry["layer"] for entry in summary["layers"]] == [
        "core_profile",
        "semantic_entity",
        "episodic",
        "procedural",
        "digest",
    ]
    assert summary["total_active"] == 4
    assert summary["total_inactive"] == 1
    assert summary["pending_procedures"] == 1
    assert summary["scopes"] == ["global", "personal", "work"]
    assert summary["reflection_enabled"] is True
    assert summary["archive_recall_enabled"] is False
    assert summary["vector_enabled"] is True

    by_layer = {entry["layer"]: entry for entry in summary["layers"]}
    assert by_layer["core_profile"]["active_count"] == 1
    assert by_layer["core_profile"]["latest_updated_at"] == core["updated_at"]
    assert by_layer["semantic_entity"]["active_count"] == 1
    assert by_layer["semantic_entity"]["inactive_count"] == 1
    assert by_layer["episodic"]["active_count"] == 0
    assert by_layer["episodic"]["inactive_count"] == 0
    assert by_layer["episodic"]["latest_updated_at"] is None
    assert by_layer["procedural"]["active_count"] == 2
    assert by_layer["procedural"]["pending_confirmation_count"] == 1
    assert by_layer["digest"]["active_count"] == 0

    bob_summary = client.get("/layered-memories/summary", headers=auth_bob).json()["data"]
    assert bob_summary["total_active"] == 1
    assert bob_summary["scopes"] == ["bob_scope"]


def test_layered_memory_detail_handles_found_cross_user_and_deleted(layered_api):
    client, _, auth_alice, auth_bob = layered_api
    created = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "core_profile",
            "category": "profile",
            "fact_key": "preferred_name",
            "text": "叫我小陈",
        },
    ).json()["data"]
    memory_id = created["id"]

    detail = client.get(f"/layered-memories/{memory_id}", headers=auth_alice)
    assert detail.status_code == 200
    assert detail.json()["data"]["id"] == memory_id
    assert detail.json()["data"]["text"] == "叫我小陈"

    assert client.get(f"/layered-memories/{memory_id}", headers=auth_bob).status_code == 404
    assert client.get(f"/layered-memories/{uuid4()}", headers=auth_alice).status_code == 404

    assert client.delete(f"/layered-memories/{memory_id}", headers=auth_alice).status_code == 200
    assert client.get(f"/layered-memories/{memory_id}", headers=auth_alice).status_code == 404


def test_layered_memory_list_filters_inactive_versions_and_layer_counts(layered_api):
    client, _, auth_alice, _ = layered_api
    old_city = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "profile",
            "scope": "personal",
            "fact_key": "home_city",
            "aliases": ["杭城"],
            "text": "以前住在杭州",
        },
    ).json()["data"]
    new_city = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "profile",
            "scope": "personal",
            "fact_key": "home_city",
            "aliases": ["姑苏"],
            "text": "现在住在苏州",
        },
    ).json()["data"]
    project = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "project",
            "scope": "work",
            "subject": "星河",
            "aliases": ["Galaxy"],
            "text": "负责星河服务端",
        },
    ).json()["data"]
    disabled_proc = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "procedural",
            "category": "procedure",
            "procedure_key": "image_review_first",
            "procedure_domain": "image",
            "text": "生图前先审方案",
            "enabled": False,
            "requires_confirmation": True,
        },
    ).json()["data"]
    deleted_item = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "core_profile",
            "category": "profile",
            "text": "逻辑删除的杭州偏好",
        },
    ).json()["data"]
    assert (
        client.delete(f"/layered-memories/{deleted_item['id']}", headers=auth_alice).status_code
        == 200
    )

    # Default list excludes superseded and logically deleted items, and reports full layer_counts even with limit=1.
    limited = client.get("/layered-memories", headers=auth_alice, params={"limit": 1}).json()[
        "data"
    ]
    assert len(limited["items"]) == 1
    assert limited["total"] == 3
    assert limited["layer_counts"] == {"semantic_entity": 2, "procedural": 1}

    # include_inactive=true includes superseded version but never logically deleted items.
    with_inactive = client.get(
        "/layered-memories", headers=auth_alice, params={"include_inactive": "true"}
    ).json()["data"]
    returned_ids = {item["id"] for item in with_inactive["items"]}
    assert old_city["id"] in returned_ids
    assert new_city["id"] in returned_ids
    assert deleted_item["id"] not in returned_ids
    assert with_inactive["layer_counts"] == {"semantic_entity": 3, "procedural": 1}

    # Query q matches aliases / subject / text.
    by_alias = client.get("/layered-memories", headers=auth_alice, params={"q": "galaxy"}).json()[
        "data"
    ]
    assert [item["id"] for item in by_alias["items"]] == [project["id"]]
    assert by_alias["layer_counts"] == {"semantic_entity": 1}

    by_inactive_q = client.get(
        "/layered-memories",
        headers=auth_alice,
        params={"q": "杭城", "include_inactive": "true"},
    ).json()["data"]
    assert [item["id"] for item in by_inactive_q["items"]] == [old_city["id"]]

    # Filter by category and enabled.
    by_category = client.get(
        "/layered-memories", headers=auth_alice, params={"category": "project"}
    ).json()["data"]
    assert [item["id"] for item in by_category["items"]] == [project["id"]]

    only_disabled = client.get(
        "/layered-memories", headers=auth_alice, params={"enabled": "false"}
    ).json()["data"]
    assert [item["id"] for item in only_disabled["items"]] == [disabled_proc["id"]]

    only_enabled = client.get(
        "/layered-memories", headers=auth_alice, params={"enabled": "true"}
    ).json()["data"]
    assert disabled_proc["id"] not in {item["id"] for item in only_enabled["items"]}


def test_layered_memory_patch_fields_procedure_activation_and_forget_all(layered_api):
    client, _, auth_alice, auth_bob = layered_api

    proc = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "procedural",
            "category": "procedure",
            "procedure_key": "image_review_first",
            "procedure_domain": "image",
            "text": "生图前先确认方案",
            "enabled": False,
            "requires_confirmation": True,
        },
    ).json()["data"]
    assert proc["enabled"] is False
    assert proc["requires_confirmation"] is True

    # Stale revision fails with 409.
    conflict = client.patch(
        f"/layered-memories/{proc['id']}",
        headers=auth_alice,
        json={"enabled": True, "expected_revision": 9},
    )
    assert conflict.status_code == 409

    # Enabling procedural memory clears requires_confirmation automatically.
    activated = client.patch(
        f"/layered-memories/{proc['id']}",
        headers=auth_alice,
        json={"enabled": True, "expected_revision": 1},
    )
    assert activated.status_code == 200
    activated_data = activated.json()["data"]
    assert activated_data["enabled"] is True
    assert activated_data["requires_confirmation"] is False
    assert activated_data["revision"] == 2

    # Updating metadata fields works with optimistic locking.
    entity = client.post(
        "/layered-memories",
        headers=auth_alice,
        json={
            "layer": "semantic_entity",
            "category": "project",
            "scope": "work",
            "text": "计划重构语音队列",
        },
    ).json()["data"]
    patched = client.patch(
        f"/layered-memories/{entity['id']}",
        headers=auth_alice,
        json={
            "scope": "platform",
            "subject": "语音队列",
            "aliases": ["voice-queue"],
            "fact_key": "status",
            "topic": "project",
            "intent_status": "active",
            "expected_revision": 1,
        },
    )
    assert patched.status_code == 200
    patched_data = patched.json()["data"]
    assert patched_data["scope"] == "platform"
    assert patched_data["subject"] == "语音队列"
    assert patched_data["aliases"] == ["voice-queue"]
    assert patched_data["fact_key"] == "status"
    assert patched_data["topic"] == "project"
    assert patched_data["intent_status"] == "active"
    assert patched_data["revision"] == 2

    # Bob has a memory that must survive Alice's forget-all.
    bob_item = client.post(
        "/layered-memories",
        headers=auth_bob,
        json={
            "layer": "core_profile",
            "category": "profile",
            "text": "Bob 偏好深色模式",
        },
    ).json()["data"]

    cleared = client.delete("/layered-memories", headers=auth_alice)
    assert cleared.status_code == 200
    assert cleared.json()["data"]["deleted_count"] == 2
    assert (
        client.get(
            "/layered-memories", headers=auth_alice, params={"include_inactive": "true"}
        ).json()["data"]["total"]
        == 0
    )
    assert (
        client.get("/layered-memories/summary", headers=auth_alice).json()["data"]["total_active"]
        == 0
    )

    # Bob's memory remains intact.
    assert client.get(f"/layered-memories/{bob_item['id']}", headers=auth_bob).status_code == 200
