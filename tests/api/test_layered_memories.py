from unittest.mock import AsyncMock, Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr

from app.agents import DEFAULT_AGENT, get_agent
from app.core import settings
from app.services.auth import create_access_token


@pytest.fixture
def layered_api(monkeypatch, test_client):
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


def test_local_extraction_v3_supports_core_slot_targets_and_safe_procedures(
    monkeypatch, test_client
):
    import app.services.memory.local_extraction as extraction

    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("service-" + "s" * 32))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    monkeypatch.setattr(settings, "LOCAL_MEMORY_ENABLED", True)
    token, _ = create_access_token("alice")
    auth = {"Authorization": f"Bearer {token}"}

    core_id = "11111111-1111-1111-1111-111111111111"
    chain = Mock(
        ainvoke=AsyncMock(
            return_value={
                "proposals": [
                    {
                        "action": "update",
                        "category": "profile",
                        "fact_key": "home_city",
                        "target_id": core_id,
                        "text": "现在居住在上海",
                        "evidence": "我搬到上海了",
                        "scope": "personal",
                        "requires_confirmation": False,
                    },
                    {
                        "action": "add",
                        "category": "procedure",
                        "procedure_key": "concise_summary_first",
                        "procedure_domain": "chat",
                        "text": "回答先给结论再给细节",
                        "evidence": "记住以后回答先给结论",
                        "requires_confirmation": False,
                    },
                ]
            }
        )
    )
    model = Mock()
    model.with_structured_output.return_value.with_config.return_value = chain
    monkeypatch.setattr(extraction, "get_model", lambda *args, **kwargs: model)

    response = test_client.post(
        "/local-memories/extract",
        headers=auth,
        json={
            "source_id": "22222222-2222-2222-2222-222222222222",
            "version": 3,
            "text": "我搬到上海了，记住以后回答先给结论。",
            "context": {
                "revision": 2,
                "epoch": 1,
                "core_memories": [
                    {
                        "id": core_id,
                        "category": "profile",
                        "fact_key": "home_city",
                        "text": "住在杭州",
                    }
                ],
            },
        },
    )
    assert response.status_code == 200
    proposals = response.json()["data"]["proposals"]
    assert proposals[0]["target_id"] == core_id
    assert proposals[0]["requires_confirmation"] is False
    assert proposals[1]["category"] == "procedure"
    assert proposals[1]["procedure_domain"] == "chat"
    assert proposals[1]["requires_confirmation"] is False


def test_local_extraction_v3_auto_applies_image_review_procedure_and_keeps_delete_confirmed(
    monkeypatch, test_client
):
    import app.services.memory.local_extraction as extraction

    monkeypatch.setattr(settings, "AUTH_SECRET", SecretStr("service-" + "s" * 32))
    monkeypatch.setattr(settings, "APP_TOKEN_SECRET", SecretStr("a" * 48))
    monkeypatch.setattr(settings, "LOCAL_MEMORY_ENABLED", True)
    token, _ = create_access_token("alice")
    auth = {"Authorization": f"Bearer {token}"}

    # Fast-path explicit image review procedure auto-applies in v3 (requires_confirmation=False).
    proc_resp = test_client.post(
        "/local-memories/extract",
        headers=auth,
        json={
            "source_id": "33333333-3333-3333-3333-333333333333",
            "version": 3,
            "text": "请记住，以后生成图片前先给我看方案。",
        },
    )
    assert proc_resp.status_code == 200
    proc_proposal = proc_resp.json()["data"]["proposals"][0]
    assert proc_proposal["procedure_key"] == "image_review_first"
    assert proc_proposal["procedure_domain"] == "image"
    assert proc_proposal["requires_confirmation"] is False

    # Destructive delete still forces requires_confirmation=True even in v3.
    target_id = "44444444-4444-4444-4444-444444444444"
    chain = Mock(
        ainvoke=AsyncMock(
            return_value={
                "proposals": [
                    {
                        "action": "delete",
                        "category": "profile",
                        "target_id": target_id,
                        "evidence": "删除",
                        "requires_confirmation": False,
                    }
                ]
            }
        )
    )
    model = Mock()
    model.with_structured_output.return_value.with_config.return_value = chain
    monkeypatch.setattr(extraction, "get_model", lambda *args, **kwargs: model)
    del_resp = test_client.post(
        "/local-memories/extract",
        headers=auth,
        json={
            "source_id": "55555555-5555-5555-5555-555555555555",
            "version": 3,
            "text": "请删除这条偏好",
            "context": {
                "core_memories": [{"id": target_id, "category": "profile", "text": "旧偏好"}]
            },
        },
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["data"]["proposals"][0]["requires_confirmation"] is True
