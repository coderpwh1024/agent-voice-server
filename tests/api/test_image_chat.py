"""Exercise authenticated non-voice image requests through the real chat adapters."""

import importlib
import json
from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.core import settings
from app.core.skills import IMAGE_SKILL_NAME, SkillDefinition
from app.schemas.image import ImageStatus, ImageTask
from app.services.auth import Principal
from app.services.image import runtime

QUESTION = "帮我画一张蓝色小船的图片"


@pytest.mark.parametrize("channel", ["http", "agui"])
@pytest.mark.parametrize(
    ("question", "evidence", "authorized", "submitted"),
    [
        pytest.param(QUESTION, QUESTION, True, True, id="create"),
        pytest.param(QUESTION, QUESTION, False, False, id="skill-denies"),
        pytest.param("不要" + QUESTION, QUESTION, True, False, id="omitted-negation"),
    ],
)
def test_image_submission_requires_current_instruction_and_skill_authorization(
    test_client, monkeypatch, channel, question, evidence, authorized, submitted
):
    module = importlib.import_module("app.agents.voice_chat")
    graph = module.voice_chat.copy()
    graph.checkpointer = MemorySaver()
    load = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "load_image_skill",
                "args": {"operation": "create", "evidence": evidence},
                "id": "load",
            }
        ],
    )
    create = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "image_voice_operation",
                "args": {"action": "create", "authorized": authorized, "prompt": "蓝色小船"},
                "id": "call",
            }
        ],
    )
    model = Mock(ainvoke=AsyncMock(side_effect=[load, create]))
    model.bind_tools.return_value = model
    picture = ImageTask(
        id=12,
        title="蓝色小船",
        prompt="蓝色小船",
        model="qwen-image-3.0",
        status=ImageStatus.QUEUED,
        source_image_id=None,
        source_file_ids=[],
        size=None,
        image_url=None,
        error_code=None,
        create_time=datetime.now(UTC),
        update_time=datetime.now(UTC),
    )
    service = Mock(create=AsyncMock(return_value=picture))
    monkeypatch.setattr(runtime, "_service", service)
    monkeypatch.setattr(settings, "IMAGE_SKILL_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "_image_skill",
        SkillDefinition(IMAGE_SKILL_NAME, "管理图片", "图像工作流说明", "a" * 64),
    )
    repo = Mock(
        owner=AsyncMock(return_value=("7", "voice-chat")),
        guard=Mock(return_value=nullcontext()),
        turns=AsyncMock(return_value=[]),
        register_run=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(test_client.app.state, "voice_repository", repo, raising=False)
    monkeypatch.setattr("app.api.dependencies.authenticate", lambda *_: Principal("7"))
    monkeypatch.setattr(module, "get_model", lambda *args, **kwargs: model)
    monkeypatch.setattr("app.api.chats.get_agent", lambda *_: graph)
    monkeypatch.setattr("app.api.agui.get_agent", lambda *_: graph)
    if channel == "http":
        response = test_client.post("/invoke", json={"thread_id": "images", "message": question})
        response.raise_for_status()
        assert ("图像编号 12" in response.json()["data"]["content"]) is submitted
    else:
        response = test_client.post(
            "/agui/run",
            json={
                "threadId": "images",
                "runId": "agui-input",
                "messages": [{"id": "request-1", "role": "user", "content": question}],
                "tools": [],
                "context": [],
                "state": {},
                "forwardedProps": {},
            },
        )
        response.raise_for_status()
        events = [
            json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")
        ]
        assert events[-1]["type"] == "RUN_FINISHED"
        images = [
            image["id"]
            for event in events
            if event.get("name") == "execution.progress" and (image := event["value"].get("image"))
        ]
        assert images == ([12] if submitted else [])
    repo.owner.assert_awaited_once_with("images")
    assert model.ainvoke.await_count == (2 if evidence == question else 1)
    if submitted:
        service.create.assert_awaited_once()
        assert service.create.await_args.args[0] == 7
        assert service.create.await_args.kwargs["thread_id"] == "images"
    else:
        service.create.assert_not_awaited()
