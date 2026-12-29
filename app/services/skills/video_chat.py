"""Load video instructions and operation schemas only when the main model asks for them."""

import asyncio
import json
import logging
from dataclasses import dataclass
from time import monotonic
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import StreamWriter
from pydantic import ValidationError

from app.core import settings
from app.core.model_metrics import invoke_chat_model
from app.core.tool_repair import allow_repair, repair_prompt
from app.schemas.video_skill import VideoSkillIntent
from app.services.execution import progress
from app.services.skills.video import (
    _reply,
    _validation_message,
    execute_video_skill,
    video_skill_dialogue,
    video_skill_reference,
)

logger = logging.getLogger(__name__)


def _parse_operation(decision: AIMessage) -> VideoSkillIntent | AIMessage | None:
    """Only return None for a recoverable model formatting error."""
    calls = decision.tool_calls
    if len(calls) + len(decision.invalid_tool_calls) > 1:
        return _reply("请一次只选择一个视频操作，本次没有提交。", "invalid")
    if decision.invalid_tool_calls or (calls and calls[0]["name"] != "video_operation"):
        return None
    if not calls:
        return _reply("请说明要生成、编辑还是查询视频，本次没有执行。", "clarification")
    try:
        return VideoSkillIntent.model_validate(calls[0]["args"])
    except ValidationError as exc:
        if all(error["type"] in {"missing", "extra_forbidden"} for error in exc.errors()):
            return None
        return _reply(_validation_message(exc), "invalid")


@dataclass
class VideoSkillSession:
    message: HumanMessage
    saved: dict[str, Any] | None
    history: list[BaseMessage]
    writer: StreamWriter | None = None

    def rules(self, config: RunnableConfig, *, include_context: bool = True) -> str:
        rules = """
视频生成、编辑、查询或修改/取消视频草稿时调用 load_video_skill，确认草稿保留原参数不重填；仅查视频进度且有任务查询工具时优先用 list_my_active_tasks。
"""
        return rules + (self.context(config) if include_context else "")

    def context(self, config: RunnableConfig) -> str:
        dialogue = video_skill_dialogue(self.saved, config)
        hint = {
            "pending_video_draft": bool(dialogue.draft_request),
            "previous_video_list": dialogue.last_query is not None,
            "previous_video_task": dialogue.last_record_id is not None,
        }
        if any(hint.values()):
            return "\n当前线程视频状态（具体参数须加载技能）：" + json.dumps(hint)
        return ""

    async def answer(
        self,
        model: BaseChatModel,
        prompt: list[BaseMessage],
        selection: AIMessage,
        config: RunnableConfig,
        *,
        draft_only: bool = False,
        operation: str | None = None,
    ) -> AIMessage:
        planned = operation
        call = selection.tool_calls[0]
        if call["args"]:
            return _reply("视频技能加载参数无效，本次没有执行视频操作。", "invalid")
        if settings.video_skill is None:
            return _reply("视频技能尚未从管理中心加载，请稍后再试。", "unavailable")
        await progress("video.skill", "加载视频技能")
        reference = video_skill_reference(self.saved, config, self.history)
        tool = convert_to_openai_tool(VideoSkillIntent)
        tool["function"]["name"] = "video_operation"
        tool["function"]["description"] = (
            "按已加载视频技能执行一次受控操作；保留原始参数供后端校验。"
        )
        loaded_prompt = [
            *prompt,
            selection,
            ToolMessage(content=reference, tool_call_id=call["id"]),
        ]
        await progress("video.skill", "加载视频技能", "succeeded")
        await progress("video.parameters", "检查视频参数")
        started = monotonic()
        logger.info("视频技能已按需加载 技能摘要=%s", settings.video_skill.digest[:12])
        repaired = False
        try:
            async with asyncio.timeout(settings.VIDEO_SKILL_TIMEOUT_SECONDS):
                bound = model.bind_tools([tool])
                decision = await invoke_chat_model(
                    bound, loaded_prompt, config, stage="video_operation"
                )
                intent = _parse_operation(decision)
                if intent is None and allow_repair():
                    repaired = True
                    correction = await invoke_chat_model(
                        bound,
                        repair_prompt(
                            loaded_prompt, "请按 video_operation 格式提供合法 JSON 和必填字段"
                        ),
                        config,
                        stage="video_repair",
                    )
                    intent = _parse_operation(correction)
        except TimeoutError:
            return _reply("视频请求处理超时，本次没有提交任务，请稍后再试。", "timeout")
        except Exception as exc:
            logger.warning("视频技能处理失败 error_type=%s", type(exc).__name__)
            if not repaired:
                return _reply("视频技能暂时不可用，本次没有提交任务。", "unavailable")
            intent = None
        if intent is None:
            return _reply("视频操作格式无效，本次没有提交任务。", "invalid")
        draft_only = draft_only or repaired
        logger.info("视频技能参数准备完成 duration_ms=%d", int((monotonic() - started) * 1000))
        if isinstance(intent, AIMessage):
            return intent
        action = intent.action
        if action in {"detail", "list", "count"}:
            if planned not in {None, "query"}:
                return _reply("请确认要查询还是修改视频。", "clarification")
        elif action == "unsupported":
            intent = intent.model_copy(update={"authorized": False})
        elif action != "none":
            if not intent.authorized or not planned:
                return _reply("请明确说明要进行的视频操作，本次没有提交。", "clarification")
            if planned == "confirm":
                saved = video_skill_dialogue(self.saved, config)
                if (
                    draft_only
                    or not saved.draft_request
                    or not saved.draft_action
                    or saved.draft_action != action
                ):
                    return _reply("请先确认要提交的有效视频草稿。", "clarification")
                # A confirmation must not replace the reviewed parameters or edit target.
                intent = VideoSkillIntent(action=saved.draft_action, authorized=True)
            elif action == "cancel":
                if draft_only or planned != "cancel":
                    return _reply("请单独确认是否取消视频草稿。", "clarification")
            elif planned not in {"create", "edit", "draft"} or action not in {
                "create",
                "edit",
                "draft",
            }:
                return _reply("请明确说明需要生成或编辑的视频，本次没有提交。", "clarification")
            elif draft_only or planned == "draft":
                intent = intent.model_copy(update={"action": "draft"})
        await progress("video.parameters", "检查视频参数", "succeeded")
        label = {
            "create": "提交视频生成任务",
            "edit": "提交视频编辑任务",
            "detail": "查询视频状态",
            "list": "查询视频列表",
            "count": "统计视频任务",
            "draft": "保存视频草稿",
            "cancel": "取消视频草稿",
        }.get(intent.action, "检查视频请求")
        await progress("video.submit", label)
        response, self.saved = await execute_video_skill(
            self.message, self.saved, intent, config, writer=self.writer
        )
        if response is not None:
            if draft_only and response.response_metadata.get("video_status") == "draft":
                draft = video_skill_dialogue(self.saved, config)
                details = (
                    draft.draft_editing if draft.draft_action == "edit" else draft.draft_generation
                )
                if details and details.prompt:
                    scene = " ".join(details.prompt.split())
                    preview = scene if len(scene) <= 150 else scene[:150] + "…"
                    return _reply(
                        f"视频草稿已保留，内容为“{preview}”。尚未提交，请单独确认生成或编辑。",
                        "draft",
                    )
            return response
        return _reply("本次没有执行视频操作，请说明需要生成、查询还是编辑视频。", "clarification")
