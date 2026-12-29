"""Expose available skills and dispatch only validated actions for the current turn."""

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from app.agents.chat_reads import task_owner
from app.agents.email_commands import active_email_draft, handle_email_command
from app.agents.intent_plan import skill_tool
from app.core import settings
from app.services.skills.image_voice import ImageVoiceSession


@dataclass
class SkillSession:
    message: HumanMessage
    email_dialogue: dict[str, Any] | None
    image_dialogue: dict[str, Any] | None
    history: list[BaseMessage]
    writer: StreamWriter
    image_selected: bool = False

    def tools(self, config: RunnableConfig) -> list[dict[str, Any]]:
        if (
            not task_owner(config)
            or config.get("configurable", {}).get("memory_confirmation") is not None
        ):
            return []
        tools = []
        if settings.EMAIL_SKILL_ENABLED and settings.email_skill:
            tools.append(
                skill_tool(
                    "load_email_skill", "起草、修改、预览、暂存、发送或取消当前用户的邮件草稿。"
                )
            )
        if settings.IMAGE_SKILL_ENABLED and settings.image_skill:
            tools.append(
                skill_tool("load_image_skill", "Create, edit, select or inspect the user's images.")
            )
        return tools

    def active_email_draft(self, config: RunnableConfig) -> Any | None:
        owner = task_owner(config)
        return active_email_draft(self.email_dialogue, owner) if owner else None

    def context(self, config: RunnableConfig) -> str:
        owner = task_owner(config)
        if not owner:
            return ""
        context = ""
        if draft := active_email_draft(self.email_dialogue, owner):
            context += (
                f"\n[Active email draft: subject={draft.subject[:80]!r}, "
                f"previewed={draft.previewed}, paused={draft.paused}, "
                f"scheduled={draft.send_at is not None}] "
                "Call load_email_skill for any edit, shortening, pause, review, confirmation, "
                "sending or cancellation (even without repeating 'email'/'邮件'). "
                "Plain text replies cannot update, pause or send this draft."
            )
        if image := ImageVoiceSession._active_dialogue(self.image_dialogue, owner):
            context += (
                f"\nCurrent image state (reference only): pending={bool(image.pending_prompt)}, "
                f"selected={bool(image.image_id)}, list={bool(image.candidate_ids)}."
            )
        return context

    async def answer(
        self,
        name: str,
        model: BaseChatModel,
        config: RunnableConfig,
        references: list[ToolMessage],
        *,
        operation: str,
        language: str,
        draft_only: bool,
        planned_subject: str | None = None,
        planned_body: str | None = None,
    ) -> AIMessage:
        facts = [item.text[:2000] for item in references]
        if name == "load_image_skill":
            self.image_selected = True
            image = ImageVoiceSession(
                self.message, self.image_dialogue, self.writer, language=language
            )
            reply = await image.answer(
                model, config, references=facts, draft_only=draft_only, operation=operation
            )
            self.image_dialogue = image.saved
            if reply is not None:
                return reply
        elif name == "load_email_skill":
            reply, self.email_dialogue = await handle_email_command(
                self.message,
                self.email_dialogue,
                model,
                config,
                history=self.history,
                references=facts,
                draft_only=draft_only,
                operation=operation,
                language=language,
                planned_subject=planned_subject,
                planned_body=planned_body,
            )
            if reply is not None:
                return reply
        return AIMessage(
            content="请明确说明要进行的操作，本次没有提交任务。"
            if language == "zh"
            else "Please clarify the requested action. Nothing was submitted.",
            response_metadata={"tool_status": "clarification"},
        )
