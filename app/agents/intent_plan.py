"""Translate one batch of native tool calls into a checked, bounded turn plan."""

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from langchain_core.messages import ToolCall
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field

from app.agents.amap_chat import load_tool, weather_tool
from app.core.tool_repair import compact_schema, evidence_matches, normalize_evidence
from app.services.memory.archive_recall import recall_memory_archive
from app.services.task_queries import ScheduledEmailCancellation, TaskQuery

PLAN_RULES = """
普通对话或澄清直接用自然纯文本回复，不调工具；仅讨论、引用、假设或整体拒绝操作时不调工具。
需要工具时严禁输出前置文字、道歉或客套（如“好的我帮你查/起草”），必须直接发出原生工具调用（每轮最多 3 个并行只读 + 1 个操作；多项写操作请先问做哪项）。
起草、修改、改短、查看、暂存、确认或取消邮件必须调用 load_email_skill（即使同时说“先不要发送/先别发”，也要调用 load_email_skill(operation="edit"或"hold") 保存修改并暂存）；你没有纯文本保存/修改/发送邮件的能力，严禁口头说“草稿已修改/已更新/已发送”而不调工具。
起草或修改邮件时，若用户要求结合记忆或对话整理内容（如列清单、总结），可直接把整理好的 subject 和 body 填入 load_email_skill（后端自动先预览待确认，绝不越权发送）；必须严格遵守用户指定的字数、范围与禁令。若用户未要求长文或全量明细，正文默认控制在 120 至 150 字以内（3 至 5 条核心要点，适合语音播报，不堆砌长门牌号或流水账）；若用户明确要求详细内容或全部条目则完整保留。带 depends_on 或前置查询未完整成功时 body 留空。
单日城市天气用 query_weather(city, day)（中文标准城市名，本地时区日期；多城分开调）；路线、距离、地点、定位用 load_amap_maps（public_info/use_device_location 时 query 直接照抄本轮地图原话，勿扩写修饰词）。
先查后写邮件（查天气、路线、距离、周边/餐厅/景点/地点或任务后写进/发到邮件）必须在同一轮一并调用只读工具与 load_email_skill(operation="draft", depends_on=[read_index...])（天气也可直接填 weather={city,day}；无待确认草稿时严禁误填 edit/confirm）；条件发送用 condition=rain_expected|dry_expected；先查后写只生成草稿。
查进度用 list_my_active_tasks 并填精确 kind/kinds（仅查图片、视频及待发预约邮件，明确查全部时用 all）；询问邮件是否已发或查看草稿状态直接用 load_email_skill(operation="status")。
图像与视频按交付产物区分（封面图→image；图生动态→video）。活动草稿的编辑、暂存、查看、确认或取消必须调用对应技能。
行动工具 language 填回复语言 ISO 码；不要重复已完成查询。
"""

KINDS = {
    "load_amap_maps": "map",
    "query_weather": "weather",
    "recall_memory_archive": "archive",
    "list_my_active_tasks": "tasks",
    "load_email_skill": "email",
    "load_image_skill": "image",
    "load_video_skill": "video",
    "cancel_scheduled_email": "cancel_scheduled",
}
READS = {"weather", "map", "archive", "tasks"}


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Weather(_Params):
    city: str = Field(min_length=1, max_length=80, description="Chinese city name for Amap.")
    day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class MapQuery(_Params):
    query: str = Field(min_length=1, max_length=1000)
    use_device_location: bool = False
    public_info: bool = False


class _Action(_Params):
    evidence: str = Field(default="")
    language: str = Field(default="zh", pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})?$")
    depends_on: list[int] | None = Field(default=None, max_length=3)
    condition: Literal["always", "rain_expected", "dry_expected"] = "always"


class EmailAction(_Action):
    operation: Literal["draft", "edit", "review", "hold", "status", "send", "confirm", "cancel"]
    subject: str | None = Field(
        default=None, max_length=200, description="起草或修改邮件时整理好的单行主题（可选）。"
    )
    body: str | None = Field(
        default=None,
        max_length=20000,
        description="起草或修改邮件时结合对话与记忆整理好的纯文本正文（可选；带 depends_on 或 weather 先查后写时留空）。",
    )
    weather: Weather | None = Field(default=None, description="本邮件依赖的天气查询（可选）。")


class MediaAction(_Action):
    operation: Literal["create", "edit", "draft", "confirm", "cancel", "query"]


_HIDDEN_PLAN_FIELDS = frozenset({"evidence"})


def skill_tool(name: str, description: str) -> dict[str, Any]:
    schema = EmailAction if name == "load_email_skill" else MediaAction
    tool = compact_schema(
        convert_to_openai_tool(schema)["function"], drop_properties=_HIDDEN_PLAN_FIELDS
    )
    return {**tool, "name": name, "description": description}


def evaluation_tools() -> list[dict[str, Any]]:
    """All planning schemas for isolated, non-executing model evaluation."""
    return [
        load_tool(),
        weather_tool(),
        compact_schema(convert_to_openai_tool(recall_memory_archive)["function"]),
        {
            **compact_schema(convert_to_openai_tool(TaskQuery)["function"]),
            "name": "list_my_active_tasks",
            "description": "Read own active tasks by exact kind/kinds (all only for all tasks).",
        },
        {
            **compact_schema(
                convert_to_openai_tool(ScheduledEmailCancellation)["function"],
                drop_properties=_HIDDEN_PLAN_FIELDS,
            ),
            "name": "cancel_scheduled_email",
            "description": "Cancel one scheduled email on an explicit standalone request.",
        },
        skill_tool("load_email_skill", "起草、修改、预览、暂存、发送或取消当前用户的邮件草稿。"),
        skill_tool("load_image_skill", "Create, edit, select or inspect the user's images."),
        skill_tool("load_video_skill", "Create, edit, select or inspect the user's videos."),
    ]


@dataclass(frozen=True)
class PlannedTask:
    kind: str
    call: ToolCall
    depends_on: tuple[int, ...] = ()

    @property
    def args(self) -> dict[str, Any]:
        return self.call["args"]


class PlanLimit(ValueError):
    """This request needs disambiguation, not a model retry."""


def _map_query_grounded(query: str, text: str) -> bool:
    """Allow ASR filler cleanup while blocking queries borrowed from prior turns."""
    if query in text:
        return True
    norm_q = normalize_evidence(query)
    norm_t = normalize_evidence(text)
    if not norm_q or not norm_t:
        return False
    if norm_q in norm_t:
        return True
    words = [word for word in re.findall(r"[a-z0-9]+", query.casefold()) if len(word) >= 2]
    cjk_chars = [ch for ch in norm_q if not ch.isascii()]
    if cjk_chars:
        if len(cjk_chars) < 2:
            return cjk_chars[0] in norm_t
        matched = [False] * len(cjk_chars)
        for idx in range(len(cjk_chars) - 1):
            if "".join(cjk_chars[idx : idx + 2]) in norm_t:
                matched[idx] = True
                matched[idx + 1] = True
        cjk_ratio = sum(matched) / len(cjk_chars)
        word_ok = not words or sum(word in norm_t for word in words) / len(words) >= 0.6
        return any(matched) and cjk_ratio >= 0.55 and word_ok
    if words:
        return sum(word in norm_t for word in words) / len(words) >= 0.6
    return False


def _utterance_covered(text: str, query: str) -> bool:
    """True when query echoes the core of the current utterance (even after ASR filler cleanup)."""
    norm_t = normalize_evidence(text)
    norm_q = normalize_evidence(query)
    if len(norm_t) < 4 or not norm_q:
        return False
    if norm_t in norm_q:
        return True
    cjk_t = [ch for ch in norm_t if not ch.isascii()]
    if len(cjk_t) >= 4:
        matched = [False] * len(cjk_t)
        for idx in range(len(cjk_t) - 1):
            if "".join(cjk_t[idx : idx + 2]) in norm_q:
                matched[idx] = True
                matched[idx + 1] = True
        hit = sum(matched)
        return hit >= 4 and hit / len(cjk_t) >= 0.7
    words_t = [word for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) >= 2]
    if len(words_t) >= 2:
        return sum(word in norm_q for word in words_t) / len(words_t) >= 0.75
    return False


def _normalize_map_call(call: ToolCall, text: str) -> ToolCall:
    item = MapQuery.model_validate(call["args"])
    if not item.query.strip() or (item.use_device_location and item.public_info):
        raise ValueError("Invalid map scope")
    if not (item.public_info or item.use_device_location):
        return call
    if _map_query_grounded(item.query, text):
        return call
    # When the model echoed the current utterance (optionally stripping ASR fillers) and appended
    # extra phrasing, clamp back to the verbatim current utterance so no extra model text or
    # history can leak downstream.
    stripped = text.strip()
    can_clamp = _utterance_covered(stripped, item.query) and (
        (item.use_device_location and len(stripped) <= 120)
        or (
            item.public_info
            and len(stripped) <= 60
            and "@" not in stripped
            and "://" not in stripped
            and not re.search(r"\d{7,}", stripped)
        )
    )
    if can_clamp:
        return {**call, "args": {**call["args"], "query": stripped}}
    raise ValueError("Unbound map query")


def _validate_read(kind: str, args: dict[str, Any], text: str) -> None:
    if kind == "weather":
        item = Weather.model_validate(args)
        date.fromisoformat(item.day)
        if not item.city.strip():
            raise ValueError("Empty city")
    elif kind == "map":
        _normalize_map_call(ToolCall(name="load_amap_maps", args=args, id="validate"), text)
    elif kind == "tasks":
        TaskQuery.model_validate(args)
    elif kind == "archive":
        recall_memory_archive.get_input_schema()(**args)
        if args.keys() - {"query", "scope", "include_superseded", "include_chat_records"}:
            raise ValueError("Invalid archive scope")


def parse_plan(calls: list[ToolCall], text: str, names: set[str]) -> list[PlannedTask]:
    """No model-chosen identities, external tools, cycles or writes without current-turn evidence."""
    if (
        len(calls) > 4
        or sum(KINDS.get(c["name"]) not in READS for c in calls) > 1
        or sum(KINDS.get(c["name"]) in READS for c in calls) > 3
    ):
        raise PlanLimit
    if len({c.get("id") for c in calls}) != len(calls):
        raise ValueError("Duplicate tool call")
    reads: list[PlannedTask] = []
    action: ToolCall | None = None
    for call in calls:
        name = call["name"]
        if name not in names or name not in KINDS or not call.get("id"):
            raise ValueError("Unavailable tool")
        kind = KINDS[name]
        if kind not in READS:
            action = call
            continue
        if len(reads) >= 3:
            raise PlanLimit
        if kind == "map":
            call = _normalize_map_call(call, text)
        else:
            _validate_read(kind, call["args"], text)
        if any(
            previous.kind == kind and (kind in {"archive", "map"} or previous.args == call["args"])
            for previous in reads
        ):
            raise ValueError("Repeated read")
        reads.append(PlannedTask(kind, call))
    if not action:
        return reads
    kind = KINDS[action["name"]]
    if kind == "cancel_scheduled":
        cancellation = ScheduledEmailCancellation.model_validate(action["args"])
        if (
            reads
            or not text.strip()
            or (cancellation.evidence and not evidence_matches(cancellation.evidence, text))
        ):
            raise ValueError("Cancellation must be standalone")
        return [PlannedTask(kind, action)]
    options = (EmailAction if kind == "email" else MediaAction).model_validate(action["args"])
    if not text.strip() or (options.evidence and not evidence_matches(options.evidence, text)):
        raise ValueError("Unbound instruction")
    deps = options.depends_on
    if isinstance(options, EmailAction) and options.weather is not None:
        args = options.weather.model_dump()
        if "query_weather" not in names:
            raise ValueError("Weather unavailable")
        _validate_read("weather", args, text)
        idx = next(
            (i for i, r in enumerate(reads) if r.kind == "weather" and r.args == args), len(reads)
        )
        if idx == len(reads):
            if len(reads) >= 3:
                raise PlanLimit
            call_id = f"{action['id']}_weather"
            if any(r.call["id"] == call_id for r in reads):
                raise ValueError("Duplicate weather call")
            reads.append(
                PlannedTask("weather", ToolCall(name="query_weather", args=args, id=call_id))
            )
        deps = list(dict.fromkeys([*(deps or []), idx]))
    if deps is None:
        deps = list(range(len(reads)))
    if len(set(deps)) != len(deps) or any(i < 0 or i >= len(reads) for i in deps):
        raise ValueError("Invalid dependencies")
    if options.condition != "always" and sum(reads[i].kind == "weather" for i in deps) != 1:
        raise ValueError("Missing or ambiguous forecast")
    if reads and options.operation in {"confirm", "cancel"}:
        raise PlanLimit
    return [*reads, PlannedTask(kind, action, tuple(deps))]
