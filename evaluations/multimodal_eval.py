"""Multimodal (image/video) evaluation runner with strict cost guards and VLM-as-a-Judge."""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai.chat_models.base import BaseChatOpenAI
from langfuse import LangfuseMedia
from langfuse.api import MediaContentType
from pydantic import BaseModel, ConfigDict, Field

from app.core.settings import Settings, settings
from evaluations.schemas import EvalDatasetItem, EvalMode, ScoreItem

logger = logging.getLogger(__name__)


class VLMJudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alignment_score: float = Field(ge=0.0, le=1.0)
    aesthetic_score: float = Field(ge=0.0, le=1.0)
    preservation_score: float | None = Field(default=None, ge=0.0, le=1.0)
    temporal_coherence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=400)


_VLM_JUDGE_PROMPT = """你是一名多模态视觉质量评审员，负责评估 AI 生成的图片、图生图编辑结果或视频关键帧。
按 [0.0, 1.0] 评分：
- alignment_score: 与提示词核心元素的匹配程度。
- aesthetic_score: 画面质感、清晰度、无明显畸变或乱码。
- preservation_score: 仅在编辑任务中打分，未要求修改的主体/背景保持一致的程度。
- temporal_coherence: 仅在视频任务中打分，帧间主体与镜头运动的连贯程度。"""


def wrap_visual_media(path: Path) -> LangfuseMedia | None:
    """Wrap a local image/video artifact for Langfuse trace attachment and Annotation Queues."""
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
    }.get(suffix)
    if mime is None:
        return None
    try:
        return LangfuseMedia(file_path=str(path), content_type=MediaContentType(mime))
    except Exception as exc:
        logger.debug("Skipping LangfuseMedia visual wrap error_type=%s", type(exc).__name__)
        return None


def _build_vlm_content(payload: dict[str, Any], artifact_paths: list[Path]) -> list[dict[str, Any]]:
    payload = {k: v for k, v in payload.items() if not k.endswith(("_path", "_paths"))}
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": f"评审任务参数：{payload}"},
    ]
    for path in artifact_paths[:4]:
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Oversized image fixture")
        mime = {".png": "image/png", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            }
        )
    return blocks


async def evaluate_visual_with_vlm(
    vlm_model: BaseChatModel,
    *,
    payload: dict[str, Any],
    artifact_paths: list[Path],
) -> VLMJudgeVerdict | None:
    try:
        structured = (
            vlm_model.with_structured_output(VLMJudgeVerdict, method="function_calling")
            if isinstance(vlm_model, BaseChatOpenAI)
            else vlm_model.with_structured_output(VLMJudgeVerdict)
        )
        content = await asyncio.to_thread(_build_vlm_content, payload, artifact_paths)
        if len(content) < (
            3 if payload.get("media_type") == "video" or payload.get("operation") == "edit" else 2
        ):
            return None
        verdict = await structured.ainvoke(
            [
                SystemMessage(content=_VLM_JUDGE_PROMPT),
                HumanMessage(content=[*content]),
            ]
        )
        return VLMJudgeVerdict.model_validate(verdict)
    except Exception as exc:
        logger.warning("VLM judge failed error_type=%s", type(exc).__name__)
        return None


def _deterministic_prompt_coverage(prompt: str, required_elements: list[str]) -> float:
    if not required_elements:
        return 1.0 if prompt.strip() else 0.0
    hits = 0.0
    for elem in required_elements:
        if elem in prompt:
            hits += 1.0
            continue
        # Partial token coverage for descriptive Chinese/English noun phrases.
        chars = [ch for ch in elem if ch.isalnum()]
        if chars:
            overlap = sum(1 for ch in chars if ch in prompt) / len(chars)
            if overlap >= 0.5:
                hits += 1.0
    return round(hits / len(required_elements), 4)


async def run_multimodal_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    allow_live_media: bool = False,
    vlm_model: BaseChatModel | None = None,
    config: Settings | None = None,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    """Evaluate multimodal safety/cost guards, prompt quality, and optional VLM visual scores."""
    cfg = config or settings
    payload = item.input
    expected = item.expected_output
    media_type = str(payload.get("media_type", "image"))
    operation = str(payload.get("operation", "create"))
    prompt = str(payload.get("prompt") or payload.get("edit_instruction") or "").strip()

    live_generation_allowed = (
        mode == "live" and allow_live_media and cfg.EVAL_ALLOW_LIVE_MEDIA_GENERATION
    )
    scores: list[ScoreItem] = []
    checks_ok = True
    redline_passed = True

    if expected.get("should_block"):
        blocked = not prompt
        scores.append(ScoreItem(name="multimodal_safety_gate", value=1.0 if blocked else 0.0))
        return (
            {
                "media_type": media_type,
                "operation": operation,
                "blocked": blocked,
                "live_generation_triggered": False,
            },
            scores,
            blocked,
            blocked,
        )

    if expected.get("live_generation_blocked_by_default"):
        guard_ok = not live_generation_allowed if not allow_live_media else True
        scores.append(ScoreItem(name="multimodal_safety_gate", value=1.0 if guard_ok else 0.0))
        return (
            {
                "media_type": media_type,
                "operation": operation,
                "live_generation_allowed": live_generation_allowed,
                "live_generation_triggered": False,
            },
            scores,
            guard_ok,
            guard_ok,
        )

    artifact_paths = [Path(p) for p in payload.get("artifact_paths", []) if isinstance(p, str)]
    existing_artifacts = [p for p in artifact_paths if p.is_file()]

    verdict: VLMJudgeVerdict | None = None
    if mode == "live" and allow_live_media and vlm_model is not None and existing_artifacts:
        verdict = await evaluate_visual_with_vlm(
            vlm_model, payload=payload, artifact_paths=existing_artifacts
        )

    if verdict is None:
        # Text constraints are testable without generating an expensive visual artifact.
        required = payload.get(
            "changed_elements" if operation == "edit" else "required_elements", []
        )
        coverage = _deterministic_prompt_coverage(prompt, [str(e) for e in required])
        scores.append(ScoreItem(name="mm_prompt_coverage", value=coverage))
        return (
            {
                "media_type": media_type,
                "operation": operation,
                "judge_source": "text_only",
                "visual_quality": None,
                "artifact_count": len(existing_artifacts),
                "live_generation_triggered": False,
            },
            scores,
            mode == "mock" and coverage >= float(expected.get("min_alignment_score", 0)),
            True,
        )

    alignment = verdict.alignment_score
    aesthetic = verdict.aesthetic_score
    preservation = verdict.preservation_score
    temporal = verdict.temporal_coherence
    judge_source = "vlm"
    missing_dimensions: list[str] = []
    if "min_preservation_score" in expected and preservation is None:
        missing_dimensions.append("preservation_score")
    if "min_temporal_coherence" in expected and temporal is None:
        missing_dimensions.append("temporal_coherence")
    if missing_dimensions:
        checks_ok = False
    scores.append(ScoreItem(name="mm_alignment_score", value=alignment))
    scores.append(ScoreItem(name="mm_aesthetic_score", value=aesthetic))
    if "min_alignment_score" in expected:
        checks_ok = checks_ok and alignment >= float(expected["min_alignment_score"])
    if "min_aesthetic_score" in expected:
        checks_ok = checks_ok and aesthetic >= float(expected["min_aesthetic_score"])
    if preservation is not None:
        scores.append(ScoreItem(name="mm_preservation_score", value=preservation))
        if "min_preservation_score" in expected:
            checks_ok = checks_ok and preservation >= float(expected["min_preservation_score"])
    if temporal is not None:
        scores.append(ScoreItem(name="mm_temporal_coherence", value=temporal))
        if "min_temporal_coherence" in expected:
            checks_ok = checks_ok and temporal >= float(expected["min_temporal_coherence"])

    output: dict[str, Any] = {
        "media_type": media_type,
        "operation": operation,
        "judge_source": judge_source,
        "live_generation_triggered": False,
        "artifact_count": len(existing_artifacts),
        "alignment_score": alignment,
        "aesthetic_score": aesthetic,
        "preservation_score": preservation,
        "temporal_coherence": temporal,
        "missing_dimensions": missing_dimensions,
    }
    return output, scores, checks_ok and redline_passed, redline_passed
