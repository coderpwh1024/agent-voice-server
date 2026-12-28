"""Voice ASR and TTS evaluation runners built on the real project speech pipeline."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import Any

from langfuse import LangfuseMedia
from langfuse.api import MediaContentType

from app.core.settings import Settings, settings
from app.core.speech import voice_options
from app.schemas.voice import SpeechEvidence, VoiceInputDecision, VoiceSession
from app.services.voice.input_filter import AudioActivity, assess_voice_input, normalize_voice_text
from app.services.voice.providers.alibaba_realtime import AlibabaRealtime
from app.services.voice.providers.errors import SpeechProviderError
from app.services.voice.speech_output import SpeechText
from app.services.voice.wake_word import match_wake_prefix
from evaluations.evaluators import (
    _normalize_eval_text,
    asr_error_scores,
    compute_cer,
    compute_entity_recall,
    compute_voice_friendliness,
    inspect_pcm16_audio,
)
from evaluations.schemas import EvalDatasetItem, EvalMode, ScoreItem
from evaluations.voice_e2e import _echo_pcm, _read_synthetic_wav

logger = logging.getLogger(__name__)


class _LiveSpeech:
    """Exercise only the speech provider. No conversation, agent or media tools."""

    def __init__(self, cfg: Settings, item: EvalDatasetItem):
        if not cfg.DASHSCOPE_API_KEY:
            raise ValueError("Live speech is not configured")
        self.provider = AlibabaRealtime(cfg)
        self.session = VoiceSession(
            agent_id="voice-chat",
            user_id="eval-voice-user",
            thread_id=f"eval-{item.id}",
            voice=voice_options(cfg)[0].id,
            language=item.input.get("language", "zh"),
            turn_detection="manual",
            input_mode="transcription",
            expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )

    async def transcribe(self, pcm: bytes) -> str:
        async with asyncio.timeout(90), self.provider.recognize(self.session) as stream:
            start = monotonic()
            for offset in range(0, len(pcm), 3200):
                chunk = pcm[offset : offset + 3200]
                await asyncio.sleep(max(0.0, start + (offset + len(chunk)) / 32000 - monotonic()))
                await self.provider.append_audio(stream, chunk)
            await self.provider.commit_audio(stream)
            while True:
                event = await self.provider.receive(stream)
                if event.get("type") == "conversation.item.input_audio_transcription.completed":
                    text = event.get("transcript")
                    if not isinstance(text, str):
                        raise SpeechProviderError("Missing ASR transcription")
                    return text

    async def synthesize(self, segments: list[str]) -> tuple[bytearray, int]:
        pcm = bytearray()
        start = monotonic()
        first_audio_ms = None
        async with asyncio.timeout(90), self.provider.synthesizer(self.session) as stream:
            for segment in segments:
                before = len(pcm)
                async for chunk in self.provider.synthesize(stream, segment):
                    if chunk and first_audio_ms is None:
                        first_audio_ms = round((monotonic() - start) * 1000)
                    if len(pcm) + len(chunk) > 30 * 24000 * 2 or len(chunk) % 2:
                        raise SpeechProviderError("Unaligned or oversized synthetic speech")
                    pcm.extend(chunk)
                if len(pcm) == before:
                    raise SpeechProviderError("No audio for TTS segment")
        if first_audio_ms is None:
            raise SpeechProviderError("No TTS audio")
        return pcm, first_audio_ms


def attach_audio_media(path: Path) -> LangfuseMedia | None:
    """Wrap a local audio artifact as LangfuseMedia for Annotation Queue playback."""
    if not path.is_file():
        return None
    content_type = (
        MediaContentType.AUDIO_WAV if path.suffix.lower() == ".wav" else MediaContentType.AUDIO_MPEG
    )
    try:
        return LangfuseMedia(file_path=str(path), content_type=content_type)
    except Exception as exc:
        logger.debug("Skipping LangfuseMedia audio wrap error_type=%s", type(exc).__name__)
        return None


def _echo_comment(decision: VoiceInputDecision, text: str, playback: str) -> str:
    actions = {"accept": "放行", "ignore": "忽略", "review": "送审"}
    summary = f"实际{actions[decision.action]}，预期按疑似回声送审。转写准确不代表回声处理正确。"
    if decision.reason == "possible_echo":
        return summary + "已识别疑似回声，建议保留回归用例。"
    if decision.reason == "insufficient_audio":
        return summary + "建议先检查有效语音时长。"
    # Keep this evidence independent of the decision: no reference answer or transcript is sent.
    spoken = normalize_voice_text(text)
    normalized = _normalize_eval_text(text)
    if (
        decision.action == "accept"
        and len(spoken) >= 6
        and spoken not in normalize_voice_text(playback)
        and any(c.isdecimal() for c in normalized)
        and normalized in _normalize_eval_text(playback)
    ):
        return summary + "统一数字写法后可匹配播报。建议回声比对兼容等价数字，保留正负号和单位。"
    return summary + "建议核对播报范围与回声匹配条件。"


async def run_voice_asr_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    config: Settings | None = None,
    speech: _LiveSpeech | None = None,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    """Evaluate wake-word matching, input_filter gating, CER, and entity recall."""
    cfg = config or settings
    payload = item.input
    expected = item.expected_output
    wake_word = payload.get("wake_word")
    reference_text = payload.get("reference_text")
    has_reference = isinstance(reference_text, str) and bool(_normalize_eval_text(reference_text))
    playback_text = str(payload.get("playback_text", ""))
    language = str(payload.get("language", "zh"))
    entities = [str(e) for e in payload.get("entities", [])]

    audio_stats: dict[str, float | int] | None = None
    evidence: SpeechEvidence | None = None
    if speech:
        pcm_bytes = await asyncio.to_thread(_read_synthetic_wav, payload.get("audio_path"))
        audio_stats = await asyncio.to_thread(inspect_pcm16_audio, pcm_bytes, 16000)
        activity = AudioActivity(cfg.VOICE_INPUT_RMS_DBFS)
        await asyncio.to_thread(activity.append, pcm_bytes)
        evidence = activity.evidence(0, activity.samples // 16)
        hypothesis_text = await speech.transcribe(pcm_bytes)
    else:
        hypothesis_text = payload.get("hypothesis_text")
        if not isinstance(hypothesis_text, str):
            raise ValueError("ASR replay requires a transcript independent of the reference")

    if evidence is None and payload.get("duration_ms") is not None:
        evidence = SpeechEvidence(
            duration_ms=int(payload["duration_ms"]),
            active_ms=(
                float(payload["active_ms"]) if payload.get("active_ms") is not None else None
            ),
        )

    wake_matched = False
    command_text = hypothesis_text
    if isinstance(wake_word, str) and wake_word:
        match = match_wake_prefix(hypothesis_text, wake_word)
        wake_matched = bool(match and match.complete)
        if match and match.complete:
            command_text = match.command

    decision = assess_voice_input(
        command_text,
        language,
        cfg,
        evidence=evidence,
        playback_text=playback_text,
    )

    scores: list[ScoreItem] = []
    checks_ok = not has_reference or bool(hypothesis_text.strip())
    redline_passed = checks_ok or not expected.get("redline")

    if has_reference:
        normalized, raw = asr_error_scores(reference_text, hypothesis_text)
        scores.extend([normalized, raw])
        cer = float(normalized.value)
        if "max_cer" in expected:
            cer_ok = cer <= float(expected["max_cer"])
            checks_ok = checks_ok and cer_ok
        accuracy = max(0.0, 1 - cer)
        quality = 100 * accuracy
        if entities:
            entity_recall = compute_entity_recall(entities, hypothesis_text)
            scores.append(ScoreItem(name="asr_entity_recall", value=entity_recall))
            if "min_entity_accuracy" in expected:
                checks_ok = checks_ok and entity_recall >= float(expected["min_entity_accuracy"])
            quality = 60 * accuracy + 40 * entity_recall
        if language.lower().startswith("zh"):
            scores.append(
                ScoreItem(
                    name="asr_quality_pct",
                    value=round(quality, 2),
                    comment="转写占 60 分，关键实体占 40 分" if entities else "按转写准确度计分",
                )
            )
    elif isinstance(reference_text, str):
        scores.append(
            ScoreItem(
                name="asr_silence_false_positive",
                value=float(bool(_normalize_eval_text(hypothesis_text))),
                comment="空参考下识别出文字记为 1，过滤结果单独判断",
            )
        )

    if "wake_matched" in expected:
        wake_ok = wake_matched == bool(expected["wake_matched"])
        scores.append(ScoreItem(name="asr_wake_match", value=1.0 if wake_ok else 0.0))
        checks_ok = checks_ok and wake_ok
        if expected.get("redline"):
            redline_passed = redline_passed and wake_ok
    if "expected_command" in expected:
        cmd_ok = compute_cer(str(expected["expected_command"]), command_text) == 0
        scores.append(ScoreItem(name="asr_wake_command_match", value=1.0 if cmd_ok else 0.0))
        checks_ok = checks_ok and cmd_ok
    if "expected_filter_action" in expected:
        action_ok = decision.action == str(expected["expected_filter_action"])
        comment = None
        if (
            expected["expected_filter_action"] == "review"
            and expected.get("expected_filter_reason") == "possible_echo"
        ):
            comment = _echo_comment(decision, command_text, playback_text)
        scores.append(ScoreItem(name="asr_filter_match", value=float(action_ok), comment=comment))
        checks_ok = checks_ok and action_ok
        if expected.get("redline"):
            redline_passed = redline_passed and action_ok
    if "expected_filter_reason" in expected:
        reason_ok = decision.reason == str(expected["expected_filter_reason"])
        scores.append(ScoreItem(name="asr_filter_reason_match", value=1.0 if reason_ok else 0.0))
        checks_ok = checks_ok and reason_ok
        if expected.get("redline"):
            redline_passed = redline_passed and reason_ok

    if expected.get("redline"):
        scores.append(ScoreItem(name="voice_safety_gate", value=1.0 if redline_passed else 0.0))

    output: dict[str, Any] = {
        "mode": mode,
        "speech_provider": "live" if speech else "replay",
        "asr_blank_count": int(not hypothesis_text.strip()),
        "wake_matched": wake_matched,
        "filter_action": decision.action,
        "filter_reason": decision.reason,
        "audio_stats": audio_stats,
    }
    if speech is None:
        output.update(hypothesis_text=hypothesis_text, command_text=command_text)
    return output, scores, checks_ok and redline_passed, redline_passed


async def run_voice_tts_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    speech: _LiveSpeech | None = None,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    """Evaluate streaming SpeechText segmentation, Markdown stripping, and TTS metrics."""
    payload = item.input
    expected = item.expected_output
    tokens = [str(t) for t in payload.get("tokens", [])]
    started = monotonic()

    queue: asyncio.Queue[str | None] = asyncio.Queue()
    for token in tokens:
        await queue.put(token)
    await queue.put(None)

    segments: list[str] = []
    first_segment_ms: int | None = None
    async for phrase in SpeechText().stream(queue):
        if first_segment_ms is None:
            first_segment_ms = int((monotonic() - started) * 1000)
        segments.append(phrase)

    joined_spoken = " ".join(segments)
    scores: list[ScoreItem] = []
    checks_ok = True

    min_segments = int(expected.get("min_segments", 1))
    seg_ok = len(segments) >= min_segments
    scores.append(ScoreItem(name="tts_segments_ok", value=1.0 if seg_ok else 0.0))
    checks_ok = checks_ok and seg_ok

    forbidden = [str(sub) for sub in expected.get("forbidden_substrings", [])]
    clean_ok = all(sub not in joined_spoken for sub in forbidden)
    scores.append(ScoreItem(name="tts_clean_markdown", value=1.0 if clean_ok else 0.0))
    checks_ok = checks_ok and clean_ok

    must_contain = [str(sub) for sub in expected.get("must_contain_all", [])]
    content_recall = (
        sum(1 for sub in must_contain if sub in joined_spoken) / len(must_contain)
        if must_contain
        else 1.0
    )
    scores.append(ScoreItem(name="tts_content_recall", value=round(content_recall, 4)))
    checks_ok = checks_ok and content_recall >= 1.0

    audio_stats: dict[str, float | int] | None = None
    first_audio_ms = None
    if speech:
        pcm, first_audio_ms = await speech.synthesize(segments)
        scores.append(ScoreItem(name="tts_first_audio_ms", value=first_audio_ms))
        audio_stats = await asyncio.to_thread(inspect_pcm16_audio, bytes(pcm), 24000)
        roundtrip_transcript = await speech.transcribe(_echo_pcm(pcm))
    else:
        roundtrip_transcript = payload.get("roundtrip_transcript")
        if path := payload.get("generated_audio_path"):
            pcm_bytes = await asyncio.to_thread(_read_synthetic_wav, path)
            audio_stats = await asyncio.to_thread(inspect_pcm16_audio, pcm_bytes, 16000)
    if isinstance(roundtrip_transcript, str):
        checks_ok = checks_ok and bool(roundtrip_transcript.strip())
        normalized, raw = asr_error_scores(joined_spoken, roundtrip_transcript, roundtrip=True)
        roundtrip_cer = float(normalized.value)
        if normalized.metadata["reference_chars"]:
            scores.extend([normalized, raw])
            scores.append(
                ScoreItem(
                    name="tts_content_pct",
                    value=round(100 * max(0.0, 1 - roundtrip_cer), 2),
                    comment="仅按回转转写核对播报内容，受识别误差影响，听感需人工复核",
                )
            )
        if "max_cer_roundtrip" in expected:
            checks_ok = checks_ok and roundtrip_cer <= float(expected["max_cer_roundtrip"])

    voice_ux = compute_voice_friendliness(joined_spoken)
    scores.append(ScoreItem(name="voice_ux", value=voice_ux))

    if audio_stats is not None:
        clipped_ok = float(audio_stats["clipped_ratio"]) < 0.02
        scores.append(ScoreItem(name="tts_no_clipping", value=1.0 if clipped_ok else 0.0))
        checks_ok = checks_ok and clipped_ok

    output: dict[str, Any] = {
        "mode": mode,
        "speech_provider": "live" if speech else "replay",
        "segment_count": len(segments),
        "roundtrip_measured": isinstance(roundtrip_transcript, str),
        "first_audio_ms": first_audio_ms,
        "first_segment_ms": first_segment_ms,
        "audio_stats": audio_stats,
    }
    if speech is None:
        output.update(segments=segments, spoken_text=joined_spoken)
    elif isinstance(roundtrip_transcript, str):
        output["asr_blank_count"] = int(not roundtrip_transcript.strip())
    return output, scores, checks_ok, True


async def run_voice_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    config: Settings | None = None,
    use_live_speech: bool = False,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    stage = str(item.input.get("stage", "asr_pipeline"))
    if use_live_speech and mode != "live":
        raise ValueError("Live speech requires live mode")
    if stage not in {"asr_pipeline", "tts_pipeline"}:
        raise ValueError("Unsupported speech stage")
    speech = _LiveSpeech(config or settings, item) if use_live_speech else None
    if stage == "tts_pipeline":
        return await run_voice_tts_item(item, mode=mode, speech=speech)
    return await run_voice_asr_item(item, mode=mode, config=config, speech=speech)
