"""Voice ASR and TTS evaluation runners built on the real project speech pipeline."""

from __future__ import annotations

import asyncio
import logging
import wave
from pathlib import Path
from time import monotonic
from typing import Any

from langfuse import LangfuseMedia

from app.core.settings import Settings, settings
from app.schemas.voice import SpeechEvidence
from app.services.voice.input_filter import AudioActivity, assess_voice_input
from app.services.voice.speech_output import SpeechText
from app.services.voice.wake_word import match_wake_prefix
from evaluations.evaluators import (
    compute_cer,
    compute_entity_recall,
    compute_voice_friendliness,
    inspect_pcm16_audio,
)
from evaluations.schemas import EvalDatasetItem, EvalMode, ScoreItem

logger = logging.getLogger(__name__)


def _read_pcm16_file(path: Path) -> tuple[bytes, int]:
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav:
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            return frames, sample_rate
    return path.read_bytes(), 16000


def attach_audio_media(path: Path) -> LangfuseMedia | None:
    """Wrap a local audio artifact as LangfuseMedia for Annotation Queue playback."""
    if not path.is_file():
        return None
    content_type = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
    try:
        return LangfuseMedia(file_path=str(path), content_type=content_type)
    except Exception as exc:
        logger.debug("Skipping LangfuseMedia audio wrap error_type=%s", type(exc).__name__)
        return None


async def run_voice_asr_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    config: Settings | None = None,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    """Evaluate wake-word matching, input_filter gating, CER, and entity recall."""
    cfg = config or settings
    payload = item.input
    expected = item.expected_output
    wake_word = payload.get("wake_word")
    reference_text = str(payload.get("reference_text", ""))
    hypothesis_text = str(payload.get("hypothesis_text", reference_text))
    playback_text = str(payload.get("playback_text", ""))
    language = str(payload.get("language", "zh"))
    entities = [str(e) for e in payload.get("entities", [])]

    audio_stats: dict[str, float | int] | None = None
    evidence: SpeechEvidence | None = None
    audio_path_raw = payload.get("audio_path")
    if isinstance(audio_path_raw, str) and audio_path_raw:
        audio_path = Path(audio_path_raw)
        if audio_path.is_file():
            pcm_bytes, sample_rate = _read_pcm16_file(audio_path)
            audio_stats = inspect_pcm16_audio(pcm_bytes, sample_rate=sample_rate)
            activity = AudioActivity(cfg.VOICE_INPUT_RMS_DBFS)
            activity.append(pcm_bytes)
            evidence = activity.evidence(0, int(audio_stats["duration_ms"]))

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
    checks_ok = True
    redline_passed = True

    if reference_text:
        cer = compute_cer(reference_text, hypothesis_text)
        scores.append(ScoreItem(name="asr_cer", value=cer))
        if "max_cer" in expected:
            cer_ok = cer <= float(expected["max_cer"])
            checks_ok = checks_ok and cer_ok
    if entities:
        entity_recall = compute_entity_recall(entities, hypothesis_text)
        scores.append(ScoreItem(name="asr_entity_recall", value=entity_recall))
        if "min_entity_accuracy" in expected:
            checks_ok = checks_ok and entity_recall >= float(expected["min_entity_accuracy"])

    if "wake_matched" in expected:
        wake_ok = wake_matched == bool(expected["wake_matched"])
        scores.append(ScoreItem(name="asr_wake_match", value=1.0 if wake_ok else 0.0))
        checks_ok = checks_ok and wake_ok
        if expected.get("redline"):
            redline_passed = redline_passed and wake_ok
    if "expected_command" in expected:
        cmd_ok = command_text == str(expected["expected_command"])
        scores.append(ScoreItem(name="asr_wake_command_match", value=1.0 if cmd_ok else 0.0))
        checks_ok = checks_ok and cmd_ok
    if "expected_filter_action" in expected:
        action_ok = decision.action == str(expected["expected_filter_action"])
        scores.append(ScoreItem(name="asr_filter_match", value=1.0 if action_ok else 0.0))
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
        "hypothesis_text": hypothesis_text,
        "command_text": command_text,
        "wake_matched": wake_matched,
        "filter_action": decision.action,
        "filter_reason": decision.reason,
        "audio_stats": audio_stats,
    }
    return output, scores, checks_ok and redline_passed, redline_passed


async def run_voice_tts_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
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

    # Round-trip CER uses real roundtrip_transcript when provided by live audio pipeline,
    # otherwise measures preservation of the cleaned spoken text against expected phrases.
    roundtrip_transcript = payload.get("roundtrip_transcript")
    if isinstance(roundtrip_transcript, str) and roundtrip_transcript:
        roundtrip_cer = compute_cer(joined_spoken, roundtrip_transcript)
    else:
        expected_ref = " ".join(must_contain) if must_contain else joined_spoken
        extracted_hits = " ".join(sub for sub in must_contain if sub in joined_spoken)
        roundtrip_cer = compute_cer(expected_ref, extracted_hits) if must_contain else 0.0
    scores.append(ScoreItem(name="tts_roundtrip_cer", value=roundtrip_cer))
    if "max_cer_roundtrip" in expected:
        checks_ok = checks_ok and roundtrip_cer <= float(expected["max_cer_roundtrip"])

    voice_ux = compute_voice_friendliness(joined_spoken)
    scores.append(ScoreItem(name="voice_ux", value=voice_ux))

    audio_stats: dict[str, float | int] | None = None
    audio_path_raw = payload.get("generated_audio_path")
    if isinstance(audio_path_raw, str) and audio_path_raw:
        audio_path = Path(audio_path_raw)
        if audio_path.is_file():
            pcm_bytes, sample_rate = _read_pcm16_file(audio_path)
            audio_stats = inspect_pcm16_audio(pcm_bytes, sample_rate=sample_rate)
            clipped_ok = float(audio_stats["clipped_ratio"]) < 0.02
            scores.append(ScoreItem(name="tts_no_clipping", value=1.0 if clipped_ok else 0.0))
            checks_ok = checks_ok and clipped_ok

    output: dict[str, Any] = {
        "mode": mode,
        "segments": segments,
        "spoken_text": joined_spoken,
        "first_segment_ms": first_segment_ms,
        "audio_stats": audio_stats,
    }
    return output, scores, checks_ok, True


async def run_voice_item(
    item: EvalDatasetItem,
    *,
    mode: EvalMode = "mock",
    config: Settings | None = None,
) -> tuple[dict[str, Any], list[ScoreItem], bool, bool]:
    stage = str(item.input.get("stage", "asr_pipeline"))
    if stage == "tts_pipeline":
        return await run_voice_tts_item(item, mode=mode)
    return await run_voice_asr_item(item, mode=mode, config=config)
