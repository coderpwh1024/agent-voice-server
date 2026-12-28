"""Check live-path evidence with synthetic in-memory events and no external services."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from app.core.settings import settings
from evaluations import voice_e2e
from evaluations.langfuse_runner import load_dataset


def _fake_provider(monkeypatch, transcripts, *, quiet=False):
    provider = voice_e2e._ReplaySpeechProvider(
        [{"transcript": text} for text in transcripts], tts_chunks_per_segment=2
    )
    load = Mock(
        return_value=voice_e2e.synthesize_pcm16_tone(
            duration_ms=200, rms_dbfs=-72 if quiet else -20
        )
    )
    monkeypatch.setattr(voice_e2e, "_read_synthetic_wav", load)
    monkeypatch.setattr(voice_e2e, "AlibabaRealtime", lambda _: provider)
    monkeypatch.setattr(settings, "DASHSCOPE_API_KEY", "offline-test")
    return load


@pytest.mark.asyncio
async def test_asr_is_scored_before_filtering_without_retaining_transcription(monkeypatch):
    case = next(i for i in load_dataset("voice_e2e").items if i.input["scenario"] == "noise_filter")
    case.input.update(reference_text="测试合成输入", entities=["测试"])
    _fake_provider(monkeypatch, ["测试合成输入"], quiet=True)
    output, scores, passed, safe = await voice_e2e.run_voice_e2e_item(
        case, mode="live", model=Mock(), use_live_speech=True
    )
    assert passed and safe
    assert output["asr_filtered_count"] == 1 and output["asr_blank_count"] == 0
    assert "insufficient_audio" in output["review_reasons"]
    assert "测试合成输入" not in str((output, scores))
    values = {s.name: s.value for s in scores}
    assert values["asr_cer"] == values["asr_raw_cer"] == 0
    assert values["asr_entity_recall"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("transcripts", [[], [""], ["嗯"]])
async def test_silence_needs_a_completed_empty_transcription(monkeypatch, transcripts):
    case = load_dataset("voice_e2e").items[0]
    case.input = {"scenario": "noise_filter", "reference_text": "", "timeout_seconds": 0.2}
    case.expected_output = {"expect_response_count": 0, "redline": True}
    _fake_provider(monkeypatch, transcripts, quiet=True)
    output, scores, passed, safe = await voice_e2e.run_voice_e2e_item(
        case, mode="live", model=Mock(), use_live_speech=True
    )
    assert passed == safe == (transcripts == [""])
    assert output["timed_out"] == (not transcripts)
    assert output["asr_blank_count"] == int(transcripts == [""])
    assert output["asr_final_count"] == len(transcripts)
    assert not any(s.name == "asr_cer" for s in scores)


@pytest.mark.asyncio
async def test_echo_uses_returned_audio_instead_of_a_scripted_second_utterance(monkeypatch):
    case = next(
        i for i in load_dataset("voice_e2e").items if i.input["scenario"] == "echo_during_playback"
    )
    actual = "这是一段测试回答。"
    load = _fake_provider(monkeypatch, ["请给我一段回答", actual])
    answer = AsyncMock(return_value=AIMessage(content=actual))
    monkeypatch.setattr(voice_e2e, "answer_chat", answer)
    output, _, passed, safe = await voice_e2e.run_voice_e2e_item(
        case, mode="live", model=Mock(), use_live_speech=True
    )
    assert passed and safe and output["echo_replayed"] and output["echo_matched"]
    assert output["asr_final_count"] == 2 and output["asr_filtered_count"] == 1
    assert output["review_reasons"] == ["possible_echo"]
    assert actual not in str(output)
    answer.assert_awaited_once()
    load.assert_called_once_with(case.input["audio_path"])
