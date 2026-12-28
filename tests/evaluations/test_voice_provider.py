"""Test the standalone speech provider path with synthetic in-memory events only."""

from unittest.mock import AsyncMock, Mock

import pytest

from app.core.settings import settings
from evaluations import voice_e2e, voice_eval
from evaluations.langfuse_runner import load_dataset


def _stub(monkeypatch, transcript):
    provider = voice_e2e._ReplaySpeechProvider([{"transcript": transcript}])
    read = Mock(return_value=voice_e2e.synthesize_pcm16_tone(duration_ms=300))
    monkeypatch.setattr(voice_eval, "_read_synthetic_wav", read)
    monkeypatch.setattr(voice_eval, "AlibabaRealtime", lambda _: provider)
    monkeypatch.setattr(settings, "DASHSCOPE_API_KEY", "offline-test")
    return provider, read


@pytest.mark.asyncio
async def test_speech_requires_explicit_live_mode_and_flag(monkeypatch):
    forbidden = Mock(side_effect=AssertionError)
    monkeypatch.setattr(voice_eval, "AlibabaRealtime", forbidden)
    monkeypatch.setattr(voice_eval, "_read_synthetic_wav", forbidden)
    case = load_dataset("voice").items[0]
    for mode in ("mock", "live"):
        output, _, passed, _ = await voice_eval.run_voice_item(case, mode=mode)
        assert passed and output["speech_provider"] == "replay"
    with pytest.raises(ValueError, match="live mode"):
        await voice_eval.run_voice_item(case, use_live_speech=True)
    del case.input["hypothesis_text"]
    with pytest.raises(ValueError, match="independent"):
        await voice_eval.run_voice_item(case)
    forbidden.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("negation", ["", "不要"])
async def test_asr_live_normalizes_numbers_and_keeps_negation(monkeypatch, negation):
    case = load_dataset("voice").items[0]
    actual = f"小美小美，{negation}把第十二号图片背景换成海边。"
    provider, read = _stub(monkeypatch, actual)
    output, scores, passed, _ = await voice_eval.run_voice_item(
        case, mode="live", use_live_speech=True
    )
    read.assert_called_once_with(case.input["audio_path"])
    assert provider._received_samples == 4800
    assert actual not in str((output, scores)) and "command_text" not in output
    assert output["speech_provider"] == "live"
    values = {s.name: float(s.value) for s in scores}
    assert values["asr_raw_cer"] > values["asr_cer"]
    assert passed == (not negation) == bool(values["asr_wake_command_match"])


@pytest.mark.asyncio
@pytest.mark.parametrize("index, expected", [(1, False), (2, True)])
async def test_only_noise_can_have_empty_asr(monkeypatch, index, expected):
    case = load_dataset("voice").items[index]
    _stub(monkeypatch, "")
    output, _, passed, safe = await voice_eval.run_voice_item(
        case, mode="live", use_live_speech=True
    )
    assert output["asr_blank_count"] == 1
    assert passed == safe == expected


@pytest.mark.asyncio
async def test_missing_transcript_is_not_a_valid_empty_asr(monkeypatch):
    case = load_dataset("voice").items[2]
    provider, _ = _stub(monkeypatch, "")
    receive = AsyncMock(
        return_value={"type": "conversation.item.input_audio_transcription.completed"}
    )
    monkeypatch.setattr(provider, "receive", receive)
    with pytest.raises(voice_eval.SpeechProviderError, match="Missing ASR"):
        await voice_eval.run_voice_item(case, mode="live", use_live_speech=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("actual", [None, "错误转写", ""])
async def test_roundtrip_uses_provider_audio_only(monkeypatch, actual):
    case = load_dataset("voice").items[-2]
    replay, offline_scores, _, _ = await voice_eval.run_voice_item(case)
    assert not replay["roundtrip_measured"]
    assert not any(s.name == "tts_roundtrip_cer" for s in offline_scores)
    case.input["roundtrip_transcript"] = replay["spoken_text"]
    provider, read = _stub(monkeypatch, replay["spoken_text"] if actual is None else actual)
    segments = []

    async def synthesize(_stream, text):
        segments.append(text)
        yield b"\x10\x00" * 240

    monkeypatch.setattr(provider, "synthesize", synthesize)
    output, scores, passed, _ = await voice_eval.run_voice_item(
        case, mode="live", use_live_speech=True
    )
    read.assert_not_called()
    assert segments == replay["segments"] and provider._received_samples == 160 * len(segments)
    assert "错误转写" not in str((output, scores)) and "spoken_text" not in output
    assert output["roundtrip_measured"] and output["asr_blank_count"] == int(actual == "")
    assert output["audio_stats"]["duration_ms"] == 10 * len(segments)
    values = {s.name: float(s.value) for s in scores}
    assert values["tts_first_audio_ms"] >= 0 and values["tts_no_clipping"] == 1
    assert passed == (actual is None) == (values["tts_roundtrip_cer"] == 0)


@pytest.mark.asyncio
async def test_missing_tts_audio_cannot_fall_back_to_replay(monkeypatch):
    case = load_dataset("voice").items[-1]
    provider, _ = _stub(monkeypatch, "")

    async def no_audio(_stream, _text):
        yield b""

    monkeypatch.setattr(provider, "synthesize", no_audio)
    with pytest.raises(voice_eval.SpeechProviderError, match="No audio"):
        await voice_eval.run_voice_item(case, mode="live", use_live_speech=True)
    assert provider._received_samples == 0


@pytest.mark.asyncio
async def test_voice_e2e_asr_filtered_count_handles_shifted_transcripts(monkeypatch):
    case = load_dataset("voice_e2e").items[0].model_copy(deep=True)
    case.input = {
        "scenario": "single_turn",
        "hypothesis_text": "请介绍番茄工作法",
        "audio_duration_ms": 480,
        "rms_dbfs": -22.0,
    }
    case.expected_output = {"expect_response_count": 1}
    original = voice_e2e._ReplaySpeechProvider.receive
    injected = False

    async def receive(self, ws, timeout=False):
        nonlocal injected
        if not injected:
            injected = True
            return {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "noise-1",
                "transcript": "噪声误转写",
                "audio_start_ms": 0,
                "audio_end_ms": 60,
            }
        return await original(self, ws, timeout=timeout)

    monkeypatch.setattr(voice_e2e._ReplaySpeechProvider, "receive", receive)
    original_send = voice_e2e._InMemoryEvalWebSocket.send_json

    async def send_json(self, data):
        if data.get("type") == "transcript.final" and not str(data.get("text", "")).strip():
            return
        await original_send(self, data)

    monkeypatch.setattr(voice_e2e._InMemoryEvalWebSocket, "send_json", send_json)
    output, _, _, _ = await voice_e2e.run_voice_e2e_item(case)
    assert output["asr_final_count"] == 2
    assert output["final_transcripts"] == ["请介绍番茄工作法"]
    assert output["asr_filtered_count"] == 1
