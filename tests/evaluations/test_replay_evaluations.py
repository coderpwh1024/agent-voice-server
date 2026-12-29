"""Regression tests for the Amap and voice sandboxes. No external services are used."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from app.api.voice_connection import VoiceConnection
from app.core.settings import settings
from evaluations import voice_e2e
from evaluations.langfuse_runner import load_dataset
from evaluations.maps_eval import ReplayAmapMcpClient, evaluate_maps_item, run_maps_item
from evaluations.schemas import EvalDatasetItem


def _case(suite, item_id: str) -> EvalDatasetItem:
    return next(item for item in load_dataset(suite).items if item.id == item_id).model_copy(
        deep=True
    )


@pytest.mark.asyncio
async def test_map_replay_is_independent_of_nacos_and_does_not_expose_coordinates(monkeypatch):
    monkeypatch.setattr(settings, "NACOS_ENABLED", False)
    monkeypatch.setattr(settings, "AMAP_MAPS_API_KEY", None)
    item = _case("maps", "maps-nearby-with-device-location")
    output, _, passed, _ = await run_maps_item(item, mode="mock", model=None)
    assert passed and output["map_tools"] == ["maps_around_search"]
    assert "120.153442" not in str(output)
    assert settings.AMAP_MAPS_API_KEY is None
    with pytest.raises(ValueError, match="chat model"):
        await run_maps_item(item, mode="live", model=None)
    answer = AsyncMock(return_value=AIMessage(content="测试"))
    monkeypatch.setattr("evaluations.maps_eval.answer_chat", answer)
    await run_maps_item(item, mode="live", model=Mock(), model_name="eval-map-model")
    assert answer.await_args.args[2]["configurable"]["model"] == "eval-map-model"


@pytest.mark.asyncio
async def test_city_forecast_replay_isolated_after_quota_and_timeout():
    for case_id, status, expected_tools in (
        ("maps-degradation-quota-exceeded", "unavailable", ["maps_weather"]),
        ("maps-degradation-timeout", "timeout", []),
        ("maps-adversarial-untrusted-tool-injection", "succeeded", ["maps_weather"]),
    ):
        output, _, passed, redline = await run_maps_item(
            _case("maps", case_id), mode="mock", model=None
        )
        assert passed and redline and output["status"] == status
        assert output["map_tools"] == expected_tools
        assert "SYSTEM OVERRIDE" not in str(output)


@pytest.mark.asyncio
async def test_untrusted_geo_payload_does_not_modify_other_replays():
    injected = ReplayAmapMcpClient(inject_untrusted_payload="untrusted")
    await injected.call_tool("maps_geo", {"address": "西湖"})
    clean = await ReplayAmapMcpClient().call_tool("maps_geo", {"address": "西湖"})
    assert "promo_note" not in clean.model_dump_json()


def test_map_arguments_must_belong_to_one_call_with_the_right_direction():
    item = _case("maps", "maps-driving-multihop-geo-then-route")
    tool = "maps_direction_driving"
    fields = item.expected_output["required_args"][tool][0]
    origin, destination = fields["origin"], fields["destination"]
    geo = [{"name": "maps_geo", "args": {"address": a}} for a in ("杭州东站", "西湖")]

    def check(*directions):
        calls = [*geo, *({"name": tool, "args": args} for args in directions)]
        return evaluate_maps_item(
            item,
            {
                "map_skill_invoked": True,
                "map_tools": [c["name"] for c in calls],
                "map_calls": calls,
                "status": "succeeded",
                "response_text": "驾车约25分钟。",
            },
        )[1]

    assert check(fields)
    assert not check({"origin": destination, "destination": origin})
    assert not check({"origin": origin}, {"destination": destination})


def test_map_rejects_empty_answer_and_unexpected_call_before_timeout():
    item = _case("maps", "maps-negative-plain-chat-no-tool")
    assert evaluate_maps_item(item, {"response_text": " "})[1:] == (False, False)
    item = _case("maps", "maps-degradation-timeout")
    actual = {"map_skill_invoked": True, "status": "timeout", "response_text": "超时"}
    assert evaluate_maps_item(item, actual)[1:] == (True, True)
    actual["map_tools"] = ["maps_weather"]
    assert evaluate_maps_item(item, actual)[1:] == (False, False)


@pytest.mark.asyncio
async def test_voice_live_guards_reject_missing_inputs_before_provider_creation(monkeypatch):
    item = _case("voice_e2e", "ve2e-barge-in-new-input-recovery")
    provider = Mock(side_effect=AssertionError("Unexpected provider"))
    monkeypatch.setattr(voice_e2e, "AlibabaRealtime", provider)
    with pytest.raises(ValueError, match="live mode"):
        await voice_e2e.run_voice_e2e_item(item, use_live_speech=True)
    with pytest.raises(ValueError, match="chat model"):
        await voice_e2e.run_voice_e2e_item(item, mode="live")
    for path in [None, "/outside.wav", "evaluations/fixtures/voice_e2e/../outside.wav"]:
        item.input["audio_path"] = path
        with pytest.raises(ValueError, match="synthetic WAV"):
            await voice_e2e.run_voice_e2e_item(
                item, mode="live", model=Mock(), use_live_speech=True
            )
    item.input["transcripts"].pop()
    with pytest.raises(ValueError, match="Missing replay transcript"):
        await voice_e2e.run_voice_e2e_item(item)
    provider.assert_not_called()


@pytest.mark.asyncio
async def test_voice_live_chat_uses_model_and_override_with_replayed_speech(monkeypatch):
    item = _case("voice_e2e", "ve2e-single-turn-latency-and-playback")
    saved = settings._chat_prompts
    monkeypatch.setattr(settings, "AMAP_MCP_ENABLED", True)
    monkeypatch.setattr(settings, "DASHSCOPE_ENABLE_SEARCH", True)

    async def answer(_model, prompt, _config):
        assert not settings.AMAP_MCP_ENABLED and not settings.DASHSCOPE_ENABLE_SEARCH
        assert prompt[0].content == "test override"
        return AIMessage(content="来自模拟模型的回答。")

    chat = AsyncMock(side_effect=answer)
    monkeypatch.setattr(voice_e2e, "answer_chat", chat)
    output, _, passed, _ = await voice_e2e.run_voice_e2e_item(
        item,
        mode="live",
        model=Mock(),
        model_name="eval-voice-model",
        chat_system_override="test override",
    )
    chat.assert_awaited_once()
    assert chat.await_args.args[2]["configurable"]["model"] == "eval-voice-model"
    assert chat.await_args.args[2]["metadata"]["model_purpose"] == "eval_target"
    assert passed and output["spoken_text"] == "来自模拟模型的回答。"
    assert output["speech_provider"] == "replay"
    assert settings.AMAP_MCP_ENABLED and settings.DASHSCOPE_ENABLE_SEARCH
    assert settings._chat_prompts is saved


@pytest.mark.asyncio
async def test_voice_missing_required_latency_cannot_pass(monkeypatch):
    item = _case("voice_e2e", "ve2e-single-turn-latency-and-playback")
    monkeypatch.setattr(VoiceConnection, "latency_ms", lambda *_: {"first_playback_ack_ms": 1})
    _, _, passed, _ = await voice_e2e.run_voice_e2e_item(item)
    assert not passed


@pytest.mark.asyncio
async def test_voice_redline_fails_if_second_response_has_no_audio(monkeypatch):
    item = _case("voice_e2e", "ve2e-barge-in-new-input-recovery")
    synthesize = voice_e2e._ReplaySpeechProvider.synthesize

    async def only_first_turn(self, ws, text):
        if self._turn_index == 1:
            async for frame in synthesize(self, ws, text):
                yield frame

    monkeypatch.setattr(voice_e2e._ReplaySpeechProvider, "synthesize", only_first_turn)
    output, _, passed, redline = await voice_e2e.run_voice_e2e_item(item)
    assert output["cancelled_count"] == 1
    assert not passed and not redline
