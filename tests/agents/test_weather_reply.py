import json

import pytest

from app.agents.weather import weather_message
from app.agents.weather_reply import condition_notice, weather_summary


def _forecast(day_weather: str, night_weather: str | None, day_temp=0, night_temp=-2):
    day = "2026-12-29"
    raw = {
        "city": "上海市",
        "date": day,
        "dayweather": day_weather,
        "nightweather": night_weather,
        "daytemp": day_temp,
        "nighttemp": night_temp,
    }
    result = weather_message("上海", day, json.dumps(raw))
    assert result.response_metadata["map_status"] == "succeeded"
    return result.response_metadata["weather"]


@pytest.mark.parametrize(
    ("language", "when", "rain", "day", "night"),
    [
        ("zh-CN", "12月29日", "小雨", "白天小雨，0度", "夜间多云，-2度"),
        ("en-US", "December 29", "rain is forecast", "0°C during the day", "-2°C at night"),
        ("ja_JP", "12月29日", "雨の予報です", "日中は0度", "夜は-2度"),
        ("ko-KR", "12월 29일", "비가 예상됩니다", "낮 기온은 0도", "밤 기온은 -2도"),
        ("es-MX", "29 de diciembre", "se espera lluvia", "0 °C de día", "-2 °C de noche"),
    ],
)
def test_summary_preserves_day_and_night_without_repeating_the_email(
    language, when, rain, day, night
):
    facts = _forecast("小雨", "多云")
    result = weather_summary({**facts, "body": "secret draft"}, language)
    assert all(value in result for value in ("上海", when, rain, day, night))
    assert "secret draft" not in result
    assert result.endswith((".", "。"))


@pytest.mark.parametrize(
    ("language", "unknown", "no_rain"),
    [
        ("zh", "无法确认是否有雨", "夜间雪"),
        ("en", "unclear whether it will rain", "no rain is forecast"),
        ("ja", "雨が降るかは不明", "雨の予報はありません"),
        ("ko", "비가 올지는 아직 알 수 없습니다", "비 예보는 없습니다"),
        ("es", "no se sabe si lloverá", "no se espera lluvia"),
    ],
)
def test_partial_forecast_does_not_imply_no_rain(language, unknown, no_rain):
    partial = _forecast("阴", None, None, -2)
    summary = weather_summary(partial, language)
    assert unknown in summary and no_rain not in summary
    assert "-2" in summary and "None" not in summary
    snow = weather_summary(_forecast("阴", "雪", None, None), language)
    assert no_rain in snow and "None" not in snow
    assert "0" not in snow


@pytest.mark.parametrize(
    ("language", "unmet", "blocked", "skipped"),
    [
        ("zh", "不符合", "无法核实", "未执行"),
        ("en", "did not meet", "couldn't verify", "No action was taken"),
        ("ja", "条件に合わない", "確認できなかった", "行いませんでした"),
        ("ko", "조건과 달라", "확인할 수 없어", "진행하지 않았습니다"),
        ("es", "no cumple", "No pude verificar", "No realicé"),
    ],
)
def test_notices_distinguish_condition_and_missing_information(language, unmet, blocked, skipped):
    mismatch = condition_notice("condition_unmet", language)
    unavailable = condition_notice("blocked", language)
    assert unmet in mismatch and skipped in mismatch
    assert blocked in unavailable and skipped in unavailable
    assert unavailable != mismatch


def test_fallback_matches_english_and_does_not_infer_rain_from_a_string():
    facts = {**_forecast("阴", None), "rain": "false"}
    assert weather_summary(facts, "fr") == weather_summary(facts, "en")
    assert "unclear" in weather_summary(facts, "fr")
    assert condition_notice("blocked", "fr") == condition_notice("blocked", "en")
