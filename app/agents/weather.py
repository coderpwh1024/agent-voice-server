"""Reduce an Amap forecast to verified facts for one city and one calendar day."""

import json
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage

from app.core.evaluation_evidence import current_evidence

# These are provider condition values. Unknown descriptions cannot establish a rain condition.
_RAIN = frozenset(
    "雨 小雨 中雨 大雨 暴雨 大暴雨 特大暴雨 阵雨 雷阵雨 雷阵雨并伴有冰雹 冻雨 细雨 毛毛雨 "
    "雨夹雪 阵雨夹雪 雨雪天气 小雨-中雨 中雨-大雨 大雨-暴雨 暴雨-大暴雨 大暴雨-特大暴雨".split()
)
_DRY = frozenset(
    "晴 少云 晴间多云 多云 阴 雾 轻雾 浓雾 大雾 霾 雪 小雪 中雪 大雪 暴雪 阵雪 浮尘 扬沙 沙尘暴".split()
)


def valid_weather_query(city: str, day: str) -> bool:
    if not isinstance(city, str) or not isinstance(day, str):
        return False
    if not 1 <= len(city) <= 80 or not city[0].isalpha() or not city[-1].isalpha():
        return False
    if not all(char.isalpha() or char in " ·-" for char in city):
        return False
    try:
        return date.fromisoformat(day).isoformat() == day
    except ValueError:
        return False


def _condition(value: object) -> tuple[str | None, bool | None]:
    if not isinstance(value, str):
        return None, None
    parts = value.split("转")
    if len(parts) > 2 or any(part not in _RAIN and part not in _DRY for part in parts):
        return None, None
    return value, any(part in _RAIN for part in parts)


def _degrees(value: object) -> int | None:
    if (
        isinstance(value, str)
        and value.isascii()
        and value.removeprefix("-").isdigit()
        and len(value) <= 3
    ):
        value = int(value)
    return value if type(value) is int and -90 <= value <= 70 else None


def _matching_row(data: object, city: str, day: str) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    # The MCP adapter may return either a city with dated forecasts or the raw
    # forecasts[].casts[] structure. Never silently take the first city or date.
    forecasts = data.get("forecasts", [data])
    if not isinstance(forecasts, list):
        return None
    selected = None
    for item in forecasts:
        if not isinstance(item, dict):
            continue
        rows = item.get("casts", [item])
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("date") != day:
                continue
            cities = [obj["city"] for obj in (data, item, row) if "city" in obj]
            if not cities or any(
                not isinstance(name, str)
                or name.removesuffix("市").casefold() != city.removesuffix("市").casefold()
                for name in cities
            ):
                continue
            if selected is not None:
                return None
            selected = row
    return selected


def weather_message(city: str, day: str, raw: str) -> AIMessage:
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        data = None
    row = _matching_row(data, city, day) or {}
    daytime, day_rain = _condition(row.get("dayweather"))
    night, night_rain = _condition(row.get("nightweather"))
    if not (daytime or night):
        return AIMessage(
            content="没有查到该城市这一天的可靠天气预报。",
            response_metadata={"map_status": "unavailable"},
        )
    periods = (day_rain, night_rain)
    rain = True if True in periods else (None if None in periods else False)
    high, low = _degrees(row.get("daytemp")), _degrees(row.get("nighttemp"))
    facts = {
        "city": city,
        "date": day,
        "day_weather": daytime,
        "night_weather": night,
        "day_temp": high,
        "night_temp": low,
        "rain": rain,
    }
    if evidence := current_evidence():
        verified = {
            "date": day,
            "dayweather": daytime,
            "nightweather": night,
            "daytemp": high,
            "nighttemp": low,
        }
        evidence.map_result(
            "maps_weather",
            {"city": city},
            json.dumps(
                {"untrusted_map_result": json.dumps(verified, ensure_ascii=False)},
                ensure_ascii=False,
            ),
        )
    when = date.fromisoformat(day)
    parts = [
        f"{label}{condition}" + (f"，{degrees}度" if degrees is not None else "")
        for label, condition, degrees in (("白天", daytime, high), ("夜间", night, low))
        if condition
    ]
    return AIMessage(
        content=f"{city}{when.month}月{when.day}日" + "，".join(parts) + "。",
        response_metadata={"map_status": "succeeded", "weather": facts},
    )
