"""Short spoken summaries of verified weather facts, separate from the action reply."""

from datetime import date
from typing import Any

_MONTHS_EN = (
    "January February March April May June July August September October November December".split()
)
_MONTHS_ES = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()

_NOTICES = {
    "zh": {
        "unavailable": "暂时查不到可靠的天气预报。",
        "condition_unmet": "预报不符合你设置的条件，未执行后续操作。",
        "blocked": "无法核实所需信息，未执行后续操作。",
    },
    "en": {
        "unavailable": "I couldn't get a verified forecast.",
        "condition_unmet": "The forecast did not meet your condition. No action was taken.",
        "blocked": "I couldn't verify the required information. No action was taken.",
    },
    "ja": {
        "unavailable": "天気予報を確認できませんでした。",
        "condition_unmet": "予報がご指定の条件に合わないため、次の操作は行いませんでした。",
        "blocked": "必要な情報を確認できなかったため、次の操作は行いませんでした。",
    },
    "ko": {
        "unavailable": "일기 예보를 확인할 수 없었습니다.",
        "condition_unmet": "예보가 요청하신 조건과 달라 다음 작업을 진행하지 않았습니다.",
        "blocked": "필요한 정보를 확인할 수 없어 다음 작업을 진행하지 않았습니다.",
    },
    "es": {
        "unavailable": "No pude verificar el pronóstico.",
        "condition_unmet": "El pronóstico no cumple tu condición. No realicé la acción.",
        "blocked": "No pude verificar la información necesaria. No realicé la acción.",
    },
}


def _locale(language: str) -> str:
    tag = language.lower().replace("_", "-").partition("-")[0]
    return tag if tag in _NOTICES else "en"


def condition_notice(reason: str, language: str) -> str:
    return _NOTICES[_locale(language)][reason]


def weather_summary(data: dict[str, Any], language: str) -> str:
    """Render a successful weather_message result without inferring missing periods."""
    lang = _locale(language)
    when = date.fromisoformat(data["date"])
    city = data["city"]
    rain = data.get("rain")
    if not isinstance(rain, bool):
        rain = None
    day, night = data.get("day_temp"), data.get("night_temp")
    if lang == "zh":
        parts = [f"{city}{when.month}月{when.day}日"]
        for label, condition, temp in (
            ("白天", data.get("day_weather"), day),
            ("夜间", data.get("night_weather"), night),
        ):
            details = [condition] if condition else []
            if type(temp) is int:
                details.append(f"{temp}度")
            if details:
                parts.append(label + "，".join(details))
        if rain is None:
            parts.append("暂时无法确认是否有雨")
        return "，".join(parts) + "。"

    if lang == "ja":
        outlook = {
            True: "雨の予報です",
            False: "雨の予報はありません",
            None: "雨が降るかは不明です",
        }
        forecast = f"{when.month}月{when.day}日の{city}は、{outlook[rain]}。"
        temperatures = [
            f"{label}は{t}度" for label, t in (("日中", day), ("夜", night)) if type(t) is int
        ]
        return forecast + ("、".join(temperatures) + "です。" if temperatures else "")
    if lang == "ko":
        outlook = {
            True: "비가 예상됩니다",
            False: "비 예보는 없습니다",
            None: "비가 올지는 아직 알 수 없습니다",
        }
        forecast = f"{when.month}월 {when.day}일 {city}의 예보입니다. {outlook[rain]}."
        temperatures = [
            f"{label} 기온은 {t}도" for label, t in (("낮", day), ("밤", night)) if type(t) is int
        ]
        return forecast + (" " + ", ".join(temperatures) + "입니다." if temperatures else "")
    if lang == "es":
        outlook = {
            True: "se espera lluvia",
            False: "no se espera lluvia",
            None: "no se sabe si lloverá",
        }
        forecast = f"El {when.day} de {_MONTHS_ES[when.month - 1]} en {city} {outlook[rain]}."
        temperatures = [
            f"{t} °C {label}"
            for label, t in (("de día", day), ("de noche", night))
            if type(t) is int
        ]
        return forecast + (" " + " y ".join(temperatures) + "." if temperatures else "")
    outlook = {
        True: "rain is forecast",
        False: "no rain is forecast",
        None: "it's unclear whether it will rain",
    }
    forecast = f"In {city} on {_MONTHS_EN[when.month - 1]} {when.day}, {outlook[rain]}."
    temperatures = [
        f"{t}°C {label}"
        for label, t in (("during the day", day), ("at night", night))
        if type(t) is int
    ]
    return forecast + (" " + " and ".join(temperatures) + "." if temperatures else "")
