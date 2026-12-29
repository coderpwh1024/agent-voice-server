"""Fixed, non-authorizing speech for connection events outside the model reply."""

import re

_PROMPTS = {
    "zh": {
        "greeting": "我在，小美随时为你服务。",
        "filler": "好的，正在处理。",
        "image": "图片",
        "video": "视频",
        "SUCCEEDED": "你的 {id} 号{kind}已生成。",
        "FAILED": "你的 {id} 号{kind}生成失败。",
        "CANCELED": "你的 {id} 号{kind}已取消。",
        "SUBMISSION_UNKNOWN": "你的 {id} 号{kind}提交结果待核实，请勿重复提交。",
        "UNKNOWN": "你的 {id} 号{kind}状态暂时无法确认。",
    },
    "en": {
        "greeting": "I'm here.",
        "filler": "One moment!",
        "image": "image",
        "video": "video",
        "SUCCEEDED": "Your {kind} number {id} is ready.",
        "FAILED": "Generation failed for {kind} number {id}.",
        "CANCELED": "Your {kind} number {id} was cancelled.",
        "SUBMISSION_UNKNOWN": "Submission of {kind} number {id} is unconfirmed. Please don't retry.",
        "UNKNOWN": "The status of {kind} number {id} is unavailable.",
    },
    "ja": {
        "greeting": "はい、どうぞ。",
        "filler": "少々お待ちください。",
        "image": "画像",
        "video": "動画",
        "SUCCEEDED": "{id}番の{kind}ができました。",
        "FAILED": "{id}番の{kind}の生成に失敗しました。",
        "CANCELED": "{id}番の{kind}はキャンセルされました。",
        "SUBMISSION_UNKNOWN": "{id}番の{kind}の受付状況を確認できません。再送はお控えください。",
        "UNKNOWN": "{id}番の{kind}の状態を確認できません。",
    },
    "ko": {
        "greeting": "네, 말씀하세요.",
        "filler": "잠시만요!",
        "image": "이미지",
        "video": "동영상",
        "SUCCEEDED": "{id}번 {kind} 생성이 완료됐어요.",
        "FAILED": "{id}번 {kind} 생성에 실패했어요.",
        "CANCELED": "{id}번 {kind} 생성이 취소됐어요.",
        "SUBMISSION_UNKNOWN": "{id}번 {kind} 접수 여부를 확인할 수 없어요. 다시 제출하지 마세요.",
        "UNKNOWN": "{id}번 {kind} 상태를 확인할 수 없어요.",
    },
    "es": {
        "greeting": "Te escucho.",
        "filler": "¡Un momento!",
        "image": "la imagen",
        "video": "el vídeo",
        "SUCCEEDED": "Ya puedes ver {kind} número {id}.",
        "FAILED": "No se pudo generar {kind} número {id}.",
        "CANCELED": "Se canceló {kind} número {id}.",
        "SUBMISSION_UNKNOWN": "No se confirmó la solicitud para {kind} número {id}. No la repitas.",
        "UNKNOWN": "Se desconoce el estado de {kind} número {id}.",
    },
}


def voice_prompts(language: str, text: str = "") -> dict[str, str]:
    """Only select local notices. Never use script hints for routing or authorization."""
    if language == "auto":
        if re.search("[ぁ-ヿ]", text):
            language = "ja"
        elif re.search("[가-힣]", text):
            language = "ko"
        elif "¿" in text or "¡" in text:
            language = "es"
        else:
            letters = [c for c in text if c.isalpha()]
            language = "en" if sum(c.isascii() for c in letters) > len(letters) / 2 else "zh"
    return _PROMPTS[language]
