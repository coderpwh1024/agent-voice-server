"""Filter dialogue for background reflection and on-demand chat record recall."""

import re

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.services.messages import convert_message_content_to_string

_PRIVATE_INPUT = re.compile(
    r"(?:这句|这条|这段|本轮|这次|这些).{0,8}(?:别记|不要记|不保存)|临时(?:聊|使用)|"
    r"(?:不要|(?<![分特识区])别|请勿|不用)(?:再|帮我)?(?:记(?!错|得)|保存|存储)|"
    r"(?<![a-z])(?:don['’]t|do\s+not|never)\s+(?:remember|save|store|record|memorize)\b|"
    r"(?:^|[.!?,;]|\bplease)\s*forget\s+(?:this|that|it)\b|"
    r"(?:覚え|記憶し|記録し|保存し)ないで|忘れてください",
    re.IGNORECASE,
)
_CREDENTIAL = re.compile(
    r"Bearer\s+\S+|sk-[a-zA-Z0-9_-]{12,}|-----BEGIN .*PRIVATE KEY-----|"
    r"(?:密码|验证码|密钥|令牌|パスワード|認証コード|暗証番号|"
    r"password|passcode|api[_ -]?key|verification\s+code|\botp)"
    r"\s*(?:[:：=是为は]|is\b)\s*\S+",
    re.IGNORECASE,
)


def is_private(text: str) -> bool:
    return bool(_PRIVATE_INPUT.search(text) or _CREDENTIAL.search(text))


def memory_dialogue(messages: list[BaseMessage]) -> dict[int, str]:
    """Preserve source indices and exclude replies with a private or missing user turn."""
    visible = {}
    include_reply = False
    for index, message in enumerate(messages):
        if not isinstance(message, (HumanMessage, AIMessage)):
            continue
        text = convert_message_content_to_string(message.content).strip()
        allowed = bool(text) and not is_private(text)
        if isinstance(message, HumanMessage):
            include_reply = allowed
        if include_reply and allowed:
            visible[index] = text
    return visible
