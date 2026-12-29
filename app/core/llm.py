import re
from functools import cache, lru_cache, partial

import httpx
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrock
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_vertexai import ChatVertexAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from pydantic import SecretStr

from app.core.gateway_config import GatewayPurpose
from app.core.gateway_transport import gateway_http_clients
from app.core.judge_config import JUDGE_TIMEOUT_SECONDS, ONLINE_JUDGE_MODELS
from app.core.settings import settings
from app.schemas.llm import (
    AllModelEnum,
    AnthropicModelName,
    AWSModelName,
    AzureOpenAIModelName,
    DeepseekModelName,
    FakeModelName,
    GoogleModelName,
    GroqModelName,
    OllamaModelName,
    OpenAICompatibleName,
    OpenAIModelName,
    OpenRouterModelName,
    VertexAIModelName,
)

_MODEL_TABLE: dict[str, str] = (
    {m.value: m.value for m in OpenAIModelName}
    | {m.value: m.value for m in OpenAICompatibleName}
    | {m.value: m.value for m in AzureOpenAIModelName}
    | {m.value: m.value for m in DeepseekModelName}
    | {m.value: m.value for m in AnthropicModelName}
    | {m.value: m.value for m in GoogleModelName}
    | {m.value: m.value for m in VertexAIModelName}
    | {m.value: m.value for m in GroqModelName}
    | {m.value: m.value for m in AWSModelName}
    | {m.value: m.value for m in OllamaModelName}
    | {m.value: m.value for m in OpenRouterModelName}
    | {m.value: m.value for m in FakeModelName}
)


class FakeToolModel(FakeListChatModel):
    def __init__(self, responses: list[str]):
        super().__init__(responses=responses)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


type ModelT = (
    AzureChatOpenAI
    | ChatOpenAI
    | ChatAnthropic
    | ChatGoogleGenerativeAI
    | ChatVertexAI
    | ChatGroq
    | ChatBedrock
    | ChatOllama
    | FakeToolModel
)


def get_model(
    model_name: AllModelEnum | str,
    /,
    *,
    enable_thinking: bool | None = None,
    purpose: GatewayPurpose = "chat",
) -> ModelT:
    return _select_model(True, model_name, enable_thinking=enable_thinking, purpose=purpose)


def _select_model(
    cached: bool,
    model_name: AllModelEnum | str,
    /,
    *,
    enable_thinking: bool | None = None,
    purpose: GatewayPurpose = "chat",
) -> ModelT:
    if purpose in ("eval_judge", "eval_target", "eval_vision"):
        # Authorize before looking in the cache. In particular, a DeepSeek judge must
        # never fall through to the direct DeepSeek client or a gateway fallback.
        name = str(model_name)
        if purpose == "eval_judge":
            if name not in ONLINE_JUDGE_MODELS or name != settings.ONLINE_JUDGE_MODEL:
                raise ValueError("Text evaluation requires the active Nacos Bailian judge")
        elif not settings.is_dashscope_model(name):
            raise ValueError("Live evaluation requires a configured Bailian model")
        base = settings.DASHSCOPE_BASE_URL.removesuffix("/")
        if (
            not re.fullmatch(
                r"https://(?:dashscope|[a-z0-9-]+\.cn-beijing\.maas)\.aliyuncs\.com/compatible-mode/v1",
                base,
            )
            or not settings.DASHSCOPE_API_KEY
        ):
            raise ValueError("Live evaluation requires mainland Bailian in Beijing")
        builder = _evaluation_model if cached else _evaluation_model.__wrapped__
        return builder(name, base, settings.DASHSCOPE_API_KEY, purpose, enable_thinking)
    # Resolve the live policy before every cache lookup, including approval revocations.
    gateway = settings.LLM_GATEWAY
    policy = gateway.routes.get(purpose) if gateway.enabled else None
    build = _gateway_model if cached else _gateway_model.__wrapped__
    if policy is None:
        fallback = settings.DASHSCOPE_FALLBACK_MODEL
        if (
            purpose in ("chat", "ws_text", "ws_asr")
            and fallback
            and fallback != model_name
            and settings.is_dashscope_model(model_name)
            and settings.is_dashscope_model(fallback)
            and settings.DASHSCOPE_API_KEY
        ):
            return build(
                base_url=settings.DASHSCOPE_BASE_URL,
                purpose=purpose,
                public_model=str(model_name),
                alias=str(model_name),
                api_key=settings.DASHSCOPE_API_KEY,
                fallback_alias=fallback,
                enable_thinking=enable_thinking,
                direct=True,
            )
        direct = _direct_model if cached else _direct_model.__wrapped__
        return direct(model_name, enable_thinking=enable_thinking)
    route = policy.resolve(str(model_name))
    if route is None or not route.allow_sensitive:
        raise ValueError("Gateway route is not approved for this model and purpose")

    dashscope = settings.is_dashscope_model(model_name)
    if route.provider == "dashscope" and not dashscope:
        raise ValueError("Gateway route requires a configured DashScope model")
    if route.provider == "openai-compatible":
        if enable_thinking or (
            dashscope
            and purpose in ("chat", "ws_text", "ws_asr", "eval_target")
            and (settings.DASHSCOPE_ENABLE_SEARCH or settings.DASHSCOPE_EXPLICIT_CACHE_ENABLED)
        ):
            raise ValueError("Gateway route does not support the requested DashScope features")
        enable_thinking = None
    return build(
        base_url=gateway.base_url,
        purpose=purpose,
        public_model=route.model,
        alias=route.alias,
        api_key=route.api_key,
        fallback_alias=route.fallback_alias,
        enable_thinking=enable_thinking,
    )


@lru_cache(maxsize=16)
def _evaluation_model(
    name: str, base: str, key: SecretStr, purpose: GatewayPurpose, thinking: bool | None
) -> ChatOpenAI:
    judge = purpose == "eval_judge"
    # The compatibility protocol is OpenAI-shaped. Both transports stay on Bailian.
    sync_client: httpx.Client | None = None
    try:
        sync_client = httpx.Client(trust_env=False, follow_redirects=False)
        return ChatOpenAI(
            model=name,
            base_url=base,
            api_key=key,
            openai_proxy=None,
            http_client=sync_client,
            http_async_client=httpx.AsyncClient(trust_env=False, follow_redirects=False),
            timeout=JUDGE_TIMEOUT_SECONDS if judge else 120,
            max_retries=0,
            use_responses_api=False,
            streaming=not judge,
            stream_usage=not judge,
            max_completion_tokens=4096 if judge else None,
            temperature=0 if judge else None,
            extra_body={"enable_thinking": False if judge else thinking}
            if judge or thinking is not None
            else None,
        )
    except Exception:
        if sync_client is not None:
            sync_client.close()
    raise ValueError("Could not initialize the Bailian evaluation client")


@lru_cache(maxsize=32)
def _gateway_model(
    *,
    base_url: str,
    purpose: GatewayPurpose,
    public_model: str,
    alias: str,
    api_key: SecretStr,
    fallback_alias: str | None,
    enable_thinking: bool | None,
    direct: bool = False,
) -> ChatOpenAI:
    sync_client: httpx.Client | None = None
    try:
        sync_client, async_client = gateway_http_clients(fallback_alias, public_model=public_model)
        # Reserve time for one alternate within the same model-stage deadline without cutting off slow first tokens.
        read = (
            settings.CHAT_MODEL_TIMEOUT_SECONDS * 0.6
            if fallback_alias and purpose in ("chat", "ws_text", "ws_asr")
            else 120
        )
        return ChatOpenAI(
            model=alias,
            base_url=base_url,
            api_key=api_key,
            openai_proxy=None,
            http_client=sync_client,
            http_async_client=async_client,
            timeout=httpx.Timeout(connect=min(5, read), read=read, write=15, pool=5),
            max_retries=0,
            use_responses_api=False,
            streaming=True,
            stream_usage=True,
            metadata=None if direct else {"gateway_purpose": purpose},
            extra_body={"enable_thinking": enable_thinking}
            if enable_thinking is not None
            else None,
        )
    except Exception:
        # Client validation errors can include the supplied credentials.
        if sync_client is not None:
            sync_client.close()
    raise ValueError("Could not initialize the model gateway client")


@cache
def _direct_model(
    model_name: AllModelEnum | str, /, *, enable_thinking: bool | None = None
) -> ModelT:

    # NOTE: models with streaming=True will send tokens as they are generated
    # if the /stream endpoint is called with stream_tokens=True (the default)
    if settings.is_dashscope_model(model_name):
        if not settings.DASHSCOPE_API_KEY:
            raise ValueError("Alibaba Bailian API key must be configured")

        return ChatOpenAI(
            model=str(model_name),
            streaming=True,
            stream_usage=True,
            base_url=settings.DASHSCOPE_BASE_URL,
            api_key=settings.DASHSCOPE_API_KEY,
            extra_body={"enable_thinking": enable_thinking}
            if enable_thinking is not None
            else None,
        )

    api_model_name = _MODEL_TABLE.get(model_name)
    if not api_model_name:
        raise ValueError(f"Unsupported model: {model_name}")
    if model_name in OpenAIModelName:
        return ChatOpenAI(model=api_model_name, streaming=True)
    if model_name in OpenAICompatibleName:
        if not settings.COMPATIBLE_BASE_URL or not settings.COMPATIBLE_MODEL:
            raise ValueError("OpenAICompatible base url and endpoint must be configured")

        return ChatOpenAI(
            model=settings.COMPATIBLE_MODEL,
            temperature=0.5,
            streaming=True,
            openai_api_base=settings.COMPATIBLE_BASE_URL,
            openai_api_key=settings.COMPATIBLE_API_KEY,
        )
    if model_name in AzureOpenAIModelName:
        if not settings.AZURE_OPENAI_API_KEY or not settings.AZURE_OPENAI_ENDPOINT:
            raise ValueError("Azure OpenAI API key and endpoint must be configured")

        # GPT-5 generation is reasoning-based and rejects temperature (400); omit it.
        return AzureChatOpenAI(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            deployment_name=api_model_name,
            api_version=settings.AZURE_OPENAI_API_VERSION,
            streaming=True,
            timeout=60,
            max_retries=3,
        )
    if model_name in DeepseekModelName:
        return ChatOpenAI(
            model=api_model_name,
            temperature=0.5,
            streaming=True,
            openai_api_base="https://api.deepseek.com",
            openai_api_key=settings.DEEPSEEK_API_KEY,
        )
    if model_name in AnthropicModelName:
        if model_name == AnthropicModelName.SONNET_5:
            # Claude Sonnet 5 rejects non-default sampling parameters (temperature,
            # top_p, top_k) with a 400 error -- adaptive thinking is on by default
            # instead. See https://docs.anthropic.com/en/docs/about-claude/models
            return ChatAnthropic(model_name=api_model_name, streaming=True)
        return ChatAnthropic(model_name=api_model_name, temperature=0.5, streaming=True)
    if model_name in GoogleModelName:
        return ChatGoogleGenerativeAI(model=api_model_name, temperature=0.5, streaming=True)
    if model_name in VertexAIModelName:
        return ChatVertexAI(model=api_model_name, temperature=0.5, streaming=True)
    if model_name in GroqModelName:
        if model_name == GroqModelName.GPT_OSS_SAFEGUARD_20B:
            return ChatGroq(model=api_model_name, temperature=0.0)  # type: ignore[call-arg]
        return ChatGroq(model=api_model_name, temperature=0.5)  # type: ignore[call-arg]
    if model_name in AWSModelName:
        if model_name == AWSModelName.BEDROCK_SONNET:
            # Sonnet 5 rejects non-default sampling params (400); omit temperature.
            return ChatBedrock(model=api_model_name)
        return ChatBedrock(model=api_model_name, temperature=0.5)
    if model_name in OllamaModelName:
        if not settings.OLLAMA_MODEL:
            raise ValueError("Ollama model must be configured")
        if settings.OLLAMA_BASE_URL:
            chat_ollama = ChatOllama(
                model=settings.OLLAMA_MODEL, temperature=0.5, base_url=settings.OLLAMA_BASE_URL
            )
        else:
            chat_ollama = ChatOllama(model=settings.OLLAMA_MODEL, temperature=0.5)
        return chat_ollama
    if model_name in OpenRouterModelName:
        # Without an explicit key the openai SDK falls back to OPENAI_API_KEY,
        # which would send that key to openrouter.ai.
        if not settings.OPENROUTER_API_KEY:
            raise ValueError("OpenRouter API key must be configured")

        return ChatOpenAI(
            model=api_model_name,
            temperature=0.5,
            streaming=True,
            base_url="https://openrouter.ai/api/v1/",
            api_key=settings.OPENROUTER_API_KEY,
        )
    if model_name in FakeModelName:
        return FakeToolModel(responses=["This is a test response from the fake model."])

    raise ValueError(f"Unsupported model: {model_name}")


def clear_gateway_model_cache() -> None:
    _gateway_model.cache_clear()


def clear_model_cache() -> None:
    _evaluation_model.cache_clear()
    clear_gateway_model_cache()
    _direct_model.cache_clear()


# The original uncached hook still enforces the same authorization and routing.
setattr(get_model, "cache_clear", clear_model_cache)
setattr(get_model, "__wrapped__", partial(_select_model, False))
