"""No gateway, overseas models, redirects or application model as judge, even from cache."""

import pytest
from pydantic import SecretStr

from app.core import llm
from app.core.judge_config import JUDGE_TIMEOUT_SECONDS, OnlineJudgePolicy
from app.core.settings import settings
from evaluations.langfuse_runner import eval_model_name


@pytest.fixture
def bailian(monkeypatch):
    llm.clear_model_cache()
    monkeypatch.setattr(settings, "DASHSCOPE_API_KEY", SecretStr("dummy"))
    monkeypatch.setattr(
        settings, "_online_judge_policy", OnlineJudgePolicy(model="deepseek-v4-pro")
    )
    yield
    llm.clear_model_cache()


@pytest.mark.parametrize("host", ["dashscope.aliyuncs.com", "ws-test.cn-beijing.maas.aliyuncs.com"])
def test_bailian_only_cache_rechecks_revocation(monkeypatch, bailian, host):
    base = f"https://{host}/compatible-mode/v1"
    monkeypatch.setattr(settings, "DASHSCOPE_BASE_URL", base)
    judge = llm.get_model("deepseek-v4-pro", purpose="eval_judge")
    assert judge.openai_api_base == base
    assert not judge.streaming and judge.max_retries == 0
    assert judge.request_timeout == JUDGE_TIMEOUT_SECONDS
    assert judge.extra_body == {"enable_thinking": False}
    assert not judge.http_client.follow_redirects and not judge.http_async_client.follow_redirects
    monkeypatch.setattr(settings, "_online_judge_policy", None)
    with pytest.raises(ValueError, match="Nacos"):
        llm.get_model("deepseek-v4-pro", purpose="eval_judge")
    with pytest.raises(ValueError, match="Nacos"):
        eval_model_name("eval_judge", None, "qwen")


@pytest.mark.parametrize(
    "address",
    [
        "https://api.deepseek.com",
        "https://api.openai.com/v1",
        "https://dashscope.aliyuncs.com.evil.invalid/compatible-mode/v1",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "http://dashscope.aliyuncs.com/compatible-mode/v1",
    ],
)
def test_no_direct_or_non_mainland_route(monkeypatch, bailian, address):
    monkeypatch.setattr(settings, "DASHSCOPE_BASE_URL", address)
    with pytest.raises(ValueError, match="Bailian"):
        llm.get_model("deepseek-v4-pro", purpose="eval_judge")


@pytest.mark.parametrize(
    "name", ["qwen", "gpt", "gemini", "deepseek-v4.1-flash", "deepseek-v4-flash"]
)
def test_no_manual_judge_override_or_executor_fallback(bailian, name):
    with pytest.raises(ValueError, match="Nacos"):
        eval_model_name("eval_judge", name, None)
    with pytest.raises(ValueError, match="Nacos"):
        llm.get_model(name, purpose="eval_judge")
