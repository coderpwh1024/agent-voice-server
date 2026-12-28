"""Exercise LangChain's actual tool schema and parser with a synthetic HTTP transport."""

import json

import httpx
import pytest
from langchain_openai import ChatOpenAI

from evaluations.evaluators import run_llm_judge
from evaluations.schemas import EvalDatasetItem


@pytest.mark.asyncio
@pytest.mark.parametrize("grade", [0.75, 1.1])
async def test_text_judge_uses_a_function_call_without_republishing_its_rationale(grade):
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        verdict = {
            "faithfulness": grade,
            "relevance": 1,
            "voice_naturalness": 1,
            "instruction_following": 0.5,
            "rationale": "private synthetic quote",
        }
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "LLMJudgeVerdict", "arguments": json.dumps(verdict)},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(
            200,
            json={
                "id": "synthetic",
                "object": "chat.completion",
                "model": "deepseek-v4-pro",
                "created": 1,
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
            },
        )

    item = EvalDatasetItem(
        id="synthetic",
        suite="agent",
        kind="positive",
        category="sample",
        title="测试",
        input={"message": "请回答二加二"},
        expected_output={"answer": "四"},
    )
    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport, trust_env=False) as client:
        async with httpx.AsyncClient(transport=transport, trust_env=False) as async_client:
            model = ChatOpenAI(
                model="deepseek-v4-pro",
                base_url="https://offline.invalid/v1",
                api_key="synthetic",
                http_client=client,
                http_async_client=async_client,
                use_responses_api=False,
                max_retries=0,
                extra_body={"enable_thinking": False},
            )
            scores = await run_llm_judge(model, item=item, output={"response_text": "四"})
    assert len(requests) == 1
    request = requests[0]
    assert request["tools"][0]["function"]["name"] == "LLMJudgeVerdict"
    assert request["tool_choice"]["function"]["name"] == "LLMJudgeVerdict"
    assert request["enable_thinking"] is False and "response_format" not in request
    if grade > 1:
        assert scores == []
    else:
        assert {s.name: s.value for s in scores} == {
            "judge_faithfulness": grade,
            "judge_relevance": 1,
            "judge_voice_naturalness": 1,
            "judge_instruction_following": 0.5,
        }
        assert "private" not in str(scores)
