"""The real SDK clients are used with a fake transport, so no request leaves the machine."""

import json
import logging

import anthropic
import httpx2
import openai
import pytest
from pydantic import BaseModel

from backend.core.llm.client import AnthropicLLM, LLMError, OpenAILLM, create_llm


class Answer(BaseModel):
    text: str


def anthropic_llm(handler):
    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicLLM(
        anthropic.Anthropic(api_key="test", http_client=http_client, max_retries=0), "test-model"
    )


def openai_llm(handler):
    http_client = openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return OpenAILLM(
        openai.OpenAI(api_key="test", http_client=http_client, max_retries=0), "test-model"
    )


def anthropic_reply(text, stop_reason="end_turn"):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def openai_reply(text, finish_reason="stop", refusal=None):
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": text, "refusal": refusal},
            }
        ],
    }


PROVIDERS = [(anthropic_llm, anthropic_reply), (openai_llm, openai_reply)]


def ask(llm):
    return llm.generate(system="Be exact.", prompt="Question", response_model=Answer)


@pytest.mark.parametrize(("make_llm", "reply"), PROVIDERS)
def test_provider_returns_a_validated_model_and_sends_prompt_and_schema(make_llm, reply):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=reply('{"text": "yes"}'))

    assert ask(make_llm(handler)) == Answer(text="yes")
    body = json.dumps(requests[0])
    assert requests[0]["model"] == "test-model"
    assert "Be exact." in body and "Question" in body and "json_schema" in body


@pytest.mark.parametrize(("make_llm", "reply"), PROVIDERS)
@pytest.mark.parametrize("text", ['{"text": "SECRET', '{"other": "SECRET"}'])
def test_invalid_model_output_raises_without_leaking_it(make_llm, reply, text):
    llm = make_llm(lambda request: httpx2.Response(200, json=reply(text)))
    with pytest.raises(LLMError) as caught:
        ask(llm)
    assert "SECRET" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


@pytest.mark.parametrize(("make_llm", "reply"), PROVIDERS)
def test_debug_logs_contain_no_prompt_or_answer(make_llm, reply, caplog):
    caplog.set_level(logging.DEBUG)
    for name in ("anthropic", "openai"):
        caplog.set_level(logging.DEBUG, logger=name)
    llm = make_llm(lambda request: httpx2.Response(200, json=reply('{"text": "SECRET-OUT"}')))
    llm.generate(system="SECRET-SYSTEM", prompt="SECRET-IN", response_model=Answer)
    assert "SECRET" not in caplog.text


@pytest.mark.parametrize("make_llm", [anthropic_llm, openai_llm])
def test_http_failure_raises_llm_error_with_the_status(make_llm):
    llm = make_llm(lambda request: httpx2.Response(503, json={"error": {"message": "SECRET"}}))
    with pytest.raises(LLMError, match="503") as caught:
        ask(llm)
    assert "SECRET" not in str(caught.value)


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_anthropic_output_is_discarded_unless_the_turn_ended_normally(stop_reason):
    reply = anthropic_reply('{"text": "partial"}', stop_reason)
    with pytest.raises(LLMError, match=stop_reason):
        ask(anthropic_llm(lambda request: httpx2.Response(200, json=reply)))


def test_openai_refusal_raises_llm_error():
    reply = openai_reply(None, refusal="No.")
    with pytest.raises(LLMError, match="refus"):
        ask(openai_llm(lambda request: httpx2.Response(200, json=reply)))


def test_mock_provider_needs_no_llm():
    assert create_llm("mock") is None


@pytest.mark.parametrize("provider", ["openai", "bedrock"])
def test_provider_without_a_default_model_requires_one(provider):
    with pytest.raises(ValueError, match="LLM_MODEL"):
        create_llm(provider)


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="gemini"):
        create_llm("gemini")
