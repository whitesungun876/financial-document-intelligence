"""The real SDK clients are used with a fake transport, so no request leaves the machine."""

import base64
import json
from functools import partial

import httpx2
import openai
import pytest
from test_llm_client import PROVIDERS, openai_reply

from backend.core.llm.client import LLMError
from backend.core.llm.vision import (
    LLMVision,
    MockVision,
    VisionLine,
    VisionPage,
    create_vision,
    image_key,
)

IMAGE = b"\x89PNG fake image"
PAGE = VisionPage(lines=[VisionLine(text="IBAN", confidence=0.9)])


def test_mock_vision_returns_the_transcript_of_a_known_image_only():
    vision = MockVision({image_key(IMAGE): PAGE})
    assert vision.read_page(IMAGE) == PAGE
    assert vision.read_page(IMAGE + b"!") == VisionPage(lines=[])
    assert MockVision().read_page(IMAGE) == VisionPage(lines=[])


@pytest.mark.parametrize(("make_llm", "reply"), PROVIDERS)
def test_provider_receives_the_page_image_and_returns_lines(make_llm, reply):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=reply(PAGE.model_dump_json()))

    vision = LLMVision(make_llm(handler))
    assert vision.read_page(IMAGE) == PAGE
    assert "test-model" in vision.name
    body = json.dumps(requests[0])
    assert base64.b64encode(IMAGE).decode() in body
    assert "image/png" in body


@pytest.mark.parametrize(("make_llm", "reply"), PROVIDERS)
def test_unusable_vision_output_raises_without_leaking_it(make_llm, reply):
    vision = LLMVision(make_llm(lambda _: httpx2.Response(200, json=reply('{"lines": "SECRET"}'))))
    with pytest.raises(LLMError) as caught:
        vision.read_page(IMAGE)
    assert "SECRET" not in str(caught.value)


def test_mock_is_an_explicit_provider():
    assert isinstance(create_vision("mock"), MockVision)


@pytest.mark.parametrize("provider", ["openai", "bedrock"])
def test_provider_without_a_default_model_requires_one(provider):
    with pytest.raises(ValueError, match="VISION_MODEL"):
        create_vision(provider)


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="VISION_PROVIDER"):
        create_vision("crystal-ball")


def test_other_endpoints_never_receive_the_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers["authorization"]))
        return httpx2.Response(200, json=openai_reply(PAGE.model_dump_json()))

    http_client = openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(openai, "OpenAI", partial(openai.OpenAI, http_client=http_client))
    for key in (None, "own-key"):
        create_vision("openai", "qwen2.5-vl", "http://localhost:9/v1", key).read_page(IMAGE)
    assert all(url.startswith("http://localhost:9/v1/") for url, _ in seen)
    assert seen[1][1] == "Bearer own-key"
    assert "openai-secret" not in str(seen)


def test_base_url_is_refused_where_it_would_be_ignored():
    with pytest.raises(ValueError, match="VISION_BASE_URL"):
        create_vision("anthropic", base_url="http://localhost:9/v1")
