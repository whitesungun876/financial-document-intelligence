"""Provider-agnostic structured LLM calls.

Errors never include model output or document text, because error messages reach the logs.
"""

import base64
import logging
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)

MAX_OUTPUT_TOKENS = 16_000
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-6"


def _is_not_request_dump(record: logging.LogRecord) -> bool:
    return record.levelno > logging.DEBUG


# At DEBUG level the SDKs log whole requests, which contain the text of the documents.
for _name in ("anthropic._base_client", "openai._base_client"):
    logging.getLogger(_name).addFilter(_is_not_request_dump)


class LLMError(RuntimeError):
    """The provider failed or returned output that must not be used."""


class StructuredLLM(Protocol):
    name: str

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        response_model: type[ModelT],
        image: bytes | None = None,  # PNG
    ) -> ModelT:
        """Return a validated ``response_model`` or raise ``LLMError``."""
        ...


class AnthropicLLM:
    """Works with both the first-party and the Amazon Bedrock client of the Anthropic SDK."""

    def __init__(self, client: Any, model: str):
        self._client = client
        self._model = model
        self.name = f"anthropic:{model}"

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        response_model: type[ModelT],
        image: bytes | None = None,
    ) -> ModelT:
        import anthropic

        content: Any = prompt
        if image is not None:
            source = {"type": "base64", "media_type": "image/png", "data": _base64(image)}
            content = [{"type": "image", "source": source}, {"type": "text", "text": prompt}]
        try:
            response = self._client.messages.parse(
                model=self._model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_format=response_model,
            )
        except (anthropic.AnthropicError, ValueError) as error:
            raise LLMError(_describe(error)) from None
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(f"The model gave no usable output ({response.stop_reason}).")
        return response.parsed_output


class OpenAILLM:
    def __init__(self, client: Any, model: str):
        self._client = client
        self._model = model
        self.name = f"openai:{model}"

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        response_model: type[ModelT],
        image: bytes | None = None,
    ) -> ModelT:
        import openai

        content: Any = prompt
        if image is not None:
            url = {"url": f"data:image/png;base64,{_base64(image)}"}
            content = [{"type": "image_url", "image_url": url}, {"type": "text", "text": prompt}]
        try:
            completion = self._client.chat.completions.parse(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                response_format=response_model,
            )
        except (openai.OpenAIError, ValueError) as error:
            raise LLMError(_describe(error)) from None
        message = completion.choices[0].message
        if message.refusal:
            raise LLMError("The model refused the request.")
        if message.parsed is None:
            raise LLMError("The model gave no usable output.")
        return message.parsed


def create_llm(provider: str, model: str | None = None) -> StructuredLLM | None:
    """Build the configured provider; ``mock`` returns None, which means offline mode."""
    if provider == "mock":
        return None
    return build_llm(provider, model or None, DEFAULT_ANTHROPIC_MODEL, settings_prefix="LLM")


def build_llm(
    provider: str,
    model: str | None,
    default_anthropic_model: str,
    settings_prefix: str,
    base_url: str | None = None,
    api_key: str | None = None,
) -> StructuredLLM:
    """Credentials come from each SDK's own environment variables or sign-in.

    ``base_url`` selects another service with an OpenAI-compatible API. It gets ``api_key``, never
    the key that is meant for OpenAI.
    """
    if provider not in ("anthropic", "bedrock", "openai"):
        raise ValueError(f"Unknown {settings_prefix}_PROVIDER: {provider}")
    if base_url and provider != "openai":
        raise ValueError(f"{settings_prefix}_BASE_URL only works with provider openai")
    if provider == "anthropic":
        import anthropic

        return AnthropicLLM(anthropic.Anthropic(), model or default_anthropic_model)
    if not model:
        raise ValueError(f"{settings_prefix}_MODEL must be set for provider {provider}")
    if provider == "bedrock":
        import anthropic

        return AnthropicLLM(anthropic.AnthropicBedrock(), model)
    import openai

    if base_url:
        client = openai.OpenAI(base_url=base_url, api_key=api_key or "not-needed")
    else:
        client = openai.OpenAI()
    return OpenAILLM(client, model)


def _base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _describe(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    detail = f"{type(error).__name__}, status {status}" if status else type(error).__name__
    return f"The LLM request failed ({detail})."
