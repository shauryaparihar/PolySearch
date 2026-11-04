"""Claude behind the ``LLMClient`` protocol, through the official Anthropic SDK.

Same guarantees as the other client: a failure becomes a fixed ``LLMError`` code, provider text
and the key never leave this module, and nothing here is retried (the answer pipeline owns
retries and the token budget, so the SDK's own retries are switched off).
"""

from __future__ import annotations

from app.rag.llm import (
    LLMError,
    LLMProviderError,
    LLMRateLimited,
    LLMRequest,
    LLMResponse,
    LLMTimeout,
    LLMUsage,
)

PROVIDER = "anthropic"


class AnthropicClient:
    provider = PROVIDER

    def __init__(self, api_key: str, model: str, *, sdk_client=None):
        import anthropic  # imported lazily: search must work without the package

        self._anthropic = anthropic
        self.model = model
        self._client = sdk_client or anthropic.Anthropic(api_key=api_key, max_retries=0)

    def generate(self, request: LLMRequest) -> LLMResponse:
        anthropic = self._anthropic
        try:
            message = self._client.with_options(timeout=request.timeout_seconds).messages.create(
                model=self.model,
                max_tokens=request.max_output_tokens,
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
                # Short, schema-bound answers: no reasoning tokens eating the output cap.
                thinking={"type": "disabled"},
                output_config={"effort": "low"},
            )
        except anthropic.APITimeoutError:
            raise LLMTimeout from None
        except anthropic.RateLimitError:
            raise LLMRateLimited from None
        except Exception:  # noqa: BLE001  every other failure becomes one fixed code
            raise LLMProviderError from None
        if message.stop_reason == "refusal":
            raise LLMProviderError
        try:
            text = "".join(b.text for b in message.content if b.type == "text")
            usage = LLMUsage(
                int(message.usage.input_tokens)
                + int(getattr(message.usage, "cache_creation_input_tokens", 0) or 0)
                + int(getattr(message.usage, "cache_read_input_tokens", 0) or 0),
                int(message.usage.output_tokens),
            )
        except (AttributeError, TypeError, ValueError):
            raise LLMProviderError from None
        return LLMResponse(text=text, usage=usage, model=self.model)


__all__ = ["AnthropicClient", "LLMError"]
