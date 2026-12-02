"""The Claude client behind LLMClient, with a fake SDK object: no network, no key."""

from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from app.config import Settings
from app.rag.anthropic_client import AnthropicClient
from app.rag.llm import LLMProviderError, LLMRateLimited, LLMRequest, LLMTimeout
from app.rag.openai_client import build_llm_client

REQUEST = LLMRequest(system="sys", user="question", max_output_tokens=300, timeout_seconds=7.0)
KEY = "sk-ant-test-secret"


class FakeSDK:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls, self.timeout = result, error, [], None
        self.messages = self

    def with_options(self, timeout):
        self.timeout = timeout
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def message(text="{}", stop="end_turn", usage=(10, 5, 0, 0)):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop,
        usage=SimpleNamespace(
            input_tokens=usage[0], output_tokens=usage[1],
            cache_creation_input_tokens=usage[2], cache_read_input_tokens=usage[3],
        ),
    )  # fmt: skip


def client(sdk):
    return AnthropicClient(KEY, "claude-haiku-5-5", sdk_client=sdk)


def test_success_returns_text_and_provider_usage():
    sdk = FakeSDK(message('{"a":1}', usage=(10, 5, 2, 3)))
    out = client(sdk).generate(REQUEST)
    assert out.text == '{"a":1}' and out.model == "claude-haiku-5-5"
    assert (out.usage.input_tokens, out.usage.output_tokens) == (15, 5)
    sent = sdk.calls[0]
    assert sent["system"] == "sys" and sent["max_tokens"] == 300
    assert sent["messages"] == [{"role": "user", "content": "question"}]
    assert sent["thinking"] == {"type": "disabled"} and "temperature" not in sent
    assert sdk.timeout == 7.0
    assert client(sdk).provider == "anthropic"


def _status_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request, json={"error": {"message": KEY}})
    return cls("secret provider text " + KEY, response=response, body=None)


def test_failures_become_fixed_codes_and_leak_nothing():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    cases = [
        (anthropic.APITimeoutError(request=request), LLMTimeout),
        (_status_error(anthropic.RateLimitError, 429), LLMRateLimited),
        (_status_error(anthropic.InternalServerError, 500), LLMProviderError),
        (RuntimeError("boom " + KEY), LLMProviderError),
    ]
    for error, expected in cases:
        with pytest.raises(expected) as caught:
            client(FakeSDK(error=error)).generate(REQUEST)
        assert KEY not in str(caught.value) and "secret provider text" not in str(caught.value)
        assert caught.value.__cause__ is None


def test_a_refusal_is_a_provider_error_not_an_answer():
    with pytest.raises(LLMProviderError):
        client(FakeSDK(message("", stop="refusal"))).generate(REQUEST)


def test_malformed_usage_is_a_provider_error():
    broken = message()
    broken.usage = SimpleNamespace()
    with pytest.raises(LLMProviderError):
        client(FakeSDK(broken)).generate(REQUEST)


def test_settings_accept_anthropic_without_a_base_url_and_build_the_client():
    base = {"rag_enabled": True, "llm_api_key": KEY, "llm_model": "claude-haiku-5-5"}
    assert Settings(**base).rag_configured is False  # openai-compatible still needs a URL
    settings = Settings(**base, llm_provider="anthropic")
    assert settings.rag_configured is True
    built = build_llm_client(settings)
    assert isinstance(built, AnthropicClient) and built.model == "claude-haiku-5-5"
    assert KEY not in repr(settings)


def test_not_configured_builds_nothing():
    assert build_llm_client(Settings(llm_provider="anthropic")) is None


def test_mock_provider_needs_no_key_and_is_refused_in_production():
    from app.rag.fake import ExtractiveFakeLLM
    from pydantic import ValidationError

    on = Settings(rag_enabled=True, llm_provider="mock")
    assert on.rag_configured is True and isinstance(build_llm_client(on), ExtractiveFakeLLM)
    assert Settings(llm_provider="mock").rag_configured is False  # still needs RAG_ENABLED
    with pytest.raises(ValidationError, match="mock"):
        Settings(
            environment="production", llm_provider="mock",
            database_url="postgresql+psycopg://u:longenoughsecret1234567890abcdef@h/db",
            cursor_secret="x" * 40, admin_api_key="y" * 40,
            cors_allowed_origins=["https://app.example"], active_index_path="/x",
        )  # fmt: skip
