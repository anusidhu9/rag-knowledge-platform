"""LLM client tests against a mock HTTP server (no network, no API key)."""

import json

import httpx
import pytest

from rag_platform.config import Settings
from rag_platform.generation import (
    LLMConfigError,
    LLMError,
    LLMRateLimitError,
    OpenAICompatibleLLM,
    build_llm,
)


def ok_completion(text="Answer [1]."):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def make_llm(handler, **kwargs):
    sleeps = []
    llm = OpenAICompatibleLLM(
        "groq",
        "https://api.example.com/v1",
        "test-model",
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        **kwargs,
    )
    return llm, sleeps


def test_chat_sends_openai_format_and_returns_text():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return ok_completion("  The answer [1].  ")

    llm, _ = make_llm(handler)
    messages = [{"role": "user", "content": "hi"}]
    assert llm.chat(messages, temperature=0.2, max_tokens=50) == "The answer [1]."
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-key"
    assert seen["body"] == {
        "model": "test-model",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 50,
    }


def test_rate_limit_is_retried_then_succeeds():
    responses = iter(
        [httpx.Response(429, headers={"retry-after": "3"}), ok_completion("Recovered [1].")]
    )
    llm, sleeps = make_llm(lambda request: next(responses))
    assert llm.chat([{"role": "user", "content": "q"}]) == "Recovered [1]."
    assert sleeps == [3.0]  # honoured the server's Retry-After


def test_rate_limit_gives_up_with_clear_error():
    llm, sleeps = make_llm(
        lambda r: httpx.Response(429, headers={"retry-after": "1"}), max_retries=2
    )
    with pytest.raises(LLMRateLimitError, match="rate limit"):
        llm.chat([{"role": "user", "content": "q"}])
    assert len(sleeps) == 2


def test_does_not_wait_longer_than_limit():
    """A daily quota may say 'retry in 1 hour': fail fast instead of hanging."""
    llm, sleeps = make_llm(lambda r: httpx.Response(429, headers={"retry-after": "3600"}))
    with pytest.raises(LLMRateLimitError) as exc_info:
        llm.chat([{"role": "user", "content": "q"}])
    assert sleeps == [] and exc_info.value.retry_after == 3600


def test_server_errors_are_retried():
    responses = iter([httpx.Response(503), ok_completion("ok")])
    llm, sleeps = make_llm(lambda r: next(responses))
    assert llm.chat([{"role": "user", "content": "q"}]) == "ok"
    assert len(sleeps) == 1


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (401, LLMConfigError, "rejected the API key"),
        (404, LLMConfigError, "does not know model"),
        (400, LLMError, "bad request detail"),
    ],
)
def test_client_errors_are_not_retried(status, error, message):
    llm, sleeps = make_llm(
        lambda r: httpx.Response(status, json={"error": {"message": "bad request detail"}})
    )
    with pytest.raises(error, match=message):
        llm.chat([{"role": "user", "content": "q"}])
    assert sleeps == []


def test_connection_failure_mentions_ollama():
    def handler(request):
        raise httpx.ConnectError("refused")

    llm = OpenAICompatibleLLM(
        "ollama", "http://localhost:11434/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LLMError, match="ollama serve"):
        llm.chat([{"role": "user", "content": "q"}])


def test_unexpected_response_shape():
    llm, _ = make_llm(lambda r: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(LLMError, match="Unexpected response"):
        llm.chat([{"role": "user", "content": "q"}])


def test_list_models():
    llm, _ = make_llm(lambda r: httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]}))
    assert llm.list_models() == ["a", "b"]


# --------------------------------------------------------------- build_llm


def settings(**kwargs):
    return Settings(_env_file=None, **kwargs)


def test_build_llm_none_means_retrieval_only():
    assert build_llm(settings(llm_provider="none")) is None


def test_build_llm_uses_provider_preset():
    llm = build_llm(settings(llm_provider="groq", llm_model="m", llm_api_key="k"))
    assert llm.base_url == "https://api.groq.com/openai/v1"
    assert llm.name == "groq" and llm.model == "m"


def test_build_llm_ollama_needs_no_key():
    assert build_llm(settings(llm_provider="ollama", llm_model="m")).base_url.startswith(
        "http://localhost:11434"
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"llm_provider": "groq", "llm_model": "m"}, "needs an API key"),
        ({"llm_provider": "groq", "llm_api_key": "k"}, "RAG_LLM_MODEL is not set"),
        ({"llm_provider": "custom", "llm_model": "m", "llm_api_key": "k"}, "RAG_LLM_BASE_URL"),
    ],
)
def test_build_llm_reports_missing_configuration(kwargs, message):
    with pytest.raises(LLMConfigError, match=message):
        build_llm(settings(**kwargs))


def test_unknown_provider_rejected_by_settings():
    with pytest.raises(ValueError):
        settings(llm_provider="paid-service")
