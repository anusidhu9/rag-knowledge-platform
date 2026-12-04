"""LLM providers behind one small interface.

Groq, Google Gemini, OpenRouter, and a local Ollama server all accept the same
OpenAI-style "chat completions" HTTP request, so a single client class covers
every free option. Switching provider is a configuration change:

    RAG_LLM_PROVIDER=groq
    RAG_LLM_MODEL=<a model id from `python scripts/check_llm.py --list-models`>
    RAG_LLM_API_KEY=<your key>          # never committed; lives in .env

Model IDs are deliberately NOT hardcoded: free-tier model lists change often,
so ``list_models()`` asks the provider which ones it currently offers.
"""

import time
from collections.abc import Callable
from typing import Protocol

import httpx

from rag_platform.config import Settings, get_settings

# OpenAI-compatible endpoints of providers with free tiers (or local).
PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}
LOCAL_PROVIDERS = {"ollama"}  # no API key needed

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMError(RuntimeError):
    """The LLM call failed (network, server error, unexpected response)."""


class LLMConfigError(LLMError):
    """The LLM is misconfigured (missing/invalid key, unknown model or provider)."""


class LLMRateLimitError(LLMError):
    """The provider's rate limit was hit and retries did not help."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMProvider(Protocol):
    name: str
    model: str

    def chat(self, messages: list[Message], temperature: float, max_tokens: int) -> str: ...


class OpenAICompatibleLLM:
    """Client for any server implementing ``POST /chat/completions``."""

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        max_retry_wait: float = 20.0,
        transport: httpx.BaseTransport | None = None,  # injectable for tests
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.max_retry_wait = max_retry_wait
        self._sleep = sleep
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=timeout, transport=transport
        )

    def chat(self, messages: list[Message], temperature: float = 0.1, max_tokens: int = 600) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = self._request("POST", "/chat/completions", json=payload)
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response from {self.name}: {response.text[:200]}") from exc
        return (content or "").strip()

    def list_models(self) -> list[str]:
        """Model IDs the provider currently offers to this key."""
        data = self._request("GET", "/models").json().get("data", [])
        return sorted(m["id"] for m in data if "id" in m)

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.request(method, path, **kwargs)
            except httpx.TimeoutException as exc:
                raise LLMError(f"{self.name} did not respond in time.") from exc
            except httpx.TransportError as exc:
                hint = (
                    " Is Ollama running? Start it with `ollama serve`."
                    if self.name == "ollama"
                    else ""
                )
                raise LLMError(f"Cannot connect to {self.name} at {self.base_url}.{hint}") from exc

            status = response.status_code
            if status < 400:
                return response
            if status in (401, 403):
                raise LLMConfigError(
                    f"{self.name} rejected the API key (HTTP {status}). Check RAG_LLM_API_KEY."
                )
            if status == 404:
                raise LLMConfigError(
                    f"{self.name} does not know model '{self.model}' (HTTP 404). "
                    "Run `python scripts/check_llm.py --list-models` to see available models."
                )
            retryable = status == 429 or status >= 500
            if not retryable:
                raise LLMError(f"{self.name} returned HTTP {status}: {_error_detail(response)}")

            wait = _retry_after(response, default=2.0 * (attempt + 1))
            if attempt == self.max_retries or wait > self.max_retry_wait:
                if status == 429:
                    raise LLMRateLimitError(
                        f"{self.name} rate limit reached. Free tiers allow only a limited "
                        "number of requests per minute/day; wait and try again.",
                        retry_after=wait,
                    )
                raise LLMError(f"{self.name} server error (HTTP {status}); try again later.")
            self._sleep(wait)
        raise AssertionError("unreachable")  # pragma: no cover


def _retry_after(response: httpx.Response, default: float) -> float:
    try:
        return float(response.headers.get("retry-after", default))
    except ValueError:
        return default


def _error_detail(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        return error.get("message", str(error)) if isinstance(error, dict) else str(error)
    except ValueError:
        return response.text[:200]


def build_llm(settings: Settings | None = None) -> OpenAICompatibleLLM | None:
    """Create the configured LLM client, or None when ``llm_provider`` is "none"."""
    settings = settings or get_settings()
    provider = settings.llm_provider
    if provider == "none":
        return None

    base_url = settings.llm_base_url or PROVIDER_BASE_URLS.get(provider)
    if not base_url:
        raise LLMConfigError(f"Provider '{provider}' needs RAG_LLM_BASE_URL to be set.")
    if not settings.llm_model:
        raise LLMConfigError(
            "RAG_LLM_MODEL is not set. Run `python scripts/check_llm.py --list-models` "
            "to see the models your provider offers."
        )
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    if not api_key and provider not in LOCAL_PROVIDERS:
        raise LLMConfigError(f"Provider '{provider}' needs an API key in RAG_LLM_API_KEY (.env).")

    return OpenAICompatibleLLM(
        name=provider,
        base_url=base_url,
        model=settings.llm_model,
        api_key=api_key,
        timeout=settings.llm_timeout,
    )
