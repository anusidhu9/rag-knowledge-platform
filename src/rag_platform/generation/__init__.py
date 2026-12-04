"""Generation: grounded prompts and pluggable LLM providers."""

from rag_platform.generation.llm import (
    PROVIDER_BASE_URLS,
    LLMConfigError,
    LLMError,
    LLMProvider,
    LLMRateLimitError,
    OpenAICompatibleLLM,
    build_llm,
)
from rag_platform.generation.prompts import REFUSAL, SYSTEM_PROMPT, build_messages

__all__ = [
    "PROVIDER_BASE_URLS",
    "REFUSAL",
    "SYSTEM_PROMPT",
    "LLMConfigError",
    "LLMError",
    "LLMProvider",
    "LLMRateLimitError",
    "OpenAICompatibleLLM",
    "build_llm",
    "build_messages",
]
