"""Check the LLM configuration from .env and list available models.

Usage:
    python scripts/check_llm.py                 # show config and send a tiny test request
    python scripts/check_llm.py --list-models   # models your key can use

The API key is never printed.
"""

import argparse
import sys

from rag_platform.config import get_settings
from rag_platform.generation import LLMError, build_llm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()

    s = get_settings()
    print(f"Provider: {s.llm_provider}")
    if s.llm_provider == "none":
        print("No LLM configured: the app runs in retrieval-only mode (shows passages).")
        print("To enable answers, set RAG_LLM_PROVIDER, RAG_LLM_API_KEY, RAG_LLM_MODEL in .env.")
        return 0
    print(f"Model:    {s.llm_model or '(not set)'}")
    print(f"API key:  {'set' if s.llm_api_key else 'NOT set'}")

    if args.list_models:
        # Listing models doesn't need RAG_LLM_MODEL, so use a placeholder.
        settings = s.model_copy(update={"llm_model": s.llm_model or "placeholder"})
        try:
            models = build_llm(settings).list_models()
        except LLMError as exc:
            print(f"\nFailed: {exc}")
            return 1
        print(f"\n{len(models)} models available:")
        for model in models:
            print(f"  {model}")
        return 0

    try:
        llm = build_llm(s)
        reply = llm.chat(
            [{"role": "user", "content": "Reply with exactly the word: ready"}],
            temperature=0.0,
            # Reasoning models (e.g. gpt-oss) "think" before replying and spend
            # tokens on it; with a tiny budget they return an empty reply.
            max_tokens=300,
        )
    except LLMError as exc:
        print(f"\nFailed: {exc}")
        return 1
    print(f"\nTest request succeeded. Model replied: {reply!r}")
    if not reply:
        print(
            "Warning: the reply was empty. Reasoning models can use the whole token budget "
            "for thinking; try a larger RAG_LLM_MAX_TOKENS or a different model."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
