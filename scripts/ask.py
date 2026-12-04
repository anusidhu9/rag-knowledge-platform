"""Ask questions about your indexed documents from the terminal.

Usage:
    python scripts/ask.py "What does policy SEC-204 require?"
    python scripts/ask.py            # interactive: type questions, empty line to quit

Index documents first with:  python scripts/index_documents.py add <folder>
"""

import sys
import textwrap

from rag_platform.generation import LLMError
from rag_platform.rag import RAGAnswer, build_pipeline

STATUS_LABEL = {
    "answered": "Answer",
    "insufficient_evidence": "Not enough evidence",
    "retrieval_only": "Relevant passages (no LLM configured)",
}


def show(answer: RAGAnswer) -> None:
    print(f"\n== {STATUS_LABEL[answer.status]} ==")
    print(answer.answer)
    for warning in answer.warnings:
        print(f"\n! {warning}")
    if answer.status == "answered" and answer.cited_sources:
        print("\nSources:")
        for s in answer.cited_sources:
            excerpt = textwrap.shorten(s.result.chunk.text, 160, placeholder=" ...")
            print(f"  [{s.number}] {s.label}\n      {excerpt}")
    model = f"{answer.provider}/{answer.model}" if answer.model else answer.provider
    n = len(answer.sources)
    print(f"\n({n} passage{'' if n == 1 else 's'} retrieved, {model}, {answer.seconds:.1f}s)")


def main() -> int:
    try:
        pipeline = build_pipeline()
    except LLMError as exc:  # e.g. missing API key
        print(f"Configuration problem: {exc}")
        return 1

    questions = sys.argv[1:] or iter(lambda: input("\nQuestion (empty to quit): "), "")
    for question in questions:
        try:
            show(pipeline.ask(question))
        except LLMError as exc:
            print(f"\nThe language model call failed: {exc}")
        except ValueError as exc:
            print(f"\n{exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
