import pytest

from rag_platform.generation import REFUSAL
from rag_platform.models import Chunk
from rag_platform.rag import RAGPipeline, is_refusal, parse_citations
from rag_platform.retrieval import RetrievalResult


def result(text, filename="guide.pdf", page=1, i=0):
    chunk = Chunk(f"d-p{page}-c{i}", "d", text, page, i, filename)
    return RetrievalResult(chunk=chunk, score=1.0, retriever="hybrid", semantic_score=0.5)


class StubRetriever:
    name = "stub"

    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, top_k=None, doc_ids=None):
        self.calls.append((query, top_k, doc_ids))
        return self.results


class ScriptedLLM:
    name = "fake"
    model = "fake-model"

    def __init__(self, reply):
        self.reply = reply
        self.messages = None

    def chat(self, messages, temperature, max_tokens):
        self.messages = messages
        return self.reply


RESULTS = [
    result("Passwords need at least 14 characters.", "policy.pdf", 2, 0),
    result("Change passwords every 180 days.", "policy.pdf", 3, 1),
]


def pipeline(reply, results=RESULTS, settings=None):
    llm = ScriptedLLM(reply) if reply is not None else None
    return RAGPipeline(StubRetriever(results), llm, settings), llm


# -------------------------------------------------------------- helpers


def test_parse_citations():
    assert parse_citations("A [2]. B [1, 3][2]. C [ 4 ].") == [2, 1, 3, 4]
    assert parse_citations("no citations") == []


def test_parse_citations_accepts_cjk_and_fullwidth_brackets():
    """Regression: openai/gpt-oss-120b on Groq cited as 【1】, which was missed."""
    assert parse_citations("Italic type was introduced【1】 and octavos［2］.") == [1, 2]


def test_cjk_citation_is_not_flagged_as_missing(settings):
    rag, _ = pipeline("Passwords need 14 characters【1】.", settings=settings)
    answer = rag.ask("q")
    assert answer.cited_numbers == [1] and answer.warnings == []


@pytest.mark.parametrize(
    "text",
    [
        REFUSAL,
        "Sorry, I don’t have enough information to answer.",
        "The excerpts do not contain that.",
    ],
)
def test_refusal_detection(text):
    assert is_refusal(text)


def test_normal_answer_is_not_refusal():
    assert not is_refusal("Passwords need 14 characters [1].")


# ------------------------------------------------------------- pipeline


def test_answer_with_citations(settings):
    rag, llm = pipeline(
        "Use 14+ characters [1] and change them every 180 days [2].", settings=settings
    )
    answer = rag.ask("password rules?")

    assert answer.status == "answered"
    assert answer.cited_numbers == [1, 2]
    assert [s.label for s in answer.cited_sources] == ["policy.pdf, page 2", "policy.pdf, page 3"]
    assert answer.warnings == []
    assert answer.provider == "fake" and answer.model == "fake-model"


def test_prompt_contains_numbered_sources_and_question(settings):
    rag, llm = pipeline("x [1]", settings=settings)
    rag.ask("What are the password rules?")
    system, user = llm.messages
    assert (
        system["role"] == "system" and "ONLY" in system["content"] and REFUSAL in system["content"]
    )
    assert (
        "[1] (source: policy.pdf, page 2)\nPasswords need at least 14 characters."
        in user["content"]
    )
    assert "[2] (source: policy.pdf, page 3)" in user["content"]
    assert "Question: What are the password rules?" in user["content"]


def test_no_retrieved_passages_skips_llm(settings):
    rag, llm = pipeline("should not be called", results=[], settings=settings)
    answer = rag.ask("capital of Australia?")
    assert answer.status == "insufficient_evidence"
    assert answer.answer == REFUSAL
    assert llm.messages is None  # no LLM call, no quota used


def test_model_refusal_is_detected(settings):
    rag, _ = pipeline(REFUSAL, settings=settings)
    answer = rag.ask("How do I make cold brew?")
    assert answer.status == "insufficient_evidence"
    assert answer.cited_numbers == []


def test_invalid_and_missing_citations_produce_warnings(settings):
    rag, _ = pipeline("Fact [1]. Invented [7].", settings=settings)
    answer = rag.ask("q")
    assert answer.cited_numbers == [1]
    assert any("[7]" in w for w in answer.warnings)

    rag, _ = pipeline("An answer with no citations at all.", settings=settings)
    assert any("no citations" in w for w in rag.ask("q").warnings)


def test_empty_model_output(settings):
    rag, _ = pipeline("", settings=settings)
    answer = rag.ask("q")
    assert answer.status == "insufficient_evidence" and answer.warnings


def test_retrieval_only_mode_without_llm(settings):
    rag, _ = pipeline(None, settings=settings)
    answer = rag.ask("password rules?")
    assert answer.status == "retrieval_only"
    assert "[1] policy.pdf, page 2: Passwords need at least 14 characters." in answer.answer
    assert answer.cited_numbers == [1, 2]
    assert answer.provider == "none"


def test_context_budget_limits_sources(settings):
    long_results = [result("x" * 400, i=i) for i in range(5)]
    tight = settings.model_copy(update={"max_context_chars": 1000})
    rag, llm = pipeline("ok [1]", results=long_results, settings=tight)
    answer = rag.ask("q")
    assert len(answer.sources) == 2  # 2 x 400 fits, 3 x 400 does not


def test_first_source_kept_even_if_over_budget(settings):
    tiny = settings.model_copy(update={"max_context_chars": 10})
    rag, _ = pipeline("ok [1]", results=[result("y" * 500)], settings=tiny)
    assert len(rag.ask("q").sources) == 1


def test_passes_top_k_and_document_filter(settings):
    rag, _ = pipeline("ok [1]", settings=settings)
    rag.ask("  q  ", top_k=3, doc_ids=["d"])
    assert rag.retriever.calls == [("q", 3, ["d"])]


def test_empty_question_rejected(settings):
    rag, _ = pipeline("ok", settings=settings)
    with pytest.raises(ValueError, match="empty"):
        rag.ask("   ")
