import pytest

from rag_platform.evaluation.answer_eval import (
    judge_messages,
    judge_records,
    parse_verdict,
    run_answers,
    score_record,
    summarize_answers,
)
from rag_platform.evaluation.dataset import EvalQuery, Evidence
from rag_platform.generation import REFUSAL
from rag_platform.generation.llm import LLMRateLimitError
from rag_platform.models import Chunk
from rag_platform.rag import RAGPipeline
from rag_platform.retrieval import RetrievalResult

POLICY = Chunk("c1", "d", "Passwords need at least 14 characters.", 2, 0, "policy.pdf")
OTHER = Chunk("c2", "d", "Lunch is at noon.", 3, 1, "policy.pdf")

ANSWERABLE = EvalQuery(
    "q1",
    "paraphrase",
    "How long must passwords be?",
    (Evidence("policy.pdf", "at least 14 characters", page=2),),
    (("14",),),
)
UNANSWERABLE = EvalQuery("u1", "unanswerable", "Capital of Australia?", ())


class StubRetriever:
    name = "stub"

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, top_k=None, doc_ids=None):
        return [RetrievalResult(c, 1.0, "stub", semantic_score=0.5) for c in self.chunks]


class ScriptedLLM:
    name = "fake"
    model = "m"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, temperature, max_tokens):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_record(query, reply, chunks, settings):
    pipeline = RAGPipeline(StubRetriever(chunks), ScriptedLLM(reply), settings)
    return run_answers(pipeline, [query], {})[query.id]


def test_correct_answer_with_correct_citation(settings):
    record = make_record(ANSWERABLE, "At least 14 characters [2].", [OTHER, POLICY], settings)
    assert record["sources"][1]["relevant"] and not record["sources"][0]["relevant"]
    assert score_record(ANSWERABLE, record) == {
        "answered": True,
        "retrieved_relevant": True,
        "fact_recall": 1.0,
        "correct": True,
        "citation_correct": True,
    }


def test_wrong_citation_and_missing_fact(settings):
    record = make_record(ANSWERABLE, "Passwords must be long [1].", [OTHER, POLICY], settings)
    scores = score_record(ANSWERABLE, record)
    assert not scores["correct"] and scores["fact_recall"] == 0.0
    assert not scores["citation_correct"]


def test_refusal_of_answerable_question_is_a_false_refusal(settings):
    record = make_record(ANSWERABLE, REFUSAL, [POLICY], settings)
    scores = score_record(ANSWERABLE, record)
    assert scores["answered"] is False and scores["correct"] is False


def test_unanswerable_refused_by_retrieval_or_model(settings):
    by_retrieval = make_record(UNANSWERABLE, "unused", [], settings)
    assert score_record(UNANSWERABLE, by_retrieval) == {"refused": True, "refused_by": "retrieval"}
    by_model = make_record(UNANSWERABLE, REFUSAL, [OTHER], settings)
    assert score_record(UNANSWERABLE, by_model) == {"refused": True, "refused_by": "model"}
    hallucinated = make_record(UNANSWERABLE, "Canberra [1].", [OTHER], settings)
    assert score_record(UNANSWERABLE, hallucinated) == {"refused": False, "refused_by": None}


def test_run_answers_resumes_and_paces(settings):
    llm = ScriptedLLM("14 characters [1].")
    pipeline = RAGPipeline(StubRetriever([POLICY]), llm, settings)
    done = {"u1": {"already": "answered"}}
    sleeps = []
    run_answers(pipeline, [UNANSWERABLE, ANSWERABLE], done, delay=2.0, sleep=sleeps.append)
    assert done["u1"] == {"already": "answered"}  # not asked again
    assert llm.calls == 1 and sleeps == [2.0]


def test_rate_limit_is_waited_out(settings):
    llm = ScriptedLLM(LLMRateLimitError("slow down", retry_after=30.0), "14 characters [1].")
    pipeline = RAGPipeline(StubRetriever([POLICY]), llm, settings)
    sleeps = []
    done = run_answers(pipeline, [ANSWERABLE], {}, sleep=sleeps.append)
    assert done["q1"]["status"] == "answered" and sleeps == [30.0]


def test_judge_skips_refusals_and_already_judged(settings):
    records = {
        "q1": make_record(ANSWERABLE, "14 characters [1].", [POLICY], settings),
        "q2": make_record(ANSWERABLE, REFUSAL, [POLICY], settings) | {"id": "q2"},
        "q3": make_record(ANSWERABLE, "14 characters [1].", [POLICY], settings) | {"id": "q3"},
    }
    verdicts = {"q3": {"faithfulness": "supported", "relevance": "yes"}}
    judge = ScriptedLLM('{"faithfulness": "partial", "relevance": "yes", "reason": "x"}')
    judge_records(judge, records, verdicts)
    assert judge.calls == 1
    assert verdicts["q1"]["faithfulness"] == "partial" and verdicts["q1"]["judge"] == "fake/m"


def test_judge_prompt_contains_excerpts_question_and_answer():
    system, user = judge_messages("Q?", "A [1].", ["first excerpt", "second"])
    assert "ONLY against the excerpts" in system["content"]
    assert "[1] first excerpt\n\n[2] second" in user["content"]
    assert "Question: Q?" in user["content"] and "A [1]." in user["content"]


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '{"faithfulness": "great", "relevance": "yes"}',
        '{"faithfulness": "supported"',
        "[1, 2]",
    ],
)
def test_parse_verdict_rejects_invalid_output(text):
    assert "error" in parse_verdict(text)


def test_parse_verdict_accepts_wrapped_json():
    text = 'Verdict:\n```json\n{"faithfulness": "unsupported", "relevance": "no"}\n```'
    assert parse_verdict(text)["faithfulness"] == "unsupported"


def test_summary(settings):
    records = {
        "q1": make_record(ANSWERABLE, "14 characters [1].", [POLICY], settings),
        "u1": make_record(UNANSWERABLE, "Canberra [1].", [OTHER], settings),
    }
    verdicts = {"q1": {"faithfulness": "supported", "relevance": "yes"}}
    s = summarize_answers([ANSWERABLE, UNANSWERABLE], records, verdicts)
    assert s["correct"] == s["citation_accuracy"] == s["faithful"] == 1.0
    assert s["refusal_rate"] == 0.0
    assert s["hallucinated"] == ["Capital of Australia?"]
    assert s["correct_by_type"] == {"paraphrase": {"n": 1, "correct": 1.0}}
