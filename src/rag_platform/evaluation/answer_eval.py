"""Evaluate generated answers end to end.

Deterministic checks (cheap, reproducible, no LLM):
  * **Correctness**: the answer states every expected fact (``fact_recall``).
  * **Citation accuracy**: at least one cited excerpt is a labeled relevant chunk
    (right document, and right page for PDFs).
  * **Refusals**: unanswerable questions must end as "insufficient evidence";
    answerable ones should not (false refusal).

LLM-as-judge (a *different* model than the generator, to limit self-preference):
  * **Faithfulness**: every claim in the answer is supported by the excerpts.
  * **Relevance**: the answer addresses the question.
Judges make mistakes too, so their verdicts are reported next to the
deterministic checks, never instead of them.
"""

import json
import re
import time
from collections.abc import Callable, Sequence

from rag_platform.evaluation.dataset import EvalQuery
from rag_platform.evaluation.metrics import fact_recall, mean
from rag_platform.generation.llm import LLMProvider, LLMRateLimitError, Message
from rag_platform.rag import RAGAnswer, RAGPipeline

FAITHFULNESS = ("supported", "partial", "unsupported")
RELEVANCE = ("yes", "partial", "no")

JUDGE_SYSTEM = """You are a strict evaluator for a document question-answering system.
You receive numbered document excerpts, a question, and the system's answer.
Judge ONLY against the excerpts, never against your own knowledge.

faithfulness:
- "supported": every factual claim in the answer is stated in the excerpts.
- "partial": some claims are supported, at least one is not.
- "unsupported": the main claims are not in the excerpts.
relevance:
- "yes": the answer addresses what was asked.
- "partial": it addresses only part of the question.
- "no": it does not address the question.

Reply with only a JSON object, no other text:
{"faithfulness": "...", "relevance": "...", "unsupported_claims": ["..."],
 "reason": "one sentence"}"""


def judge_messages(question: str, answer: str, excerpts: Sequence[str]) -> list[Message]:
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(excerpts, 1))
    user = f"Excerpts:\n{numbered}\n\nQuestion: {question}\n\nAnswer to evaluate:\n{answer}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict:
    """Extract the judge's JSON verdict; invalid output becomes {"error": ...}.

    >>> parse_verdict('Sure: {"faithfulness": "supported", "relevance": "yes"}')["faithfulness"]
    'supported'
    >>> "error" in parse_verdict("I think it is fine")
    True
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        verdict = None
    if (
        not isinstance(verdict, dict)
        or verdict.get("faithfulness") not in FAITHFULNESS
        or verdict.get("relevance") not in RELEVANCE
    ):
        return {"error": f"Unparseable judge output: {text[:200]!r}"}
    return {
        "faithfulness": verdict["faithfulness"],
        "relevance": verdict["relevance"],
        "unsupported_claims": list(verdict.get("unsupported_claims") or []),
        "reason": str(verdict.get("reason", "")),
    }


def answer_record(query: EvalQuery, answer: RAGAnswer) -> dict:
    """Everything needed to score (and re-judge) an answer later, as plain JSON."""
    return {
        "id": query.id,
        "type": query.type,
        "question": query.question,
        "status": answer.status,
        "answer": answer.answer,
        "cited": answer.cited_numbers,
        "warnings": answer.warnings,
        "seconds": round(answer.seconds, 3),
        "model": f"{answer.provider}/{answer.model}",
        "sources": [
            {
                "n": s.number,
                "label": s.label,
                "relevant": query.is_relevant(s.result.chunk),
                "text": s.result.chunk.text,
            }
            for s in answer.sources
        ],
    }


def score_record(query: EvalQuery, record: dict) -> dict:
    """Deterministic scores for one answer record."""
    answered = record["status"] == "answered"
    if not query.answerable:
        return {
            "refused": not answered,
            "refused_by": ("retrieval" if not record["sources"] else "model")
            if not answered
            else None,
        }
    by_number = {s["n"]: s for s in record["sources"]}
    recall = fact_recall(record["answer"], query.expected) if answered else 0.0
    return {
        "answered": answered,
        "retrieved_relevant": any(s["relevant"] for s in record["sources"]),
        "fact_recall": recall,
        "correct": answered and recall == 1.0,
        "citation_correct": answered and any(by_number[n]["relevant"] for n in record["cited"]),
    }


def run_answers(
    pipeline: RAGPipeline,
    queries: Sequence[EvalQuery],
    done: dict[str, dict],
    top_k: int | None = None,
    delay: float = 0.0,
    on_record: Callable[[dict], None] = lambda record: None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dict]:
    """Answer every query not already in ``done`` (so an interrupted run can resume)."""
    for query in queries:
        if query.id in done:
            continue
        answer = _with_rate_limit_retry(
            lambda q=query: pipeline.ask(q.question, top_k=top_k), sleep
        )
        done[query.id] = answer_record(query, answer)
        on_record(done[query.id])
        if delay and pipeline.llm is not None:
            sleep(delay)
    return done


def judge_records(
    judge: LLMProvider,
    records: dict[str, dict],
    verdicts: dict[str, dict],
    max_tokens: int = 1500,
    delay: float = 0.0,
    on_verdict: Callable[[str, dict], None] = lambda qid, verdict: None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dict]:
    """Judge every *answered* record not already judged (refusals need no judge)."""
    for qid, record in records.items():
        if record["status"] != "answered" or "faithfulness" in verdicts.get(qid, {}):
            continue
        messages = judge_messages(
            record["question"], record["answer"], [s["text"] for s in record["sources"]]
        )
        reply = _with_rate_limit_retry(
            lambda m=messages: judge.chat(m, temperature=0.0, max_tokens=max_tokens), sleep
        )
        verdicts[qid] = parse_verdict(reply) | {"judge": f"{judge.name}/{judge.model}"}
        on_verdict(qid, verdicts[qid])
        if delay:
            sleep(delay)
    return verdicts


def _with_rate_limit_retry(call, sleep, attempts: int = 4):
    """Free tiers limit tokens per minute; wait out longer limits than the client does."""
    for attempt in range(attempts):
        try:
            return call()
        except LLMRateLimitError as exc:
            if attempt == attempts - 1:
                raise
            sleep(max(exc.retry_after or 0.0, 15.0 * (attempt + 1)))
    raise AssertionError("unreachable")


def summarize_answers(
    queries: Sequence[EvalQuery], records: dict[str, dict], verdicts: dict[str, dict]
) -> dict:
    by_id = {q.id: q for q in queries if q.id in records}
    scores = {qid: score_record(q, records[qid]) for qid, q in by_id.items()}
    answerable = [qid for qid, q in by_id.items() if q.answerable]
    unanswerable = [qid for qid, q in by_id.items() if not q.answerable]
    answered = [qid for qid in answerable if scores[qid]["answered"]]

    def rate(ids, predicate):
        return mean([float(predicate(i)) for i in ids])

    judged = [qid for qid in answered if "faithfulness" in verdicts.get(qid, {})]
    hallucinated = [qid for qid in unanswerable if not scores[qid]["refused"]]
    times = sorted(r["seconds"] for r in records.values())
    by_type = {}
    for t in sorted({by_id[i].type for i in answerable}):
        ids = [i for i in answerable if by_id[i].type == t]
        by_type[t] = {"n": len(ids), "correct": rate(ids, lambda i: scores[i]["correct"])}
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        # answerable questions
        "answer_rate": rate(answerable, lambda i: scores[i]["answered"]),
        "false_refusal_rate": rate(answerable, lambda i: not scores[i]["answered"]),
        "correct": rate(answerable, lambda i: scores[i]["correct"]),
        "fact_recall": mean([scores[i]["fact_recall"] for i in answerable]),
        "citation_accuracy": rate(answered, lambda i: scores[i]["citation_correct"]),
        "retrieved_relevant": rate(answerable, lambda i: scores[i]["retrieved_relevant"]),
        "correct_by_type": by_type,
        # judge (answered questions only)
        "n_judged": len(judged),
        "faithful": rate(judged, lambda i: verdicts[i]["faithfulness"] == "supported"),
        "faithful_or_partial": rate(
            judged, lambda i: verdicts[i]["faithfulness"] in ("supported", "partial")
        ),
        "relevant": rate(judged, lambda i: verdicts[i]["relevance"] == "yes"),
        "judge_errors": sum("error" in verdicts.get(i, {}) for i in answered),
        # unanswerable questions
        "refusal_rate": rate(unanswerable, lambda i: scores[i]["refused"]),
        "refused_by_retrieval": sum(scores[i]["refused_by"] == "retrieval" for i in unanswerable),
        "refused_by_model": sum(scores[i]["refused_by"] == "model" for i in unanswerable),
        "hallucinated": [records[i]["question"] for i in hallucinated],
        "median_seconds": times[len(times) // 2] if times else float("nan"),
        "scores": scores,
    }
