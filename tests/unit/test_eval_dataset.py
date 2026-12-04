from rag_platform.evaluation.dataset import EVAL_DIR, load_queries
from rag_platform.models import Chunk


def chunk(filename, text):
    return Chunk("id", "doc", text, 1, 0, filename)


def test_dataset_loads_and_is_consistent():
    queries = load_queries()
    corpus = {p.name: p.read_text(encoding="utf-8") for p in (EVAL_DIR / "corpus").glob("*.txt")}
    assert len(queries) >= 20
    assert len({q.id for q in queries}) == len(queries)  # unique IDs
    for q in queries:
        assert q.type in {"paraphrase", "keyword", "unanswerable"}
        assert q.answerable == (q.type != "unanswerable")
        for ev in q.relevant:
            # every label must point at real text, or the evaluation is meaningless
            assert ev.doc in corpus, ev.doc
            assert ev.evidence.lower() in " ".join(corpus[ev.doc].lower().split()), ev.evidence


def test_relevance_requires_matching_document_and_evidence():
    q = next(q for q in load_queries() if q.id == "q02")
    assert q.is_relevant(
        chunk("it_security_handbook.txt", "If the client shows VPN  error\n809 ...")
    )
    assert not q.is_relevant(chunk("other.txt", "VPN error 809"))
    assert not q.is_relevant(chunk("it_security_handbook.txt", "unrelated text"))
