"""API tests: real FastAPI app and HTTP layer, fake embedder and LLM (fast, offline)."""

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_services
from rag_platform.generation import REFUSAL, LLMRateLimitError
from rag_platform.service import Services
from rag_platform.vectorstore import ChromaVectorStore

POLICY = (
    "Policy SEC-204 requires passwords of at least 14 characters.\n\n"
    "VPN error 809 means the home router blocks IPsec traffic."
)


class ScriptedLLM:
    name = "fake"
    model = "fake-model"

    def __init__(self):
        self.reply = "Passwords need at least 14 characters [1]."
        self.error = None

    def chat(self, messages, temperature, max_tokens):
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def services(settings, fake_embedder):
    # These tests cover the HTTP layer; relevance-filter calibration is tested
    # separately with the real model, so the filter is disabled here.
    settings = settings.model_copy(update={"min_relevance": -1.0})
    store = ChromaVectorStore(settings.chroma_dir, "api_test", fake_embedder.model_name)
    return Services(settings, store, fake_embedder, ScriptedLLM())


@pytest.fixture
def client(services):
    app.dependency_overrides[get_services] = lambda: services
    yield TestClient(app)
    app.dependency_overrides.clear()


POLICY_BYTES = POLICY.encode()


def upload(client, name="policy.txt", data=POLICY_BYTES, **params):
    return client.post("/documents", files={"file": (name, data)}, params=params)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["documents"] == 0 and body["llm_provider"] == "fake"


def test_upload_list_and_delete_document(client):
    response = upload(client)
    assert response.status_code == 201
    doc = response.json()
    assert doc["status"] == "indexed" and doc["num_chunks"] >= 1

    assert upload(client).json()["status"] == "skipped"  # unchanged re-upload
    assert upload(client, force=True).json()["status"] == "reindexed"

    listed = client.get("/documents").json()
    assert [d["doc_id"] for d in listed] == [doc["doc_id"]]
    assert listed[0]["filename"] == "policy.txt"

    assert client.delete(f"/documents/{doc['doc_id']}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc['doc_id']}").status_code == 404


@pytest.mark.parametrize(
    ("name", "data", "code"),
    [
        ("image.png", b"\x89PNG data", 415),
        ("fake.pdf", b"not a pdf", 415),
        ("broken.pdf", b"%PDF-1.7 garbage", 422),
        ("big.txt", b"a" * (1024 * 1024 + 1), 413),  # test settings: 1 MB limit
    ],
)
def test_upload_rejections(client, name, data, code):
    response = upload(client, name, data)
    assert response.status_code == code
    assert response.json()["detail"]


def test_search_modes(client):
    upload(client)
    for mode in ("hybrid", "semantic", "bm25", "tfidf"):
        body = client.post("/search", json={"query": "SEC-204 passwords", "mode": mode}).json()
        assert body["mode"] == mode
        assert body["results"] and "SEC-204" in body["results"][0]["text"]


def test_search_validation(client):
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422


def test_ask_returns_answer_with_cited_sources(client):
    upload(client)
    body = client.post("/ask", json={"question": "How long must passwords be?"}).json()
    assert body["status"] == "answered"
    assert body["answer"] == "Passwords need at least 14 characters [1]."
    cited = [s for s in body["sources"] if s["cited"]]
    assert cited and cited[0]["number"] == 1 and cited[0]["filename"] == "policy.txt"
    assert body["provider"] == "fake"


def test_ask_with_no_documents_is_insufficient_evidence(client):
    body = client.post("/ask", json={"question": "Anything?"}).json()
    assert body["status"] == "insufficient_evidence" and body["answer"] == REFUSAL


def test_ask_rate_limit_maps_to_429(client, services):
    upload(client)
    services.llm.error = LLMRateLimitError("rate limit reached", retry_after=30)
    response = client.post("/ask", json={"question": "How long must passwords be?"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"


def test_ask_retrieval_only_without_llm(client, services):
    services.llm = None
    upload(client)
    body = client.post("/ask", json={"question": "SEC-204 passwords"}).json()
    assert body["status"] == "retrieval_only"
    assert "[1] policy.txt, page 1" in body["answer"]


def test_openapi_documents_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/documents", "/documents/{doc_id}", "/search", "/ask"} <= set(paths)


def test_ask_reports_llm_misconfiguration(client, services):
    services.llm, services.llm_config_error = None, "RAG_LLM_API_KEY is missing"
    response = client.post("/ask", json={"question": "anything"})
    assert response.status_code == 503 and "RAG_LLM_API_KEY" in response.json()["detail"]
