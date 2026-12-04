"""Run the real Streamlit script headlessly (AppTest) with fake, fast components."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import rag_platform.service as service_module
from rag_platform.config import PROJECT_ROOT
from rag_platform.generation import REFUSAL
from rag_platform.service import Services
from rag_platform.vectorstore import ChromaVectorStore

APP = str(PROJECT_ROOT / "ui" / "app.py")
POLICY = (
    "Policy SEC-204 requires passwords of at least 14 characters.\n\n"
    "VPN error 809 means IPsec is blocked."
)


class ScriptedLLM:
    name = "fake"
    model = "fake-model"
    reply = "Passwords need at least 14 characters [1]."

    def chat(self, messages, temperature, max_tokens):
        return self.reply


@pytest.fixture
def make_app(settings, fake_embedder, monkeypatch):
    def factory(llm=None, documents=True):
        store = ChromaVectorStore(settings.chroma_dir, "ui_test", fake_embedder.model_name)
        services = Services(settings, store, fake_embedder, llm)
        if documents:
            services.indexer.index_bytes("policy.txt", POLICY.encode())
        monkeypatch.setattr(service_module, "create_services", lambda: services)
        st.cache_resource.clear()  # don't reuse services cached by a previous test
        app = AppTest.from_file(APP, default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        return app

    return factory


def all_text(app) -> str:
    parts = [e.value for e in app.markdown] + [e.value for e in app.caption]
    parts += [str(e.value) for e in app.info] + [str(e.value) for e in app.error]
    return "\n".join(str(p) for p in parts)


def test_app_starts_and_shows_index_status(make_app):
    app = make_app()
    metrics = {m.label: m.value for m in app.sidebar.metric}
    assert metrics == {"Documents": "1", "Chunks": "1"}
    assert len(app.tabs) == 3
    assert any("No LLM configured" in c.value for c in app.sidebar.caption)


def test_empty_index_shows_onboarding_hint(make_app):
    app = make_app(documents=False)
    assert "No documents yet" in all_text(app)


def test_chat_answer_with_llm_shows_citation_sources(make_app, settings):
    app = make_app(llm=ScriptedLLM())
    app.chat_input[0].set_value("SEC-204 passwords characters").run()
    assert not app.exception
    text = all_text(app)
    assert "Passwords need at least 14 characters [1]." in text
    assert any("policy.txt, page 1" in e.label for e in app.expander)
    assert len(app.chat_message) == 2  # user + assistant


def test_chat_retrieval_only_mode_lists_passages(make_app):
    app = make_app(llm=None)
    app.chat_input[0].set_value("SEC-204 passwords characters").run()
    assert "Configure an LLM" in all_text(app)
    assert any("policy.txt, page 1" in e.label for e in app.expander)


def test_unanswerable_question_shows_refusal(make_app):
    app = make_app(llm=ScriptedLLM())
    app.chat_input[0].set_value("capital of australia").run()
    assert REFUSAL in all_text(app)


def test_chat_history_persists_and_clears(make_app):
    app = make_app()
    app.chat_input[0].set_value("SEC-204").run()
    app.chat_input[0].set_value("VPN error 809").run()
    assert len(app.chat_message) == 4
    next(b for b in app.sidebar.button if b.label == "Clear chat").click().run()
    assert len(app.chat_message) == 0


def test_search_tab_finds_passage(make_app):
    app = make_app()
    app.text_input[0].set_value("VPN error 809").run()
    assert not app.exception
    assert any("policy.txt, page 1" in e.label for e in app.expander)
