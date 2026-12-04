"""Streamlit interface for the RAG Knowledge Platform.

Run locally:
    streamlit run ui/app.py

Streamlit re-runs this script from top to bottom on every interaction.
Anything that must survive a re-run lives in ``st.session_state`` (chat
history, uploader reset key) or in ``st.cache_resource`` (the heavy, shared
Services object: embedding model, vector store, LLM client).
"""

import sys
from pathlib import Path

import streamlit as st

# Make the project importable when launched with `streamlit run ui/app.py`.
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rag_platform.generation import LLMError  # noqa: E402
from rag_platform.ingestion import DocumentParseError, DocumentValidationError  # noqa: E402
from rag_platform.retrieval import RETRIEVAL_MODES  # noqa: E402
from rag_platform.service import Services, create_services  # noqa: E402
from ui.components import render_answer, render_passage  # noqa: E402

GITHUB_URL = "https://github.com/anusidhu9/rag-knowledge-platform"
MODE_HELP = {
    "hybrid": "Meaning + keywords combined (recommended)",
    "semantic": "Meaning only (embeddings)",
    "bm25": "Keywords only (BM25)",
    "tfidf": "Keywords only (TF-IDF baseline)",
}

st.set_page_config(
    page_title="RAG Knowledge Platform", page_icon=":material/menu_book:", layout="wide"
)
st.markdown(
    """
    <style>
      .passage { font-size: 0.92rem; line-height: 1.55; white-space: pre-wrap; }
      .passage mark { background: #fde68a; padding: 0 2px; border-radius: 3px; }
      [data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(
    show_spinner="Loading the embedding model and document index (about 20 s on first start)..."
)
def load_services() -> Services:
    services = create_services()
    services.embedder.embed_query("warm-up")  # load the model now, not on the first question
    return services


def init_state() -> None:
    st.session_state.setdefault("messages", [])  # [{"role": ..., "content": ..., "answer": ...}]
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("index_report", [])


# ------------------------------------------------------------------ sidebar


def sidebar(services: Services) -> tuple[str, int, list[str] | None]:
    docs = services.store.list_documents()
    with st.sidebar:
        st.title(":material/menu_book: RAG Knowledge")
        st.caption("Ask questions about your documents. Answers cite their sources.")

        col1, col2 = st.columns(2)
        col1.metric("Documents", len(docs))
        col2.metric("Chunks", services.store.count())

        if services.llm:
            st.badge(
                f"LLM: {services.llm.name} / {services.llm.model}",
                color="green",
                icon=":material/smart_toy:",
            )
        elif services.llm_config_error:
            st.badge("LLM misconfigured", color="red", icon=":material/error:")
            st.caption(services.llm_config_error)
        else:
            st.badge("Retrieval-only mode", color="blue", icon=":material/search:")
            st.caption(
                "No LLM configured: questions return the most relevant passages. "
                "See the README to add one."
            )

        st.divider()
        st.subheader("Settings", anchor=False)
        mode = st.selectbox(
            "Retrieval method",
            RETRIEVAL_MODES,
            index=RETRIEVAL_MODES.index(services.settings.retrieval_mode),
            format_func=str.capitalize,
            help="\n".join(f"- **{m.capitalize()}**: {text}" for m, text in MODE_HELP.items()),
        )
        st.caption(MODE_HELP[mode])
        top_k = st.slider("Passages per question", 1, 10, services.settings.top_k)
        names = {d.doc_id: d.filename for d in docs}
        selected = st.multiselect(
            "Search in",
            options=list(names),
            format_func=names.get,
            placeholder="All documents",
        )
        if st.button("Clear chat", icon=":material/delete_sweep:", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.caption(f"[Source code on GitHub]({GITHUB_URL})")
    return mode, top_k, selected or None


# --------------------------------------------------------------------- chat


def chat_tab(services: Services, mode: str, top_k: int, doc_ids: list[str] | None) -> None:
    if services.store.count() == 0:
        st.info(
            "No documents yet. Upload PDF or TXT files in the **Documents** tab to get started.",
            icon=":material/upload_file:",
        )

    # Messages go in a container created BEFORE the input box, so new messages
    # appear above the input (inside tabs, chat_input is placed where it's called).
    conversation = st.container()
    for message in st.session_state.messages:
        with conversation.chat_message(message["role"]):
            if message.get("answer"):
                render_answer(message["answer"])
            elif message.get("error"):
                st.error(message["content"], icon=":material/error:")
            else:
                st.markdown(message["content"])

    question = st.chat_input("Ask a question about your documents...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with conversation.chat_message("user"):
        st.markdown(question)
    with conversation.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                answer = services.pipeline(mode).ask(question, top_k=top_k, doc_ids=doc_ids)
        except (LLMError, ValueError) as exc:
            st.error(str(exc), icon=":material/error:")
            st.session_state.messages.append(
                {"role": "assistant", "content": str(exc), "error": True}
            )
            return
        render_answer(answer)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer.answer, "answer": answer}
    )


# ---------------------------------------------------------------- documents


def documents_tab(services: Services) -> None:
    st.subheader("Upload documents", anchor=False)
    max_mb = services.settings.max_upload_mb
    files = st.file_uploader(
        f"PDF or TXT, up to {max_mb} MB each. Unchanged files are detected and skipped.",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if files and st.button(
        f"Index {len(files)} file{'s' if len(files) > 1 else ''}",
        type="primary",
        icon=":material/upload:",
    ):
        report = []
        with st.status("Indexing documents...", expanded=True) as status:
            for file in files:
                st.write(f"Processing **{file.name}**...")
                try:
                    result = services.indexer.index_bytes(file.name, file.getvalue())
                    report.append(("success", f"{result.filename}: {result.message}"))
                except (DocumentValidationError, DocumentParseError, ValueError) as exc:
                    report.append(("error", f"{file.name}: {exc}"))
            failed = sum(kind == "error" for kind, _ in report)
            status.update(
                label=f"Done: {len(report) - failed} indexed or unchanged, {failed} failed",
                state="error" if failed else "complete",
                expanded=False,
            )
        st.session_state.index_report = report
        st.session_state.uploader_key += 1  # clears the uploader widget
        st.rerun()

    for kind, text in st.session_state.index_report:
        (st.success if kind == "success" else st.error)(text)

    st.divider()
    docs = services.store.list_documents()
    st.subheader(f"Indexed documents ({len(docs)})", anchor=False)
    if not docs:
        st.caption("Nothing indexed yet.")
        return

    header = st.columns([5, 1, 1, 3, 1])
    for col, title in zip(header, ["File", "Pages", "Chunks", "Indexed (UTC)", ""], strict=True):
        col.markdown(f"**{title}**")
    for doc in docs:
        cols = st.columns([5, 1, 1, 3, 1], vertical_alignment="center")
        icon = "picture_as_pdf" if doc.file_type == "pdf" else "description"
        cols[0].markdown(f":material/{icon}: {doc.filename}")
        cols[1].markdown(str(doc.page_count))
        cols[2].markdown(str(doc.num_chunks))
        cols[3].write(doc.indexed_at[:16].replace("T", " "))
        with cols[4].popover("", icon=":material/delete:", help=f"Delete {doc.filename}"):
            st.write(f"Remove **{doc.filename}** from the index?")
            if st.button("Delete", key=f"del_{doc.doc_id}", type="primary"):
                services.store.delete_document(doc.doc_id)
                st.session_state.index_report = [("success", f"Deleted {doc.filename}.")]
                st.rerun()


# ------------------------------------------------------------------- search


def search_tab(services: Services, top_k: int, doc_ids: list[str] | None) -> None:
    st.caption("Inspect what each retrieval method finds, without generating an answer.")
    col1, col2 = st.columns([3, 2], vertical_alignment="bottom")
    query = col1.text_input("Search query", placeholder="e.g. inverter fault code F-27")
    mode = col2.segmented_control("Method", RETRIEVAL_MODES, default="hybrid")
    if not query:
        return
    results = services.retriever(mode or "hybrid").retrieve(query, top_k=top_k, doc_ids=doc_ids)
    if not results:
        st.info("No passage passed the relevance filter for this query.")
    for rank, result in enumerate(results, start=1):
        render_passage(result, query, f"#{rank}", expanded=rank == 1)


# --------------------------------------------------------------------- main


def main() -> None:
    init_state()
    services = load_services()
    mode, top_k, doc_ids = sidebar(services)
    chat, documents, search = st.tabs(
        [":material/chat: Chat", ":material/folder_open: Documents", ":material/search: Search"]
    )
    with chat:
        chat_tab(services, mode, top_k, doc_ids)
    with documents:
        documents_tab(services)
    with search:
        search_tab(services, top_k, doc_ids)


main()
