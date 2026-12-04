"""Rendering helpers for the Streamlit app.

Pure text/HTML helpers live at the top (unit-tested without Streamlit
running); the ``render_*`` functions draw Streamlit elements.

Security note: document text is user-supplied, so it is HTML-escaped before
being shown with ``unsafe_allow_html``. LLM answers are rendered as plain
Markdown, never as raw HTML.
"""

import html
import re

import streamlit as st

from rag_platform.rag import RAGAnswer, Source
from rag_platform.retrieval import RetrievalResult, tokenize

STATUS_BADGES = {
    "answered": ("Answered from your documents", "green", ":material/check_circle:"),
    "insufficient_evidence": ("Not enough evidence", "orange", ":material/help:"),
    "retrieval_only": ("Retrieval only (no LLM)", "blue", ":material/search:"),
}


def highlight(text: str, query: str) -> str:
    """HTML-escape ``text`` and wrap the query's keywords in <mark> tags.

    >>> highlight("Error 809 & <VPN>", "vpn error")
    '<mark>Error</mark> 809 &amp; &lt;<mark>VPN</mark>&gt;'
    """
    escaped = html.escape(text)
    terms = sorted({t for t in tokenize(query) if len(t) > 1}, key=len, reverse=True)
    if not terms:
        return escaped
    pattern = re.compile(
        r"(?<![A-Za-z0-9])(" + "|".join(re.escape(t) for t in terms) + r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    return pattern.sub(r"<mark>\1</mark>", escaped)


def score_summary(result: RetrievalResult) -> str:
    """Compact, human-readable evidence for why a passage was retrieved."""
    parts = []
    if result.semantic_score is not None:
        parts.append(f"similarity {result.semantic_score:.2f}")
    if result.keyword_coverage is not None:
        parts.append(f"keyword match {result.keyword_coverage:.0%}")
    if result.retriever in ("bm25", "tfidf"):
        parts.append(f"{result.retriever} score {result.score:.2f}")
    return " · ".join(parts) or f"score {result.score:.3f}"


# ------------------------------------------------------------ Streamlit


def render_passage(result: RetrievalResult, query: str, label: str, expanded: bool = False):
    chunk = result.chunk
    title = f"{label} · {chunk.filename}, page {chunk.page_number}"
    with st.expander(title, expanded=expanded):
        st.markdown(
            f'<div class="passage">{highlight(chunk.text, query)}</div>',
            unsafe_allow_html=True,
        )
        st.caption(score_summary(result))


def render_sources(sources: list[Source], query: str, title: str) -> None:
    if not sources:
        return
    st.markdown(f"**{title}**")
    for source in sources:
        render_passage(source.result, query, f"[{source.number}]")


def render_answer(answer: RAGAnswer) -> None:
    label, color, icon = STATUS_BADGES[answer.status]
    st.badge(label, color=color, icon=icon)

    if answer.status == "retrieval_only":
        st.caption("Configure an LLM to get written answers. Showing the most relevant passages:")
        for source in answer.sources:
            render_passage(source.result, answer.question, f"[{source.number}]", expanded=True)
    else:
        st.markdown(answer.answer)
        for warning in answer.warnings:
            st.warning(warning, icon=":material/warning:")
        if answer.status == "answered":
            render_sources(answer.cited_sources, answer.question, "Sources")
            uncited = [s for s in answer.sources if s.number not in answer.cited_numbers]
            if uncited:
                render_sources(uncited, answer.question, "Other retrieved passages")
        elif answer.sources:  # the model refused although passages were retrieved
            render_sources(answer.sources, answer.question, "Closest passages found")

    engine = f"{answer.provider} / {answer.model}" if answer.model else "no LLM"
    n = len(answer.sources)
    st.caption(f"{n} passage{'' if n == 1 else 's'} · {engine} · {answer.seconds:.1f}s")
