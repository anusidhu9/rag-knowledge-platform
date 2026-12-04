from rag_platform.models import Chunk
from rag_platform.retrieval import RetrievalResult
from ui.components import highlight, score_summary


def test_highlight_marks_keywords_case_insensitively():
    assert highlight("VPN error 809 occurred", "vpn 809") == (
        "<mark>VPN</mark> error <mark>809</mark> occurred"
    )


def test_highlight_escapes_html_in_document_text():
    """Uploaded documents must never inject HTML/JS into the page."""
    out = highlight("<script>alert('x')</script> password", "password")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out and "<mark>password</mark>" in out


def test_highlight_matches_whole_words_only():
    assert highlight("panels and panel", "panel") == "panels and <mark>panel</mark>"


def test_highlight_codes_and_stop_word_queries():
    assert "<mark>F-27</mark>" in highlight("fault code F-27 shown", "F-27")
    assert highlight("the cat", "the") == "the cat"  # stop words are not highlighted


def test_score_summary():
    chunk = Chunk("c", "d", "t", 1, 0, "f.txt")
    hybrid = RetrievalResult(chunk, 0.03, "hybrid", semantic_score=0.41, keyword_coverage=1.0)
    assert score_summary(hybrid) == "similarity 0.41 · keyword match 100%"
    bm25 = RetrievalResult(chunk, 2.5, "bm25", keyword_score=2.5)
    assert score_summary(bm25) == "bm25 score 2.50"
