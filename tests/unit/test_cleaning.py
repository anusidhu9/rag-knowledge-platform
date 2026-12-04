from rag_platform.processing import clean_text


def test_rejoins_hyphenated_words():
    assert clean_text("informa-\ntion retrieval") == "information retrieval"


def test_keeps_real_hyphens():
    assert clean_text("state-of-the-art model") == "state-of-the-art model"


def test_joins_lines_within_a_paragraph():
    assert clean_text("This sentence\nwraps across\nlines.") == "This sentence wraps across lines."


def test_preserves_paragraph_breaks():
    assert clean_text("Para one.\n\n\n\nPara two.") == "Para one.\n\nPara two."


def test_whitespace_only_lines_count_as_paragraph_breaks():
    assert clean_text("Para one.\n   \nPara two.") == "Para one.\n\nPara two."


def test_normalizes_ligatures_and_special_spaces():
    # "ﬁ" is the "fi" ligature; " " is a non-breaking space.
    assert clean_text("ﬁnal result") == "final result"


def test_removes_control_characters_and_extra_spaces():
    assert clean_text("a\x00b \t\t c\x0c") == "ab c"


def test_normalizes_windows_line_endings():
    assert clean_text("one\r\ntwo\r\n\r\nthree") == "one two\n\nthree"


def test_empty_input():
    assert clean_text("  \n\n ") == ""
