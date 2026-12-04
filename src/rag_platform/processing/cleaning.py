"""Text cleaning for extracted document text.

PDF text extraction is messy: words are broken across lines with hyphens,
every visual line ends in a newline, and ligatures like "ﬁ" appear as single
characters. Cleaning matters because both embeddings and keyword search work
better on normal, continuous prose.

Cleaning is deliberately conservative: we fix layout artifacts but never
remove words, so nothing a user might search for is lost.
"""

import re
import unicodedata

# Control characters except tab (\t) and newline (\n).
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# "exam-\nple" -> "example": a hyphen at a line end followed by a lowercase letter.
_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-z])")
# A single newline inside a paragraph (not part of a blank-line paragraph break).
_SOFT_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize extracted text into clean paragraphs separated by blank lines."""
    # NFKC turns compatibility characters into plain ones: "ﬁ" -> "fi", non-breaking space -> " ".
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)

    # Trim each line so whitespace-only lines become truly blank (paragraph breaks).
    text = "\n".join(line.strip() for line in text.split("\n"))

    text = _HYPHEN_BREAK.sub(r"\1", text)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    text = _SOFT_NEWLINE.sub(" ", text)  # re-join lines that belong to the same paragraph
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()
