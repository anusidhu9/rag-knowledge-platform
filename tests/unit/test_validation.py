import pytest

from rag_platform.ingestion import DocumentValidationError, safe_filename, validate_upload


def test_accepts_valid_pdf(make_pdf, settings):
    assert validate_upload("report.PDF", make_pdf(["hello"]), settings) == "pdf"


def test_accepts_valid_txt(settings):
    assert validate_upload("notes.txt", b"plain text", settings) == "txt"


@pytest.mark.parametrize("name", ["image.png", "script.exe", "doc.docx", "noextension"])
def test_rejects_unsupported_extensions(name, settings):
    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        validate_upload(name, b"data", settings)


def test_rejects_empty_file(settings):
    with pytest.raises(DocumentValidationError, match="empty"):
        validate_upload("empty.txt", b"", settings)


def test_rejects_oversized_file(settings):
    too_big = b"a" * (settings.max_upload_mb * 1024 * 1024 + 1)
    with pytest.raises(DocumentValidationError, match="limit is 1 MB"):
        validate_upload("big.txt", too_big, settings)


def test_rejects_fake_pdf(settings):
    """A renamed non-PDF must be caught by its content, not just its extension."""
    with pytest.raises(DocumentValidationError, match="not a valid PDF"):
        validate_upload("fake.pdf", b"MZ\x90\x00 this is an exe", settings)


def test_rejects_binary_disguised_as_txt(settings):
    with pytest.raises(DocumentValidationError, match="binary"):
        validate_upload("fake.txt", b"\x89PNG\r\n\x1a\n\x00\x00", settings)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\My Report (v2).PDF", "My_Report_v2.pdf"),
        ("..pdf", "document.pdf"),
        (".txt", "document.txt"),
    ],
)
def test_safe_filename(raw, expected):
    assert safe_filename(raw) == expected
