import pytest

from rag_platform.ingestion import DocumentParseError, load_document, load_file


def test_pdf_pages_keep_their_numbers(make_pdf, settings):
    doc = load_document("guide.pdf", make_pdf(["First page.", "Second page."]), settings)
    assert doc.file_type == "pdf"
    assert doc.page_count == 2
    assert [p.number for p in doc.pages] == [1, 2]
    assert "First page." in doc.pages[0].text
    assert "Second page." in doc.pages[1].text


def test_blank_pages_are_kept_so_numbering_stays_correct(make_pdf, settings):
    doc = load_document("gap.pdf", make_pdf(["Intro", "", "Page three"]), settings)
    assert doc.page_count == 3
    assert "Page three" in doc.pages[2].text


def test_same_content_gives_same_id(make_pdf, settings):
    data = make_pdf(["identical"])
    a = load_document("a.pdf", data, settings)
    b = load_document("renamed.pdf", data, settings)
    assert a.doc_id == b.doc_id
    assert a.content_hash == b.content_hash
    assert len(a.doc_id) == 16


def test_different_content_gives_different_id(make_pdf, settings):
    a = load_document("a.pdf", make_pdf(["one"]), settings)
    b = load_document("a.pdf", make_pdf(["two"]), settings)
    assert a.doc_id != b.doc_id


def test_scanned_pdf_without_text_is_rejected(make_pdf, settings):
    with pytest.raises(DocumentParseError, match="No extractable text"):
        load_document("scan.pdf", make_pdf(["", ""]), settings)


def test_encrypted_pdf_is_rejected(make_pdf, settings):
    with pytest.raises(DocumentParseError, match="password"):
        load_document("secret.pdf", make_pdf(["hidden"], encrypt=True), settings)


def test_corrupted_pdf_is_rejected(settings):
    with pytest.raises(DocumentParseError, match="corrupted"):
        load_document("broken.pdf", b"%PDF-1.7 garbage that is not a pdf", settings)


@pytest.mark.parametrize(
    "data",
    [
        "Café naïve résumé".encode(),
        b"\xef\xbb\xbf" + "Café naïve résumé".encode(),  # UTF-8 with BOM (Notepad)
        "Café naïve résumé".encode("cp1252"),  # legacy Windows encoding
    ],
)
def test_txt_encodings_are_decoded(data, settings):
    doc = load_document("notes.txt", data, settings)
    assert doc.file_type == "txt"
    assert doc.page_count == 1
    assert doc.pages[0].text == "Café naïve résumé"


def test_whitespace_only_txt_is_rejected(settings):
    with pytest.raises(DocumentParseError, match="whitespace"):
        load_document("blank.txt", b"   \n\n  ", settings)


def test_filename_is_sanitized(settings):
    doc = load_document("../../My Notes.txt", b"text", settings)
    assert doc.filename == "My_Notes.txt"


def test_load_file_from_disk(tmp_path, settings):
    path = tmp_path / "disk.txt"
    path.write_text("from disk", encoding="utf-8")
    assert load_file(path, settings).pages[0].text == "from disk"
