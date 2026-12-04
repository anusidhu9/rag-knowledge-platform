"""Upload validation: reject bad files before any expensive processing.

Checks are ordered cheapest first: name -> size -> content signature.
We check the file's *content*, not only its extension, because a renamed
file (e.g. ``virus.exe`` -> ``notes.pdf``) would pass an extension check.
"""

import re

from rag_platform.config import Settings, get_settings

PDF_SIGNATURE = b"%PDF-"


class DocumentValidationError(ValueError):
    """The uploaded file is not acceptable (wrong type, too large, empty...)."""


def _split_name(filename: str) -> tuple[str, str]:
    """Return (stem, lowercase extension) of the last path component.

    Unlike ``Path.suffix``, this treats ".pdf" and "..pdf" as having a ".pdf" extension.
    """
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if "." not in name:
        return name, ""
    stem, ext = name.rsplit(".", 1)
    return stem, f".{ext.lower()}"


def file_extension(filename: str) -> str:
    """Lowercase extension including the dot, e.g. "Report.PDF" -> ".pdf"."""
    return _split_name(filename)[1]


def safe_filename(filename: str) -> str:
    """Strip directory parts and unusual characters so a name is safe to save to disk.

    >>> safe_filename("../../etc/my report (v2).pdf")
    'my_report_v2.pdf'
    """
    stem, suffix = _split_name(filename)
    suffix = re.sub(r"[^a-z0-9.]", "", suffix)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    if not stem:
        stem = "document"
    return f"{stem}{suffix}"


def validate_upload(filename: str, data: bytes, settings: Settings | None = None) -> str:
    """Validate an uploaded file and return its file type ("pdf" or "txt").

    Raises:
        DocumentValidationError: with a user-friendly message describing the problem.
    """
    settings = settings or get_settings()

    suffix = file_extension(filename)
    if suffix not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise DocumentValidationError(
            f"Unsupported file type '{suffix or '(none)'}'. Allowed: {allowed}."
        )

    if len(data) == 0:
        raise DocumentValidationError("The file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        size_mb = len(data) / (1024 * 1024)
        raise DocumentValidationError(
            f"File is {size_mb:.1f} MB; the limit is {settings.max_upload_mb} MB."
        )

    if suffix == ".pdf":
        if not data.startswith(PDF_SIGNATURE):
            raise DocumentValidationError("File has a .pdf extension but is not a valid PDF.")
        return "pdf"

    # TXT: binary files usually contain NUL bytes, while real text never does.
    if b"\x00" in data[:8192]:
        raise DocumentValidationError("File has a .txt extension but looks like binary data.")
    return "txt"
