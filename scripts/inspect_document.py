"""Show how a document is ingested and chunked.

Usage:
    python scripts/inspect_document.py path/to/file.pdf [--chunks 3] [--chunk-size 800]

Useful for checking extraction quality on your own files and for choosing
chunk sizes: try a few values and see how passages are split.
"""

import argparse
import sys

from rag_platform.config import get_settings
from rag_platform.ingestion import DocumentParseError, DocumentValidationError, load_file
from rag_platform.processing import chunk_document


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="PDF or TXT file to inspect")
    parser.add_argument("--chunks", type=int, default=3, help="number of chunks to print")
    parser.add_argument("--chunk-size", type=int, help="override RAG_CHUNK_SIZE")
    parser.add_argument("--chunk-overlap", type=int, help="override RAG_CHUNK_OVERLAP")
    args = parser.parse_args()

    overrides = {
        k: v
        for k, v in {"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap}.items()
        if v is not None
    }
    settings = get_settings().model_copy(update=overrides)

    try:
        doc = load_file(args.path, settings)
    except (DocumentValidationError, DocumentParseError) as exc:
        print(f"Rejected: {exc}", file=sys.stderr)
        return 1

    chunks = chunk_document(doc, settings)
    sizes = [len(c.text) for c in chunks] or [0]

    print(f"File:        {doc.filename} ({doc.file_type})")
    print(f"Document ID: {doc.doc_id}")
    print(f"Pages:       {doc.page_count}  |  characters: {doc.char_count:,}")
    size, overlap = settings.chunk_size, settings.chunk_overlap
    print(f"Chunks:      {len(chunks)}  (size {size}, overlap {overlap})")
    print(f"Chunk chars: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}")
    for chunk in chunks[: args.chunks]:
        print(f"\n--- {chunk.chunk_id} (page {chunk.page_number}, {len(chunk.text)} chars) ---")
        print(chunk.text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
