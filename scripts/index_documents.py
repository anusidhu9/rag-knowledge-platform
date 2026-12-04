"""Index documents into the vector store and manage what is stored.

Usage:
    python scripts/index_documents.py add  FILE_OR_FOLDER [...] [--force]
    python scripts/index_documents.py list
    python scripts/index_documents.py search "your question" [--top-k 3] [--mode hybrid]
    python scripts/index_documents.py delete DOC_ID
    python scripts/index_documents.py clear

Folders are scanned (non-recursively) for .pdf and .txt files. Unchanged
documents are skipped automatically, so re-running ``add`` is cheap.
"""

import argparse
import sys
import time
from pathlib import Path

from rag_platform.config import get_settings
from rag_platform.ingestion import DocumentParseError, DocumentValidationError


def _collect_files(paths: list[str], extensions: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in extensions))
        elif path.is_file():
            files.append(path)
        else:
            print(f"  ! not found: {path}", file=sys.stderr)
    return files


def cmd_add(args) -> int:
    from rag_platform.indexing import build_indexer

    settings = get_settings()
    files = _collect_files(args.paths, settings.allowed_extensions)
    if not files:
        print("No PDF or TXT files found.")
        return 1

    print(f"Loading embedding model '{settings.embedding_model}' ...")
    indexer = build_indexer(settings)
    failures = 0
    start = time.perf_counter()
    for path in files:
        try:
            result = indexer.index_file(path, force=args.force)
            print(f"  [{result.status:9}] {path.name}: {result.message}")
        except (DocumentValidationError, DocumentParseError, ValueError) as exc:
            failures += 1
            print(f"  [failed   ] {path.name}: {exc}")
    total = indexer.store.count()
    print(f"Done in {time.perf_counter() - start:.1f}s. Store now holds {total} chunks.")
    return 1 if failures else 0


def cmd_list(args) -> int:
    from rag_platform.indexing import build_vector_store

    docs = build_vector_store().list_documents()
    if not docs:
        print("The index is empty.")
        return 0
    print(f"{'DOC ID':16}  {'PAGES':>5}  {'CHUNKS':>6}  {'INDEXED (UTC)':19}  FILENAME")
    for d in docs:
        when = d.indexed_at[:19]
        print(f"{d.doc_id:16}  {d.page_count:>5}  {d.num_chunks:>6}  {when}  {d.filename}")
    return 0


def cmd_search(args) -> int:
    """Search the index with any retrieval mode and show why each result matched."""
    from rag_platform.retrieval import build_retriever

    retriever = build_retriever(args.mode)
    results = retriever.retrieve(args.query, top_k=args.top_k)
    if not results:
        print("No relevant results (index empty, or nothing passed the relevance filter).")
    for rank, r in enumerate(results, 1):
        c = r.chunk
        signals = [f"{r.retriever} score {r.score:.3f}"]
        if r.semantic_score is not None and r.retriever != "semantic":
            signals.append(f"similarity {r.semantic_score:.3f}")
        if r.keyword_coverage is not None:
            signals.append(f"keyword coverage {r.keyword_coverage:.2f}")
        print()
        print(f"#{rank}  {c.filename}, page {c.page_number}  |  {', '.join(signals)}")
        text = " ".join(c.text.split())
        print(f"    {text[:300]}{'...' if len(text) > 300 else ''}")
    return 0


def cmd_delete(args) -> int:
    from rag_platform.indexing import build_vector_store

    removed = build_vector_store().delete_document(args.doc_id)
    print(f"Removed {removed} chunks." if removed else f"No document with ID '{args.doc_id}'.")
    return 0 if removed else 1


def cmd_clear(args) -> int:
    from rag_platform.indexing import build_vector_store

    if not args.yes and input("Delete ALL indexed documents? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return 1
    build_vector_store().clear()
    print("Index cleared.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage the document index.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add", help="index files or folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--force", action="store_true", help="re-index even if unchanged")
    p.set_defaults(func=cmd_add)

    sub.add_parser("list", help="list indexed documents").set_defaults(func=cmd_list)

    p = sub.add_parser("search", help="search indexed chunks")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument(
        "--mode", choices=("hybrid", "semantic", "bm25", "tfidf"), help="default: settings"
    )
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("delete", help="remove one document")
    p.add_argument("doc_id")
    p.set_defaults(func=cmd_delete)

    p = sub.add_parser("clear", help="remove all documents")
    p.add_argument("--yes", action="store_true", help="skip confirmation")
    p.set_defaults(func=cmd_clear)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
