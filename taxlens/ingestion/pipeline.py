"""Ingest one document: load → clean → mask → metadata → chunk → embed → upsert, with status
updates.

``ingest_document`` is what the worker runs for each queued document, and what
``scripts/seed_index.py`` runs synchronously for the public corpus. It is idempotent: an
already-indexed document is skipped, and a re-run deletes the document's old chunks (by id
prefix) before upserting, so no stale chunks survive. See docs/04-build-guide.md → "Ingestion
pipeline".

**Client documents are stored masked** (docs/07 § 7.2): their text is masked right after
cleaning, before chunking and embedding, which LlamaIndex traces. That covers every document
outside the public workspace, whatever ``doc_type`` the uploader chose. The placeholder mapping is
dropped: nothing can unmask a stored chunk. Public government documents are not masked.

A document deleted while it is being indexed (``DELETE /documents/{id}``) gets no chunks: the
upsert is skipped, or undone if the delete came in between.

``indexed`` means searchable: Pinecone shows new records a few seconds after it has accepted them,
so the status changes only once every chunk is visible (or ``VISIBLE_TIMEOUT`` has passed).
"""

import logging
import time
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from taxlens.config import settings
from taxlens.ingestion.chunking import chunk_pages
from taxlens.ingestion.cleaning import clean_pages
from taxlens.ingestion.loaders import load_pdf, needs_ocr
from taxlens.ingestion.metadata import extract_metadata
from taxlens.llm.embeddings import embed_texts
from taxlens.retrieval.base import (
    ChunkRecord,
    VectorStore,
    VectorStoreUnavailableError,
    chunk_id,
)
from taxlens.security.injection import is_suspicious
from taxlens.security.pii import get_masker
from taxlens.storage.base import NotFoundError, Repository
from taxlens.storage.models import PUBLIC_WORKSPACE_ID, Document

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data" / "sources.yaml"

# sources.yaml keys copied onto every chunk (``url`` becomes ``source_url``)
_SOURCE_KEYS = ("title", "doc_type", "act", "circular_no", "notification_no", "issued_on", "url")


@cache
def load_sources(path: Path = SOURCES) -> dict[str, dict[str, Any]]:
    """data/sources.yaml as ``{id: entry}``."""
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return {e["id"]: e for e in entries}


def source_metadata(source: dict[str, Any] | None, text: str) -> dict[str, Any]:
    """Chunk metadata: what the text reveals, overridden by the curated sources.yaml entry."""
    meta: dict[str, Any] = dict(extract_metadata(text))
    for key in _SOURCE_KEYS:
        value = (source or {}).get(key)
        if value is not None:
            meta["source_url" if key == "url" else key] = value
    if meta.get("doc_type") == "act" and not (source or {}).get("issued_on"):
        meta.pop("issued_on", None)  # a date found inside an Act's text is not its date
    if isinstance(meta.get("issued_on"), str):
        meta["issued_on"] = date.fromisoformat(meta["issued_on"])
    return meta


def _is_suspicious(doc: Document, text: str, meta: dict[str, Any]) -> bool:
    """Whether what the LLM would see of this chunk (its title and heading too) looks like a prompt
    injection. Such chunks are stored but left out of retrieval."""
    title = meta.get("title") or doc.title or ""
    return is_suspicious("\n".join([title, meta.get("heading") or "", text]))


def _record(doc: Document, text: str, meta: dict[str, Any], vector: list[float]) -> ChunkRecord:
    return ChunkRecord(
        id=chunk_id(doc.id, meta["chunk_no"]),
        workspace_id=doc.workspace_id,
        document_id=doc.id,
        content=text,
        embedding=vector,
        doc_type=meta.get("doc_type") or doc.doc_type,
        act=meta.get("act"),
        section=meta.get("section"),
        heading=meta.get("heading") or None,
        title=meta.get("title") or doc.title,
        circular_no=meta.get("circular_no"),
        notification_no=meta.get("notification_no"),
        issued_on=meta.get("issued_on"),
        page=meta.get("page"),
        source_url=meta.get("source_url"),
        suspicious=_is_suspicious(doc, text, meta),
    )


def local_path(doc: Document) -> Path:
    """The PDF behind a ``blob_path`` that is a local path (absolute or relative to the repository
    root), as ``scripts/seed_index.py`` registers them. The worker downloads blobs instead."""
    path = Path(doc.blob_path)
    path = path if path.is_absolute() else ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"{doc.blob_path} is not a local file")
    return path


PAGE_BREAK = "\n\n\f\n\n"


def must_mask(doc: Document) -> bool:
    """Whether a document's text is masked before it is chunked: every document outside the
    public corpus (a label chosen at upload can't switch masking off), and client documents."""
    return doc.workspace_id != PUBLIC_WORKSPACE_ID or doc.doc_type == "client_doc"


def mask_pages(pages: list[str], title: str | None) -> tuple[list[str], str | None, int]:
    """``(masked pages, masked title, values masked)``.

    The title and the pages are masked as one text, so a value gets the same placeholder
    everywhere in the document (``<IN_PAN_1>`` on page 1 is ``<IN_PAN_1>`` on page 3)."""
    masker = get_masker()
    segments = [title or "", *pages]
    result = masker.mask(PAGE_BREAK.join(segments))
    parts = result.text.split(PAGE_BREAK)
    count = len(result.entities)
    if len(parts) != len(segments):  # a match ran across a page break: mask page by page
        log.warning("masking page by page: placeholders are numbered per page")
        results = [masker.mask(s) for s in segments]
        parts, count = [r.text for r in results], sum(len(r.entities) for r in results)
    return parts[1:], (parts[0] or None) if title else None, count


VISIBLE_TIMEOUT = 60.0
VISIBLE_POLL = 1.0


def wait_until_visible(store: VectorStore, doc: Document, expected: int) -> bool:
    """Whether the store lists all of the document's chunks, asking until ``VISIBLE_TIMEOUT``. A
    store without ``document_count`` (in memory) is consistent at once."""
    count = getattr(store, "document_count", None)
    if count is None:
        return True
    deadline = time.monotonic() + VISIBLE_TIMEOUT
    while True:
        try:
            seen = count(document_id=doc.id, workspace_id=doc.workspace_id)
        except VectorStoreUnavailableError:
            seen = 0  # the chunks are stored: not a reason to index the document again
        if seen >= expected:
            return True
        if time.monotonic() >= deadline:
            log.warning("%s: only %d of %d chunks are visible yet", doc.id, seen, expected)
            return False
        time.sleep(VISIBLE_POLL)


def ingest_document(
    repo: Repository,
    store: VectorStore,
    workspace_id: str,
    document_id: str,
    *,
    source: dict[str, Any] | None = None,
    force: bool = False,
    pdf_path: Path | None = None,
) -> int:
    """Index one document; returns the number of chunks upserted (0 when skipped).

    ``source`` is the document's sources.yaml entry, for the public corpus. ``pdf_path`` is a
    local copy of the file (the worker's blob download); without it ``blob_path`` must be a local
    path. The document ends ``indexed``, ``needs_ocr`` (a scanned PDF, skipped until OCR exists)
    or ``failed`` (the exception is re-raised; an ``UnreadablePdfError`` isn't worth a retry).
    """
    doc = repo.get_document(workspace_id, document_id)
    if doc is None:
        raise LookupError(f"document {document_id} not found in workspace {workspace_id}")
    if doc.status == "indexed" and not force:
        return 0
    repo.update_document(workspace_id, document_id, status="processing", error=None)
    try:
        pages = load_pdf(pdf_path or local_path(doc), max_pages=settings.max_pdf_pages)
        if needs_ocr(pages):
            repo.update_document(
                workspace_id, document_id, status="needs_ocr", chunk_count=0, suspicious_chunks=0
            )
            return 0
        # Low-text pages stay in as blanks, so page numbers in citations stay right.
        cleaned = clean_pages(["" if p.needs_ocr else p.text for p in pages])
        title, masked = doc.title, 0
        if must_mask(doc):
            cleaned, title, masked = mask_pages(cleaned, doc.title)
            doc = doc.model_copy(update={"title": title})  # chunks carry the masked title
        meta = source_metadata(source, "\n".join(cleaned))
        meta.setdefault("doc_type", doc.doc_type)
        meta.setdefault("title", title)
        pieces = chunk_pages(cleaned, meta)
        vectors = embed_texts([text for text, _ in pieces])
        records = [_record(doc, t, m, v) for (t, m), v in zip(pieces, vectors, strict=True)]
        if repo.get_document(workspace_id, document_id) is None:
            log.info("%s was deleted while it was being indexed: nothing stored", document_id)
            return 0
        store.delete_document(document_id=document_id, workspace_id=workspace_id)
        store.upsert(records)
        wait_until_visible(store, doc, len(records))  # too slow: /review checks the count again
        if repo.get_document(workspace_id, document_id) is None:  # deleted during the upsert
            store.delete_document(document_id=document_id, workspace_id=workspace_id)
            log.info("%s was deleted while it was being indexed: chunks removed", document_id)
            return 0
    except Exception as exc:
        _mark_failed(repo, workspace_id, document_id, exc)
        raise
    suspicious = sum(r.suspicious for r in records)
    if suspicious:
        log.warning("%s: %d suspicious chunks kept out of retrieval", document_id, suspicious)
    repo.update_document(
        workspace_id,
        document_id,
        status="indexed",
        chunk_count=len(records),
        suspicious_chunks=suspicious,
        pii_entities_masked=masked,
        dense_model=settings.embedding_model,
        sparse_model=settings.sparse_model,
    )
    log.info("indexed %s: %d chunks", document_id, len(records))
    return len(records)


def _mark_failed(repo: Repository, workspace_id: str, document_id: str, exc: Exception) -> None:
    try:
        repo.update_document(workspace_id, document_id, status="failed", error=str(exc)[:500])
    except NotFoundError:
        pass  # deleted meanwhile: nothing to mark
