"""Client documents: ``POST /ingest``, ``GET /documents/{id}`` and ``DELETE /documents/{id}``
(docs/05-api-reference.md § 5.3).

Every route here needs the ``ingest`` scope and an ``X-Workspace-Id`` the caller is a member of,
and only ever touches that workspace: a document of another workspace is a plain 404, so the
answer doesn't reveal that it exists.

``POST /ingest`` checks size, magic bytes and the length of the file name (which is used for
nothing else: not stored, not logged, never part of a path), derives the document id from the
workspace and the file's sha256 (so a re-upload is a point read, and a duplicate), uploads the file
to ``workspaces/{ws}/{doc_id}.pdf``, creates the document as ``queued`` and enqueues
``{workspace_id, document_id}`` for the worker. Indexing (and PII masking) happens there, and so
does opening the PDF: a hostile file meets the parser in the worker, never in the API. A
password-protected or overlong PDF is accepted here and ends ``failed``, with the reason in
``error``.
"""

import hashlib
import logging
from typing import Annotated, BinaryIO

from fastapi import APIRouter, Depends, File, Form, Path, Response, Security, UploadFile

from taxlens.api.deps import (
    CurrentUser,
    audit_event,
    get_blob_store,
    get_current_user,
    get_ingest_queue,
    get_repository,
    get_vector_store,
    get_workspace,
)
from taxlens.api.errors import ApiError
from taxlens.api.schemas import DocTypeIn, DocumentOut, ErrorResponse, IngestResponse
from taxlens.config import settings
from taxlens.retrieval.base import VectorStore
from taxlens.security.audit import AuditRecord
from taxlens.storage.base import AlreadyExistsError, Repository
from taxlens.storage.blob import BlobStore
from taxlens.storage.models import PUBLIC_WORKSPACE_ID, Document
from taxlens.storage.purge import purge_document
from taxlens.storage.queue import IngestQueue

log = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
MAX_FILENAME = 255  # what file systems allow; a longer one is an attack or a broken client
NOT_QUEUED = "The document could not be queued for indexing; upload it again"

router = APIRouter(tags=["documents"])

DocumentId = Annotated[str, Path(min_length=1, max_length=64)]


def blob_path_for(workspace_id: str, document_id: str) -> str:
    return f"workspaces/{workspace_id}/{document_id}.pdf"


def read_upload(file: BinaryIO, max_bytes: int) -> bytes:
    """The upload's bytes, or 413 as soon as it is larger than ``max_bytes``."""
    data = file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ApiError(413, "payload_too_large", f"Upload larger than {settings.max_upload_mb} MB")
    return data


def check_filename(name: str | None) -> None:
    if len(name or "") > MAX_FILENAME:
        raise ApiError(400, "bad_request", f"File name longer than {MAX_FILENAME} characters")


def check_pdf(data: bytes) -> None:
    if not data:
        raise ApiError(400, "empty_file", "The uploaded file is empty")
    if not data.startswith(PDF_MAGIC):  # the bytes, not the file name or the Content-Type
        raise ApiError(415, "unsupported_media_type", "Only PDF files can be ingested")


@router.post(
    "/ingest",
    status_code=202,
    response_model=IngestResponse,
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Empty file, bad name, or client document for public",
        },
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `ingest` scope, or not a member"},
        413: {"model": ErrorResponse, "description": "Larger than `MAX_UPLOAD_MB`"},
        415: {"model": ErrorResponse, "description": "Not a PDF (by its magic bytes)"},
        503: {"model": ErrorResponse, "description": "The ingest queue is unavailable"},
    },
)
def ingest(
    audit: Annotated[AuditRecord, Depends(audit_event("ingest"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ingest"])],
    workspace_id: Annotated[str, Security(get_workspace, scopes=["ingest"])],
    file: Annotated[UploadFile, File(description="The PDF to index")],
    repo: Annotated[Repository, Depends(get_repository)],
    blobs: Annotated[BlobStore, Depends(get_blob_store)],
    queue: Annotated[IngestQueue, Depends(get_ingest_queue)],
    doc_type: Annotated[DocTypeIn, Form()] = "client_doc",
    title: Annotated[str | None, Form(min_length=1, max_length=200)] = None,
) -> IngestResponse:
    """Upload a PDF; it is indexed asynchronously. Poll ``GET /documents/{id}`` for the status.

    The same file uploaded to the same workspace again returns the existing document with
    ``duplicate: true``; if that one had ``failed``, it is queued again."""
    audit.workspace_id = workspace_id
    if workspace_id == PUBLIC_WORKSPACE_ID:
        if "admin" not in user.scopes:  # everyone searches it: only admins add to it
            raise ApiError(403, "insufficient_scope", "Adding to the public corpus needs `admin`")
        if doc_type == "client_doc":
            raise ApiError(400, "bad_request", "Client documents don't belong in the public corpus")
    check_filename(file.filename)
    data = read_upload(file.file, settings.max_upload_mb * 1024 * 1024)
    check_pdf(data)

    sha256 = hashlib.sha256(data).hexdigest()
    doc = Document.new(
        workspace_id=workspace_id,
        sha256=sha256,
        blob_path="",
        doc_type=doc_type,
        title=title,
    )
    doc.blob_path = blob_path_for(workspace_id, doc.id)
    audit.resource_id = doc.id
    audit.request_hash = sha256  # of the file: identifies it without storing anything from it

    existing = repo.get_document(workspace_id, doc.id)
    if existing is not None and existing.status != "failed":
        return IngestResponse(document_id=existing.id, status=existing.status, duplicate=True)

    blobs.upload(doc.blob_path, data)
    if existing is not None:  # it failed before: try again with the same id
        repo.update_document(workspace_id, doc.id, status="queued", error=None)
    else:
        try:
            repo.create_document(doc)
        except AlreadyExistsError:  # the same file, uploaded at the same moment
            same = repo.get_document(workspace_id, doc.id)
            status = same.status if same is not None else "queued"
            return IngestResponse(document_id=doc.id, status=status, duplicate=True)
    try:
        queue.enqueue({"workspace_id": workspace_id, "document_id": doc.id})
    except Exception:
        log.exception("could not enqueue document %s", doc.id)
        repo.update_document(workspace_id, doc.id, status="failed", error=NOT_QUEUED)
        raise ApiError(503, "queue_unavailable", NOT_QUEUED) from None
    return IngestResponse(document_id=doc.id, status="queued", duplicate=existing is not None)


@router.get(
    "/documents/{document_id}",
    response_model=DocumentOut,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `ingest` scope, or not a member"},
        404: {"model": ErrorResponse, "description": "No such document in this workspace"},
    },
)
def get_document(
    document_id: DocumentId,
    audit: Annotated[AuditRecord, Depends(audit_event("read_document"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ingest"])],
    workspace_id: Annotated[str, Security(get_workspace, scopes=["ingest"])],
    repo: Annotated[Repository, Depends(get_repository)],
) -> DocumentOut:
    """The document's indexing status: ``queued → processing → indexed`` (or ``failed`` /
    ``needs_ocr``), with its chunk, masked-PII and suspicious-chunk counts."""
    audit.workspace_id = workspace_id
    audit.resource_id = document_id
    document = repo.get_document(workspace_id, document_id)
    if document is None:
        raise ApiError(404, "not_found", "No such document in this workspace")
    return DocumentOut(document_id=document.id, **document.model_dump(exclude={"id"}))


@router.delete(
    "/documents/{document_id}",
    status_code=204,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid or expired token"},
        403: {"model": ErrorResponse, "description": "No `ingest` scope, or not a member"},
        404: {"model": ErrorResponse, "description": "No such document in this workspace"},
    },
)
def delete_document(
    document_id: DocumentId,
    audit: Annotated[AuditRecord, Depends(audit_event("delete_document"))],
    user: Annotated[CurrentUser, Security(get_current_user, scopes=["ingest"])],
    workspace_id: Annotated[str, Security(get_workspace, scopes=["ingest"])],
    repo: Annotated[Repository, Depends(get_repository)],
    store: Annotated[VectorStore, Depends(get_vector_store)],
    blobs: Annotated[BlobStore, Depends(get_blob_store)],
) -> Response:
    """Delete the document's chunks (in this workspace's namespace), then its blob, then its
    repository item. The audit row records who deleted what and is never deleted itself."""
    audit.workspace_id = workspace_id
    audit.resource_id = document_id
    document = repo.get_document(workspace_id, document_id)
    if document is None:
        raise ApiError(404, "not_found", "No such document in this workspace")
    purge_document(document, repo=repo, store=store, blobs=blobs)
    return Response(status_code=204)
