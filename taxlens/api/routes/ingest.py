"""Client documents: ``DELETE /documents/{id}`` now; ``POST /ingest`` and ``GET /documents/{id}``
with uploads on day 17 (docs/05-api-reference.md § 5.3).

Every route here needs the ``ingest`` scope and an ``X-Workspace-Id`` the caller is a member of,
and only ever touches that workspace: a document of another workspace is a plain 404, so the
answer doesn't reveal that it exists.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response, Security

from taxlens.api.deps import (
    CurrentUser,
    audit_event,
    get_blob_store,
    get_current_user,
    get_repository,
    get_vector_store,
    get_workspace,
)
from taxlens.api.errors import ApiError
from taxlens.api.schemas import ErrorResponse
from taxlens.retrieval.base import VectorStore
from taxlens.security.audit import AuditRecord
from taxlens.storage.base import Repository
from taxlens.storage.blob import BlobStore
from taxlens.storage.purge import purge_document

router = APIRouter(tags=["documents"])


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
    document_id: Annotated[str, Path(min_length=1, max_length=64)],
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
