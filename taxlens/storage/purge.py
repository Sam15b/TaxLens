"""Delete a document or a whole workspace everywhere it lives (docs/07 § 7.3).

A document lives in three places: its chunks in the vector store (in its workspace's namespace),
its file in blob storage, and its item in the repository. They are deleted in that order, so a
failure part-way leaves the repository item in place and the delete can simply be retried; the
item is what makes the document visible to the API. Audit rows are never deleted.
"""

from dataclasses import dataclass

from taxlens.retrieval.base import VectorStore
from taxlens.storage.base import Repository
from taxlens.storage.blob import BlobStore
from taxlens.storage.models import PUBLIC_WORKSPACE_ID, Document

PAGE = 500


@dataclass(frozen=True)
class Purged:
    documents: int = 0
    chunks: int = 0
    blobs: int = 0


def purge_document(
    document: Document, *, repo: Repository, store: VectorStore, blobs: BlobStore
) -> Purged:
    """Delete ``document`` (already read from its own workspace) from all three places."""
    chunks = store.delete_document(document_id=document.id, workspace_id=document.workspace_id)
    blob = blobs.delete(document.blob_path)
    repo.delete_document(document.workspace_id, document.id)
    return Purged(documents=1, chunks=chunks, blobs=int(blob))


def purge_workspace(
    workspace_id: str, *, repo: Repository, store: VectorStore, blobs: BlobStore
) -> Purged:
    """Delete a client workspace: its namespace, its blobs, its documents, its memberships and the
    workspace itself. The public corpus can't be deleted this way."""
    if workspace_id == PUBLIC_WORKSPACE_ID:
        raise ValueError("the public corpus is not a client workspace")
    store.delete_namespace(workspace_id)
    documents = blob_count = 0
    while page := repo.list_documents(workspace_id, limit=PAGE):
        for doc in page:
            blob_count += blobs.delete(doc.blob_path)
            repo.delete_document(workspace_id, doc.id)
        documents += len(page)
    repo.delete_workspace(workspace_id)
    return Purged(documents=documents, blobs=blob_count)
