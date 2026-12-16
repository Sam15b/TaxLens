"""The configured vector store (``VECTOR_BACKEND``). Oracle arrives on day 26.

Qdrant needs the optional client: ``uv sync --extra extensions`` (docs/09-extensions.md § 9.1).
"""

from functools import lru_cache

from taxlens.config import settings
from taxlens.retrieval.base import VectorStore


@lru_cache
def get_vector_store() -> VectorStore:
    match settings.vector_backend:
        case "pinecone":
            from taxlens.retrieval.pinecone_store import PineconeStore

            return PineconeStore.from_settings()
        case "qdrant":
            try:
                from taxlens.retrieval.qdrant_store import QdrantStore
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "VECTOR_BACKEND=qdrant needs qdrant-client: uv sync --extra extensions"
                ) from exc
            return QdrantStore.from_settings()
    raise NotImplementedError(f"vector backend {settings.vector_backend!r} is not built yet")
