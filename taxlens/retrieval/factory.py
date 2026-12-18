"""The configured vector store (``VECTOR_BACKEND``).

Qdrant and Oracle need their optional clients: ``uv sync --extra extensions``
(docs/09-extensions.md § 9.1). Neither is in the Docker image.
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
        case "oracle":
            try:
                from taxlens.retrieval.oracle_store import OracleStore
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "VECTOR_BACKEND=oracle needs python-oracledb: uv sync --extra extensions"
                ) from exc
            return OracleStore.from_settings()
    raise NotImplementedError(f"vector backend {settings.vector_backend!r} is not built yet")
