"""Application settings. This is the ONLY module that reads environment variables.

See docs/02-project-structure.md § 2.3.
"""

from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "groq", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["local", "ci", "prod"] = "local"
    log_level: str = "INFO"
    warm_up: bool = False  # load the models when the API starts; the Docker image turns it on

    # ── LLM (free tiers: Gemini API, Groq; Ollama is local) ──────────
    llm_provider: Provider = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_provider: Provider | None = "groq"
    llm_fallback_model: str = "openai/gpt-oss-120b"
    # The eval judge must differ from both answer models. On Groq each model also has its own daily
    # limit, so fallback answers don't use up the judge's.
    judge_provider: Provider = "groq"
    judge_model: str = "qwen/qwen3.8-27b"
    ollama_base_url: str = "http://localhost:11434"
    google_api_key: SecretStr | None = None  # Gemini API
    groq_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2  # per provider, before the fallback is tried

    # ── Embeddings (local, FastEmbed) ────────────────────────────────
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    sparse_model: str = "prithivida/Splade_PP_en_v1"
    fastembed_cache_path: str = ".models"  # ONNX model files, downloaded on first use
    # ONNX threads per model. None = one per core of the *host*, which a container limited to fewer
    # CPUs spends fighting itself: set it to the CPU limit (infra/deploy.sh does).
    embedding_threads: int | None = Field(default=None, ge=1)

    # ── Chunking (applied at ingestion: re-seed after changing) ──────
    chunk_size: int = 512  # tokens, including the contextual header
    chunk_overlap: int = 64
    contextual_header: bool = True  # "Act | Section 80C: ..." prepended to every chunk

    # ── Vector store (Pinecone Starter plan) ─────────────────────────
    vector_backend: Literal["pinecone", "qdrant", "oracle"] = "pinecone"
    # Passed to the SDK explicitly: values in .env are not exported to the process environment.
    pinecone_api_key: SecretStr | None = None
    pinecone_index: str = "taxlens-dev"
    pinecone_cloud: str = "aws"  # the Starter plan offers one cloud/region
    pinecone_region: str = "us-east-1"
    pinecone_namespace_prefix: str = ""  # CI sets "ci-<run_id>-"
    hybrid_alpha: float = 0.5  # 1 = dense only, 0 = sparse only
    retrieval_k: int = 8
    section_boost: bool = True  # second, section-filtered query merged by RRF
    # Reranking (taxlens/retrieval/rerank.py, experiment E8): the store returns this many
    # candidates, a cross-encoder orders them, and the best RETRIEVAL_K are kept.
    rerank: Literal["none", "pinecone", "local"] = "none"
    rerank_candidates: int = Field(default=20, ge=1, le=100)  # 100 = Pinecone's limit per request
    rerank_local_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # FastEmbed, 80 MB
    rerank_pinecone_model: str = "bge-reranker-v2-m3"  # Starter plan: 500 requests a month
    # Qdrant (docs/09-extensions.md § 9.1): a server URL, or ":memory:" for the in-process mode
    # (one process only, nothing kept: tests and quick demos).
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None  # Qdrant Cloud only; a local server has none
    qdrant_collection: str = "taxlens-chunks"
    qdrant_sparse_model: str = "Qdrant/bm25"  # term frequencies here, IDF on the server
    # Oracle Database Free (docs/09-extensions.md § 9.1): host:port/service of the pluggable DB.
    oracle_dsn: str = "localhost:1521/FREEPDB1"
    oracle_user: str = "taxlens"
    oracle_password: SecretStr = SecretStr("taxlens")  # the local container's; set your own
    oracle_table: str = "chunks"  # created with its indexes on first use (scripts/init_oracle.py)
    oracle_pool_max: int = Field(default=4, ge=1)

    # ── App data: SQLite locally / CI, Cosmos DB (free tier) in Azure ─
    db_backend: Literal["sqlite", "cosmos"] = "sqlite"
    sqlite_path: str = "var/taxlens.db"
    cosmos_endpoint: str | None = None
    cosmos_key: SecretStr | None = None  # emulator only; Azure uses managed identity
    cosmos_database: str = "taxlens"

    # ── Blob + Queue (Azurite locally) ───────────────────────────────
    azure_storage_connection_string: SecretStr | None = None
    azure_storage_account_url: str | None = None
    azure_storage_queue_url: str | None = None
    azure_client_id: str | None = None  # user-assigned managed identity (Container Apps)
    blob_container: str = "documents"
    ingest_queue: str = "ingest-jobs"
    poison_queue: str = "ingest-poison"
    max_upload_mb: int = 25
    max_pdf_pages: int = 1500  # the longest real source, the Income-tax Act, 1961, has 1,098
    # Seconds a received job stays hidden. The worker renews it while it runs, so this is only how
    # long a failed or crashed job waits for its next attempt, not a limit on the work.
    worker_visibility_timeout: int = Field(default=900, ge=30)

    # ── Auth ─────────────────────────────────────────────────────────
    jwt_secret: SecretStr = SecretStr("change-me")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # ── Rate limits (taxlens/api/ratelimit.py): calls per minute ─────
    rate_limit_ask: int = Field(default=30, ge=1)  # per user
    rate_limit_review: int = Field(default=10, ge=1)  # per user
    rate_limit_login: int = Field(default=5, ge=1)  # POST /auth/token, per client IP
    # Reverse proxies in front of the API, i.e. how many X-Forwarded-For entries (from the right)
    # can be trusted. 0 = none, ignore the header; 1 = Azure Container Apps ingress.
    trusted_proxy_hops: int = Field(default=0, ge=0)

    # ── Observability ────────────────────────────────────────────────
    phoenix_collector_endpoint: str | None = "http://localhost:6006/v1/traces"
    langsmith_project: str = "taxlens"
    langsmith_api_key: SecretStr | None = None  # datasets + experiments (free Developer plan)

    @model_validator(mode="after")
    def _real_jwt_secret_in_prod(self) -> "Settings":
        """Anyone who knows the default secret could sign their own admin token."""
        secret = self.jwt_secret.get_secret_value()
        if self.app_env == "prod" and len(secret.encode()) < 32:  # also rejects "change-me"
            raise ValueError("JWT_SECRET must be set to a random value of at least 32 bytes")
        return self


class McpSettings(BaseSettings):
    """The MCP server's settings (taxlens/mcp_server). Separate from ``Settings``: it is a client
    of the API, often on another machine, and needs none of the API's own configuration."""

    model_config = SettingsConfigDict(
        env_prefix="TAXLENS_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    api_url: AnyHttpUrl = AnyHttpUrl("http://localhost:8000")
    service_token: SecretStr  # from scripts/issue_token.py
    workspace_id: str | None = Field(default=None, max_length=64)  # None: the public corpus only


class McpTransportSettings(BaseSettings):
    """How MCP clients reach the MCP server: stdio, or HTTP behind a bearer token of its own."""

    model_config = SettingsConfigDict(
        env_prefix="MCP_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    transport: Literal["stdio", "streamable-http"] = "stdio"
    # What clients send to this server. Not the service token: that one never leaves the server.
    auth_token: SecretStr | None = None
    host: str = "127.0.0.1"
    port: int = Field(default=8090, ge=1, le=65535)

    @model_validator(mode="after")
    def _http_needs_a_token(self) -> "McpTransportSettings":
        """Everyone who reaches the endpoint acts as its service user, so there is no open mode."""
        token = self.auth_token.get_secret_value() if self.auth_token else ""
        if self.transport == "streamable-http" and len(token.encode()) < 32:
            raise ValueError("MCP_AUTH_TOKEN must be a random value of at least 32 bytes")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
