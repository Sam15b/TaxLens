# Three stages: only the venv and the models are copied into the final image, so uv and its
# download cache (a second copy of every package) are not in what Azure pulls on a cold start.

# ── 1) dependencies ─────────────────────────────────────────────────
FROM python:3.12-slim AS deps
# Pin a specific uv version tag once the project stabilises
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
# Compiled now, or every cold start compiles what it imports. Link mode "copy" because nltk refuses
# hard-linked data files (see pyproject.toml).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /app
# Uses the lockfile when present. The project itself is code under /app, imported from the working
# directory, so it is not installed into the venv.
COPY pyproject.toml .python-version uv.lock* ./
RUN if [ -f uv.lock ]; then uv sync --frozen --no-dev --no-install-project; \
    else uv sync --no-dev --no-install-project; fi

# ── 2) embedding models ─────────────────────────────────────────────
# Baked in, so containers never download them at startup. Keep the names in step with
# taxlens/config.py. Their own stage: they are fetched again only when the dependencies change.
FROM deps AS models
RUN .venv/bin/python -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/.models'); \
SparseTextEmbedding('prithivida/Splade_PP_en_v1', cache_dir='/app/.models')"

# ── 3) the image ────────────────────────────────────────────────────
FROM python:3.12-slim

# WARM_UP: the API loads its models as soon as it starts, not on the first request
ENV PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/app/.models \
    PYTHONUNBUFFERED=1 \
    WARM_UP=true

WORKDIR /app

# The app user owns only what it writes: the SQLite volume and the model cache. Everything else
# stays root-owned and read-only (and no `chown -R` layer duplicates the venv in the image).
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/var \
    && chown appuser /app/var

COPY --from=models --chown=appuser /app/.models ./.models
COPY --from=deps /app/.venv ./.venv

# The Container Apps indexer job's command (infra/deploy.sh). `az containerapp job create --args`
# can't pass values that start with "-", so the job runs this launcher, which needs none.
RUN printf '#!/bin/sh\nexec python -m taxlens.worker.indexer --once "$@"\n' \
        > /usr/local/bin/taxlens-indexer \
    && chmod 755 /usr/local/bin/taxlens-indexer

# Application code (root-owned, read-only for the app user), compiled like the dependencies: the
# app user can't write __pycache__ here, so it would be compiled again on every start.
COPY taxlens ./taxlens
COPY migrations ./migrations
COPY data/sources.yaml ./data/sources.yaml
COPY alembic.ini ./
# Operator scripts: `docker compose exec api python -m scripts.create_user ...` (smoke test, setup)
COPY scripts/create_user.py scripts/init_cosmos.py ./scripts/
RUN python -m compileall -q taxlens migrations scripts

USER appuser

EXPOSE 8000
# docker-compose.yml runs migrations first for the SQLite stack; in Azure (Cosmos DB) there are none.
CMD ["uvicorn", "taxlens.main:app", "--host", "0.0.0.0", "--port", "8000"]
