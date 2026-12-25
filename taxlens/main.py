"""FastAPI application factory.

Run locally:  uv run uvicorn taxlens.main:app --reload   ->  http://localhost:8000/docs
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from taxlens import __version__
from taxlens.api.errors import install_error_handlers
from taxlens.api.middleware import BodySizeLimitMiddleware, RequestIdMiddleware
from taxlens.api.ratelimit import install_rate_limits
from taxlens.api.routes import admin, ask, auth, calculate, health, ingest, redact, review
from taxlens.config import settings
from taxlens.logging_config import configure_logging
from taxlens.observability.tracing import setup_tracing
from taxlens.warmup import start_warm_up


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if settings.warm_up:
        start_warm_up()  # in the background: the port opens, and /health answers, at once
    yield


def create_app() -> FastAPI:
    configure_logging()
    setup_tracing()  # no-op without PHOENIX_COLLECTOR_ENDPOINT
    app = FastAPI(
        title="TaxLens",
        version=__version__,
        lifespan=lifespan,
        description=(
            "Tax & legal document assistant for Indian tax law. "
            "Cited answers, document review and PII masking."
        ),
    )
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_middleware(RequestIdMiddleware)  # added last, so outermost: the 413 has an id too
    install_error_handlers(app)
    install_rate_limits(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(ask.router)
    app.include_router(calculate.router)
    app.include_router(redact.router)
    app.include_router(ingest.router)
    app.include_router(review.router)
    app.include_router(admin.router)
    return app


app = create_app()
