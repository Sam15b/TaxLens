"""Error responses in the shared envelope: ``{"error": {"code", "message", "request_id"}}``."""

import logging
from collections.abc import Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from taxlens.api.schemas import ErrorBody, ErrorResponse
from taxlens.llm.providers import ProviderUnavailableError
from taxlens.retrieval.base import VectorStoreUnavailableError

log = logging.getLogger(__name__)

RETRY_AFTER = {"Retry-After": "30"}  # an outage or a free-tier minute quota: worth another try
INTERNAL = "Something went wrong on our side. Quote the request_id if you report it"

_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
}


class ApiError(StarletteHTTPException):
    """An HTTP error with a machine-readable ``code`` for the envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(status_code, detail=message, headers=dict(headers or {}) or None)
        self.code = code


def error_response(
    status: int,
    code: str,
    message: str,
    request: Request,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(
            code=code, message=message, request_id=getattr(request.state, "request_id", None)
        )
    )
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ProviderUnavailableError)
    async def _llm_unavailable(request: Request, exc: ProviderUnavailableError) -> JSONResponse:
        return error_response(503, "llm_unavailable", str(exc), request, RETRY_AFTER)

    @app.exception_handler(VectorStoreUnavailableError)
    async def _search_unavailable(
        request: Request, exc: VectorStoreUnavailableError
    ) -> JSONResponse:
        return error_response(503, "search_unavailable", str(exc), request, RETRY_AFTER)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Starlette runs this one outside every middleware, so the header is set here, and then
        # re-raises: the server logs the traceback. This line ties it to the id the caller has.
        request_id = getattr(request.state, "request_id", None)
        log.error("request %s failed: %s", request_id, type(exc).__name__)
        headers = {"X-Request-Id": request_id} if request_id else None
        return error_response(500, "internal_error", INTERNAL, request, headers)

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default response repeats the rejected input, which may hold PII.
        problems = (f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return error_response(422, "validation_error", "; ".join(problems), request)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Also catches FastAPI's own 401/403 (e.g. a missing bearer token) and routing 404/405s.
        code = getattr(exc, "code", None) or _CODES.get(exc.status_code, "error")
        return error_response(exc.status_code, code, str(exc.detail), request, exc.headers)
