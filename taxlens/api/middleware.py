"""Request ids and the request size limit, as pure ASGI middleware rather than
``BaseHTTPMiddleware``: neither buffers a body.

Request ids: every response carries an ``X-Request-Id`` header (docs/05-api-reference.md).

A caller's own id is kept when it looks like an id (letters, digits, ``.``, ``_``, ``-``; at most
64 characters), so a gateway's id flows through; anything else is replaced with a fresh one, so a
header can't inject text into logs. The id is on ``request.state.request_id`` and in
``current_request_id()`` for the rest of the request (error envelopes, spans).

Size limit: FastAPI reads the whole body, spooling uploads to disk, **before** it runs the auth
dependencies, so without a limit here anyone could fill the disk without a token. The route's own
check (``read_upload``) is exact and audited; this one only stops what is far over.
"""

import re
import uuid
from contextvars import ContextVar

from fastapi import HTTPException, Request
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from taxlens.api.errors import error_response
from taxlens.config import settings

REQUEST_ID_HEADER = "X-Request-Id"
_VALID_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def current_request_id() -> str | None:
    return _request_id.get()


def _request_id_for(incoming: str | None) -> str:
    if incoming and _VALID_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _request_id_for(Headers(scope=scope).get(REQUEST_ID_HEADER))
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        token = _request_id.set(request_id)
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _request_id.reset(token)


MULTIPART_OVERHEAD = 1024 * 1024  # boundaries and the other form fields around the file
TOO_LARGE = "Request body too large"


class BodySizeLimitMiddleware:
    """413 for a body over ``MAX_UPLOAD_MB`` (plus 1 MB for the form around the file): at once
    when the ``Content-Length`` says so, else as soon as that many bytes have arrived."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = settings.max_upload_mb * 1024 * 1024 + MULTIPART_OVERHEAD
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and int(declared) > limit:
            response = error_response(413, "payload_too_large", TOO_LARGE, Request(scope))
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:  # FastAPI re-raises an HTTPException from the body as it is
                raise HTTPException(413, TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)
