"""Rate limits for the routes worth abusing (docs/07-security-compliance.md § 7.4).

| route            | per minute (setting)          | counted per             |
|------------------|-------------------------------|-------------------------|
| ``/ask``         | 30 (``RATE_LIMIT_ASK``)       | user: each call costs LLM quota |
| ``/review``      | 10 (``RATE_LIMIT_REVIEW``)    | user: several LLM calls |
| ``/auth/token``  | 5 (``RATE_LIMIT_LOGIN``)      | client IP: password guessing |

Over the limit is a 429 in the shared error envelope with a ``Retry-After`` header. It is a moving
window: never more than N calls in any 60 seconds. Counters live in this process's memory, which
is exact while the API runs as one replica (``--max-replicas 1`` in infra/deploy.sh); with N
replicas the real limit is up to N times higher, and slowapi's ``storage_uri`` would then have to
point at a shared Redis.

Usage, under the router decorator, on a route that takes ``request: Request``::

    @limiter.limit(lambda: per_minute(settings.rate_limit_ask))

The check runs when the route function is called, so after the auth dependencies: the user id is
one the token proved, and a request refused with 401/403/422 doesn't count.
"""

import ipaddress
import math
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from taxlens.api.errors import error_response
from taxlens.config import settings

RATE_LIMITED = "Too many requests; try again later"


def client_ip(request: Request) -> str:
    """The caller's address: the TCP peer, or behind ``TRUSTED_PROXY_HOPS`` proxies the
    ``X-Forwarded-For`` entry that many from the **right**.

    Each proxy appends the address it saw, so only the entries our own proxies added can be
    trusted; everything left of them is whatever the caller sent. With 0 hops the header is
    ignored. An IPv6 caller is its /64, the block a single customer gets."""
    address = request.client.host if request.client else "unknown"
    if hops := settings.trusted_proxy_hops:
        forwarded = ",".join(request.headers.getlist("x-forwarded-for")).split(",")
        if len(forwarded) >= hops:
            address = forwarded[-hops].strip() or address
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


def rate_limit_key(request: Request) -> str:
    """The signed-in user (set by ``get_current_user``), else the client address."""
    user_id = getattr(request.state, "user_id", None)
    return f"user:{user_id}" if user_id else f"ip:{client_ip(request)}"


def per_minute(calls: int) -> str:
    return f"{calls}/minute"


limiter = Limiter(key_func=rate_limit_key, strategy="moving-window")


def _retry_after(request: Request) -> int:
    """Whole seconds until the oldest counted call leaves the window, at least 1."""
    item, args = request.state.view_rate_limit
    return max(1, math.ceil(limiter.limiter.get_window_stats(item, *args).reset_time - time.time()))


def install_rate_limits(app: FastAPI) -> None:
    app.state.limiter = limiter  # where slowapi looks for it

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        headers = {"Retry-After": str(_retry_after(request))}
        return error_response(429, "rate_limited", RATE_LIMITED, request, headers)
