"""Every route needs a token except the probes, the login and the API docs (docs/05 § 5.1)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from taxlens.main import create_app

PUBLIC_ROUTES = {("GET", "/health"), ("GET", "/ready"), ("POST", "/auth/token")}

_app = create_app()
# From the OpenAPI spec: included routers are wrapped, so app.routes doesn't list them.
_ROUTES = sorted(
    (method.upper(), path)
    for path, operations in _app.openapi()["paths"].items()
    for method in operations
)


def test_the_public_routes_exist() -> None:
    assert PUBLIC_ROUTES <= set(_ROUTES)


@pytest.mark.parametrize(("method", "path"), [r for r in _ROUTES if r not in PUBLIC_ROUTES])
def test_a_route_without_a_token_is_a_401(api_app: FastAPI, method: str, path: str) -> None:
    r = TestClient(api_app).request(method, path)
    assert r.status_code == 401, f"{method} {path} is reachable without a token"
    assert r.headers["WWW-Authenticate"].startswith("Bearer")


def test_swagger_offers_the_password_flow() -> None:
    schemes = _app.openapi()["components"]["securitySchemes"]
    [flow] = [s["flows"]["password"] for s in schemes.values() if s["type"] == "oauth2"]
    assert flow["tokenUrl"] == "/auth/token"
    assert set(flow["scopes"]) == {"ask", "review", "ingest", "redact", "admin"}
