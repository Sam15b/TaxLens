"""Password hashing and JWT helpers (taxlens/security/auth.py)."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr, ValidationError

from taxlens.config import Settings, settings
from taxlens.security.auth import (
    REQUIRED_CLAIMS,
    InvalidTokenError,
    create_access_token,
    decode_token,
    hash_password,
    verify_password,
)


def _sign(claims: dict, secret: str | None = None) -> str:
    key = secret or settings.jwt_secret.get_secret_value()
    return jwt.encode(claims, key, algorithm="HS256")


def _claims(**overrides: object) -> dict:
    now = datetime.now(UTC)
    claims = {
        "sub": "user-1",
        "scopes": ["ask"],
        "ws": ["ws-a"],
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "jti": "token-1",
    }
    claims.update(overrides)
    return claims


def test_password_hash_is_argon2_and_verifies() -> None:
    h = hash_password("correct horse")
    assert h.startswith("$argon2id$") and "correct horse" not in h
    assert verify_password("correct horse", h)
    assert not verify_password("Correct horse", h)
    assert hash_password("correct horse") != h  # salted


def test_a_malformed_hash_is_a_mismatch() -> None:
    assert not verify_password("pw", "not-a-hash")
    assert not verify_password("pw", "")


def test_token_round_trip_has_every_claim() -> None:
    token = create_access_token("user-1", ["review", "ask", "ask"], ["ws-a", "ws-b", "ws-a"])
    claims = decode_token(token)
    assert set(REQUIRED_CLAIMS) <= set(claims)
    assert claims["sub"] == "user-1"
    assert claims["scopes"] == ["ask", "review"]
    assert claims["ws"] == ["ws-a", "ws-b"]
    assert claims["exp"] - claims["iat"] == settings.jwt_expire_minutes * 60


def test_every_token_has_its_own_jti() -> None:
    a, b = (decode_token(create_access_token("u", ["ask"], [])) for _ in range(2))
    assert a["jti"] != b["jti"]


def test_an_expired_token_is_rejected() -> None:
    old = datetime.now(UTC) - timedelta(hours=2)
    token = create_access_token("user-1", ["ask"], [], now=old)
    with pytest.raises(InvalidTokenError, match="expired"):
        decode_token(token)


def test_a_wrong_signature_is_rejected() -> None:
    forged = _sign(_claims(scopes=["admin"]), secret="another-secret-of-at-least-32-bytes!!")
    with pytest.raises(InvalidTokenError, match="Signature"):
        decode_token(forged)


def test_a_tampered_payload_is_rejected() -> None:
    header, _, signature = create_access_token("user-1", ["ask"], []).split(".")
    payload = jwt.utils.base64url_encode(b'{"sub":"user-1","scopes":["admin"]}').decode()
    with pytest.raises(InvalidTokenError):
        decode_token(f"{header}.{payload}.{signature}")


def test_the_none_algorithm_is_rejected() -> None:
    unsigned = jwt.encode(_claims(), key=None, algorithm="none")
    with pytest.raises(InvalidTokenError):
        decode_token(unsigned)


@pytest.mark.parametrize("claim", REQUIRED_CLAIMS)
def test_a_missing_claim_is_rejected(claim: str) -> None:
    claims = _claims()
    del claims[claim]
    with pytest.raises(InvalidTokenError):
        decode_token(_sign(claims))


@pytest.mark.parametrize("bad", [{"scopes": "ask"}, {"ws": "ws-a"}, {"scopes": [1]}])
def test_list_claims_must_be_lists_of_strings(bad: dict) -> None:
    with pytest.raises(InvalidTokenError):
        decode_token(_sign(_claims(**bad)))


def test_garbage_is_an_invalid_token() -> None:
    with pytest.raises(InvalidTokenError):
        decode_token("not.a.jwt")


@pytest.mark.parametrize("secret", ["change-me", "short-but-not-default"])
def test_prod_refuses_a_weak_jwt_secret(secret: str) -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(_env_file=None, app_env="prod", jwt_secret=SecretStr(secret))  # type: ignore[call-arg]


def test_prod_accepts_a_long_random_secret() -> None:
    s = Settings(_env_file=None, app_env="prod", jwt_secret=SecretStr("x" * 48))  # type: ignore[call-arg]
    assert s.app_env == "prod"
