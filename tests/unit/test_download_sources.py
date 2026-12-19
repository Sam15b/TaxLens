"""scripts/download_sources.py against a mock transport: no network."""

import hashlib
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts import download_sources as ds

PDF = b"%PDF-1.7\nfake body\n%%EOF\n"
PDF_SHA = hashlib.sha256(PDF).hexdigest()


def no_sleep(_: float) -> None:
    pass


def client_for(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def serve(body: bytes = PDF, status: int = 200) -> tuple[httpx.MockTransport, list[str]]:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status, content=body)

    return httpx.MockTransport(handler), calls


def source(**over: object) -> dict[str, object]:
    return {"id": "doc", "url": "https://example.test/doc.pdf", "sha256": None, **over}


def test_downloads_then_skips_on_second_run(tmp_path: Path) -> None:
    transport, calls = serve()
    with client_for(transport) as c:
        first = ds.process(source(sha256=PDF_SHA), tmp_path, c, update_hashes=False)
        second = ds.process(source(sha256=PDF_SHA), tmp_path, c, update_hashes=False)
    assert (first.status, second.status) == ("downloaded", "skipped")
    assert len(calls) == 1
    assert (tmp_path / "doc.pdf").read_bytes() == PDF


def test_hash_mismatch_is_an_error_and_leaves_no_file(tmp_path: Path) -> None:
    transport, _ = serve()
    with client_for(transport) as c:
        r = ds.process(source(sha256="0" * 64), tmp_path, c, update_hashes=False)
    assert r.status == "mismatch"
    assert not (tmp_path / "doc.pdf").exists()


def test_update_hashes_accepts_new_content(tmp_path: Path) -> None:
    transport, _ = serve()
    with client_for(transport) as c:
        r = ds.process(source(sha256="0" * 64), tmp_path, c, update_hashes=True)
    assert (r.status, r.sha256) == ("downloaded", PDF_SHA)


def test_html_error_page_is_rejected(tmp_path: Path) -> None:
    transport, _ = serve(body=b"<html>blocked</html>")
    with client_for(transport) as c:
        r = ds.process(source(), tmp_path, c, update_hashes=False)
    assert r.status == "failed"
    assert "not a PDF" in r.detail
    assert list(tmp_path.iterdir()) == []


def test_403_is_not_retried(tmp_path: Path) -> None:
    transport, calls = serve(status=403)
    with client_for(transport) as c:
        r = ds.process(source(), tmp_path, c, update_hashes=False, sleep=no_sleep)
    assert r.status == "failed"
    assert len(calls) == 1


def test_5xx_is_retried_with_backoff(tmp_path: Path) -> None:
    transport, calls = serve(status=503)
    with client_for(transport) as c:
        r = ds.process(source(), tmp_path, c, update_hashes=False, sleep=no_sleep)
    assert r.status == "failed"
    assert len(calls) == ds.RETRIES


def test_manual_entries_are_never_fetched(tmp_path: Path) -> None:
    transport, calls = serve()
    with client_for(transport) as c:
        missing = ds.process(source(manual=True), tmp_path, c, update_hashes=False)
        (tmp_path / "doc.pdf").write_bytes(PDF)
        present = ds.process(source(manual=True, sha256=PDF_SHA), tmp_path, c, update_hashes=False)
        wrong = ds.process(source(manual=True, sha256="0" * 64), tmp_path, c, update_hashes=False)
    assert (missing.status, present.status, wrong.status) == ("manual", "skipped", "mismatch")
    assert calls == []
    assert (tmp_path / "doc.pdf").exists()  # a hand-saved file is never deleted


def test_write_hashes_keeps_comments_and_other_entries(tmp_path: Path) -> None:
    y = tmp_path / "sources.yaml"
    y.write_text(
        "# keep me\n- id: a\n  url: u\n  sha256: null\n\n- id: b\n  url: u\n  sha256: null\n",
        encoding="utf-8",
    )
    assert ds.write_hashes(y, {"b": PDF_SHA}) == 1
    text = y.read_bytes().decode()
    assert text.startswith("# keep me\n")
    assert "- id: a\n  url: u\n  sha256: null\n" in text
    assert f"- id: b\n  url: u\n  sha256: {PDF_SHA}\n" in text
    assert "\r\n" not in text


def test_subset_ids_reads_sources_section(tmp_path: Path) -> None:
    y = tmp_path / "subsets.yaml"
    y.write_text("ci: [q001]\nsources:\n  ci: [a, b]\n", encoding="utf-8")
    assert ds.subset_ids("ci", y) == {"a", "b"}
    with pytest.raises(SystemExit):
        ds.subset_ids("nightly", y)


def test_repo_manifest_is_consistent() -> None:
    sources = ds.load_sources()
    ids = {s["id"] for s in sources}
    assert ds.subset_ids("ci") <= ids
    for s in sources:
        assert s["doc_type"] in {"act", "rules", "circular", "notification"}
        assert s["url"].startswith("https://")
        assert s["sha256"] is None or len(s["sha256"]) == 64
    ci = [s for s in sources if s["id"] in ds.subset_ids("ci")]
    assert all(not s.get("manual") and s["sha256"] for s in ci)


# ── servers that leave out their intermediate certificate ──────────────────────


def _chain() -> tuple[str, dict[str, bytes]]:
    """A root, an intermediate and a leaf, each pointing at its issuer by an AIA URL."""
    from datetime import UTC, datetime, timedelta

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding
    from cryptography.x509.oid import AuthorityInformationAccessOID, NameOID

    def name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def cert(subject: str, issuer: str, key: Any, signer: Any, aia: str | None) -> x509.Certificate:
        now = datetime.now(UTC)
        b = (
            x509.CertificateBuilder()
            .subject_name(name(subject))
            .issuer_name(name(issuer))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=1))
        )
        if aia:
            access = x509.AccessDescription(
                AuthorityInformationAccessOID.CA_ISSUERS, x509.UniformResourceIdentifier(aia)
            )
            b = b.add_extension(x509.AuthorityInformationAccess([access]), critical=False)
        return b.sign(signer, hashes.SHA256())

    root_key, mid_key, leaf_key = (ec.generate_private_key(ec.SECP256R1()) for _ in range(3))
    root = cert("Root", "Root", root_key, root_key, None)
    mid = cert("Mid", "Root", mid_key, root_key, "http://aia.test/root.der")
    leaf = cert("leaf.test", "Mid", leaf_key, mid_key, "http://aia.test/mid.der")
    served = {
        "http://aia.test/mid.der": mid.public_bytes(Encoding.DER),
        "http://aia.test/root.der": root.public_bytes(Encoding.DER),
    }
    return leaf.public_bytes(Encoding.PEM).decode(), served


def test_missing_intermediates_are_followed_but_roots_are_not_taken() -> None:
    leaf, served = _chain()
    fetched: list[str] = []

    def get(url: str) -> bytes:
        fetched.append(url)
        return served[url]

    issuers = ds.missing_issuers(leaf, get)
    assert fetched == ["http://aia.test/mid.der", "http://aia.test/root.der"]
    assert len(issuers) == 1 and issuers[0].startswith("-----BEGIN CERTIFICATE-----")


def test_an_incomplete_chain_is_completed_and_the_download_retried(tmp_path: Path) -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
            "unable to get local issuer certificate (_ssl.c:1011)"
        )

    good, calls = serve()
    tries: list[str] = []

    def completing(client: httpx.Client, url: str) -> httpx.Client:
        tries.append(url)
        return client_for(good)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ds, "completing_client", completing)
        r = ds.process(
            source(), tmp_path, client_for(httpx.MockTransport(broken)), False, sleep=no_sleep
        )
    assert r.status == "downloaded"
    assert tries == ["https://example.test/doc.pdf"]  # once: an incomplete chain isn't retried
    assert len(calls) == 1


def test_other_connection_errors_are_not_treated_as_a_missing_intermediate() -> None:
    assert ds.incomplete_chain(httpx.ConnectError("unable to get local issuer certificate"))
    assert not ds.incomplete_chain(httpx.ConnectError("Name or service not known"))
    assert not ds.incomplete_chain(ValueError("unable to get local issuer certificate"))
