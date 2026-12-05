"""Cosmos DB specifics the shared contract tests can't see (run on the in-memory fake)."""

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from azure.cosmos.exceptions import CosmosResourceExistsError

from taxlens.config import settings
from taxlens.storage import cosmos_repo
from taxlens.storage.base import AlreadyExistsError
from taxlens.storage.cosmos_repo import (
    CONTAINERS,
    DOCUMENTS,
    CosmosRepository,
    email_claim_id,
    to_item,
    upgrade_item,
)
from taxlens.storage.factory import get_repository
from taxlens.storage.models import AuditEvent, Document, Membership, User, Workspace
from tests.fakes import FakeCosmosDatabase


@pytest.fixture
def db() -> FakeCosmosDatabase:
    return FakeCosmosDatabase()


@pytest.fixture
def repo(db: FakeCosmosDatabase) -> CosmosRepository:
    return CosmosRepository(db)  # type: ignore[arg-type]


def _seed(repo: CosmosRepository) -> tuple[User, Workspace, Document]:
    user = User(email="a@example.com", password_hash="h")
    ws = Workspace(name="A")
    repo.create_user(user)
    repo.create_workspace(ws)
    repo.add_member(Membership(user_id=user.id, workspace_id=ws.id))
    doc = Document.new(
        workspace_id=ws.id,
        sha256=hashlib.sha256(b"f").hexdigest(),
        blob_path="p",
        doc_type="client_doc",
    )
    repo.create_document(doc)
    return user, ws, doc


def test_layout_partitions_tenant_data_by_workspace() -> None:
    assert CONTAINERS["documents"] == "/workspace_id"
    assert CONTAINERS["audit_log"] == "/workspace_id"
    assert CONTAINERS["memberships"] == "/user_id"


def test_request_path_never_queries_across_partitions(
    repo: CosmosRepository, db: FakeCosmosDatabase
) -> None:
    user, ws, doc = _seed(repo)
    # what an authenticated request, the worker and the admin routes do
    repo.get_user(user.id)
    repo.get_user_by_email(user.email)
    repo.memberships_for(user.id)
    repo.get_document(ws.id, doc.id)
    repo.update_document(ws.id, doc.id, status="indexed", pii_entities_masked=2)
    repo.list_documents(ws.id)
    repo.append_audit(AuditEvent(workspace_id=ws.id, action="ask"))
    repo.list_audit(ws.id)
    repo.delete_document(ws.id, doc.id)

    assert {name: c.cross_partition_queries for name, c in db.containers.items()} == dict.fromkeys(
        CONTAINERS, 0
    )


def test_delete_workspace_fans_out_over_memberships_only(
    repo: CosmosRepository, db: FakeCosmosDatabase
) -> None:
    _, ws, _ = _seed(repo)
    assert repo.delete_workspace(ws.id) is True
    fan_outs = {n: c.cross_partition_queries for n, c in db.containers.items()}
    assert fan_outs == {**dict.fromkeys(CONTAINERS, 0), "memberships": 1}


def test_timestamps_are_fixed_width_so_they_sort_as_text() -> None:
    whole = datetime(2026, 12, 5, 10, 0, 5, tzinfo=UTC)
    later = datetime(2026, 12, 5, 10, 0, 5, 500000, tzinfo=UTC)
    a = to_item(AuditEvent(workspace_id="w", action="ask", at=whole))["at"]
    b = to_item(AuditEvent(workspace_id="w", action="ask", at=later))["at"]
    assert (a, b) == ("2026-12-05T10:00:05.000000+00:00", "2026-12-05T10:00:05.500000+00:00")
    assert a < b


def test_membership_item_carries_its_cosmos_id() -> None:
    item = to_item(Membership(user_id="u", workspace_id="w"))
    assert item["id"] == "u:w"


def test_email_is_claimed_once_and_released_if_the_user_write_fails(
    repo: CosmosRepository, db: FakeCosmosDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = db.containers["user_emails"]

    def conflict(body: dict[str, object]) -> None:
        raise CosmosResourceExistsError(status_code=409, message="Conflict")

    monkeypatch.setattr(db.containers["users"], "create_item", conflict)
    with pytest.raises(AlreadyExistsError):
        repo.create_user(User(email="b@example.com", password_hash="h"))
    assert claims.partitions.get(email_claim_id("b@example.com"), {}) == {}

    monkeypatch.undo()
    user = User(email="b@example.com", password_hash="h")
    repo.create_user(user)  # the email was released, so it can be used now
    assert repo.get_user_by_email("B@example.com ") == user


def test_claim_without_its_user_resolves_to_nobody(
    repo: CosmosRepository, db: FakeCosmosDatabase
) -> None:
    claim_id = email_claim_id("ghost@example.com")
    db.containers["user_emails"].create_item({"id": claim_id, "user_id": "missing"})
    assert repo.get_user_by_email("ghost@example.com") is None


def test_upgrade_on_read_runs_registered_upgraders(
    repo: CosmosRepository, db: FakeCosmosDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, ws, doc = _seed(repo)

    def v1_to_v2(item: dict[str, object]) -> dict[str, object]:
        return {**item, "title": f"[v2] {item['title'] or 'untitled'}"}

    monkeypatch.setitem(cosmos_repo.UPGRADERS, (DOCUMENTS, 1), v1_to_v2)
    upgraded = repo.get_document(ws.id, doc.id)
    assert upgraded is not None
    assert (upgraded.title, upgraded.schema_version) == ("[v2] untitled", 2)
    assert repo.list_documents(ws.id)[0].schema_version == 2
    assert upgrade_item(DOCUMENTS, {"schema_version": 2}) == {"schema_version": 2}


def test_items_without_new_fields_get_model_defaults(
    repo: CosmosRepository, db: FakeCosmosDatabase
) -> None:
    _, ws, doc = _seed(repo)
    stored = db.containers["documents"].partitions[ws.id][doc.id]
    del stored["pii_entities_masked"]  # an item written before migration 0002's field existed
    loaded = repo.get_document(ws.id, doc.id)
    assert loaded is not None and loaded.pii_entities_masked == 0


# ── factory ──────────────────────────────────────────────────────────
@pytest.fixture
def fresh_factory() -> Iterator[None]:
    get_repository.cache_clear()
    yield
    get_repository.cache_clear()


@pytest.mark.usefixtures("fresh_factory")
def test_factory_needs_an_endpoint_for_cosmos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "db_backend", "cosmos")
    monkeypatch.setattr(settings, "cosmos_endpoint", None)
    with pytest.raises(ValueError, match="COSMOS_ENDPOINT"):
        get_repository()


@pytest.mark.usefixtures("fresh_factory")
def test_factory_uses_the_key_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_connect(cls: type, endpoint: str, database: str, **kwargs: object) -> str:
        calls.append({"endpoint": endpoint, "database": database, **kwargs})
        return "repo"

    monkeypatch.setattr(CosmosRepository, "connect", classmethod(fake_connect))
    monkeypatch.setattr(settings, "db_backend", "cosmos")
    monkeypatch.setattr(settings, "cosmos_endpoint", "https://acct.documents.azure.com:443/")
    monkeypatch.setattr(settings, "cosmos_key", None)
    monkeypatch.setattr(settings, "azure_client_id", "mi-client-id")

    assert get_repository() == "repo"
    assert calls == [
        {
            "endpoint": "https://acct.documents.azure.com:443/",
            "database": settings.cosmos_database,
            "key": None,
            "client_id": "mi-client-id",
        }
    ]
