"""Repository on Azure Cosmos DB for NoSQL (free tier), partitioned by workspace.

Layout (docs/01-architecture.md § 1.6). ``CONTAINERS`` is the single source of truth: the emulator
setup (``scripts/init_cosmos.py``) and the deploy script create exactly these containers.

| Container     | Partition key   | Item id                                         |
|---------------|-----------------|-------------------------------------------------|
| users         | /id             | user uuid                                       |
| user_emails   | /id             | sha256(email): claims the email for a user id   |
| workspaces    | /id             | workspace id                                    |
| memberships   | /user_id        | "{user_id}:{workspace_id}"                      |
| documents     | /workspace_id   | uuid5(workspace_id + sha256)                    |
| audit_log     | /workspace_id   | event uuid                                      |

Rules (docs/07-security-compliance.md § 7.3):

- Tenant data (``documents``, ``audit_log``) is only touched with ``partition_key=workspace_id``:
  point reads, patches and single-partition queries.
- Uniqueness comes from item ids, never from unique key policies (the emulator doesn't list
  them): an email is unique because its ``user_emails`` claim item can be created once, and a
  file is unique per workspace because the document id is derived from ``(workspace_id, sha256)``.
- Users are point reads both ways: by id (every authenticated request) and by email (login:
  claim item, then user). The only cross-partition query is the membership clean-up in the
  rare ``delete_workspace``; ``memberships`` holds no tenant documents.
- Document updates use ``patch_item`` with only the changed fields, so the API and the worker
  never overwrite each other's fields.
- Items carry ``schema_version``. ``upgrade_item`` runs registered upgraders on read, so old items
  never need a bulk migration; they take the new shape on their next full write.
- Auth: an account key only for the local emulator, otherwise ``DefaultAzureCredential`` (managed
  identity). With Entra ID the data-plane SDK can't create containers, hence the separate setup.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from typing import Any

from azure.cosmos import ContainerProxy, CosmosClient, DatabaseProxy
from azure.cosmos.exceptions import CosmosResourceExistsError, CosmosResourceNotFoundError
from pydantic import BaseModel

from taxlens.storage.base import (
    UPDATABLE_DOCUMENT_FIELDS,
    AlreadyExistsError,
    NotFoundError,
    check_document_id,
    clamp_limit,
)
from taxlens.storage.models import (
    AuditEvent,
    Document,
    Membership,
    User,
    Workspace,
    iso_timestamp,
    utcnow,
)

log = logging.getLogger(__name__)

USERS, USER_EMAILS, WORKSPACES, MEMBERSHIPS, DOCUMENTS, AUDIT_LOG = (
    "users",
    "user_emails",
    "workspaces",
    "memberships",
    "documents",
    "audit_log",
)


CONTAINERS: dict[str, str] = {
    USERS: "/id",
    USER_EMAILS: "/id",
    WORKSPACES: "/id",
    MEMBERSHIPS: "/user_id",
    DOCUMENTS: "/workspace_id",
    AUDIT_LOG: "/workspace_id",
}
"""Container name -> partition key path."""


def email_claim_id(email: str) -> str:
    """Item id of an email's claim: a hash, because ids can't hold every character emails can."""
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()


# ── schema_version upgrade-on-read ───────────────────────────────────
Upgrader = Callable[[dict[str, Any]], dict[str, Any]]
UPGRADERS: dict[tuple[str, int], Upgrader] = {}
"""``(container, from_version) -> upgrader``. An upgrader takes an item at ``from_version`` and
returns it at ``from_version + 1``. Empty while every item is at version 1: fields added later
with a default (e.g. ``documents.pii_entities_masked``) need no upgrader, the model fills them."""


def upgrade_item(container: str, item: dict[str, Any]) -> dict[str, Any]:
    """Bring a stored item up to the newest schema_version known for its container."""
    version = int(item.get("schema_version", 1))
    while (upgrader := UPGRADERS.get((container, version))) is not None:
        item = upgrader(dict(item))
        version += 1
        item["schema_version"] = version
    return item


def to_item(model: BaseModel) -> dict[str, Any]:
    """A model as a Cosmos item: JSON types, with sortable fixed-width UTC timestamps."""
    item = model.model_dump(mode="json")
    for key, value in model.model_dump().items():
        if isinstance(value, datetime):
            item[key] = iso_timestamp(value)
    return item


class CosmosRepository:
    def __init__(self, database: DatabaseProxy, client: CosmosClient | None = None) -> None:
        """Use ``from_settings`` or ``connect``; this takes a database for tests and scripts."""
        self._client = client
        self.users = database.get_container_client(USERS)
        self.user_emails = database.get_container_client(USER_EMAILS)
        self.workspaces = database.get_container_client(WORKSPACES)
        self.memberships = database.get_container_client(MEMBERSHIPS)
        self.documents = database.get_container_client(DOCUMENTS)
        self.audit = database.get_container_client(AUDIT_LOG)

    @classmethod
    def connect(
        cls, endpoint: str, database: str, *, key: str | None = None, client_id: str | None = None
    ) -> CosmosRepository:
        """``key`` only for the local emulator; otherwise managed identity / ``az login``."""
        credential: Any = key
        if credential is None:
            from azure.identity import DefaultAzureCredential

            credential = DefaultAzureCredential(managed_identity_client_id=client_id)
        client = CosmosClient(endpoint, credential=credential)
        return cls(client.get_database_client(database), client)

    @classmethod
    def from_settings(cls) -> CosmosRepository:
        from taxlens.config import settings

        if not settings.cosmos_endpoint:
            raise ValueError("DB_BACKEND=cosmos needs COSMOS_ENDPOINT")
        key = settings.cosmos_key.get_secret_value() if settings.cosmos_key else None
        return cls.connect(
            settings.cosmos_endpoint,
            settings.cosmos_database,
            key=key,
            client_id=settings.azure_client_id,
        )

    def dispose(self) -> None:
        if self._client is not None:
            self._client.close()

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _create(container: ContainerProxy, model: BaseModel, what: str) -> None:
        try:
            container.create_item(body=to_item(model))
        except CosmosResourceExistsError as exc:  # same id, or a unique key taken
            raise AlreadyExistsError(f"{what} already exists") from exc

    @staticmethod
    def _read(container: ContainerProxy, item_id: str, partition_key: str) -> dict[str, Any] | None:
        try:
            item: dict[str, Any] = container.read_item(item=item_id, partition_key=partition_key)
        except CosmosResourceNotFoundError:
            return None
        return upgrade_item(container.id, item)

    @staticmethod
    def _query(
        container: ContainerProxy,
        query: str,
        parameters: list[dict[str, Any]],
        *,
        partition_key: str | None,
    ) -> list[dict[str, Any]]:
        """Single-partition when ``partition_key`` is given; else a (deliberate) fan-out."""
        if partition_key is not None:
            items: Iterable[dict[str, Any]] = container.query_items(
                query, parameters=parameters, partition_key=partition_key
            )
        else:
            items = container.query_items(
                query, parameters=parameters, enable_cross_partition_query=True
            )
        return [upgrade_item(container.id, item) for item in items]

    @staticmethod
    def _delete(container: ContainerProxy, item_id: str, partition_key: str) -> bool:
        try:
            container.delete_item(item=item_id, partition_key=partition_key)
        except CosmosResourceNotFoundError:
            return False
        return True

    # ── users ────────────────────────────────────────────────────────
    def create_user(self, user: User) -> None:
        what = f"user {user.email}"
        claim_id = email_claim_id(user.email)
        claim = {"id": claim_id, "user_id": user.id, "schema_version": 1}
        try:
            self.user_emails.create_item(body=claim)  # fails if the email is taken
        except CosmosResourceExistsError as exc:
            raise AlreadyExistsError(f"{what} already exists") from exc
        try:
            self._create(self.users, user, what)
        except BaseException:
            self._delete(self.user_emails, claim_id, claim_id)  # release the email
            raise

    def get_user(self, user_id: str) -> User | None:
        item = self._read(self.users, user_id, user_id)
        return User.model_validate(item) if item else None

    def get_user_by_email(self, email: str) -> User | None:
        claim_id = email_claim_id(email)
        claim = self._read(self.user_emails, claim_id, claim_id)
        if claim is None:
            return None
        user = self.get_user(claim["user_id"])
        # A claim whose user write failed half-way must not resolve to anybody else.
        return user if user is not None and user.email == email.strip().lower() else None

    # ── workspaces & memberships ─────────────────────────────────────
    def create_workspace(self, workspace: Workspace) -> None:
        self._create(self.workspaces, workspace, f"workspace {workspace.id}")

    def get_workspace(self, workspace_id: str) -> Workspace | None:
        item = self._read(self.workspaces, workspace_id, workspace_id)
        return Workspace.model_validate(item) if item else None

    def delete_workspace(self, workspace_id: str) -> bool:
        # No transactions across containers: the workspace goes last, so a retry after a partial
        # failure finds it and finishes the job. audit_log is never touched.
        for item in self._query(
            self.documents, "SELECT c.id FROM c", [], partition_key=workspace_id
        ):
            self._delete(self.documents, item["id"], workspace_id)
        for item in self._query(
            self.memberships,
            "SELECT c.id, c.user_id FROM c WHERE c.workspace_id = @ws",
            [{"name": "@ws", "value": workspace_id}],
            partition_key=None,
        ):
            self._delete(self.memberships, item["id"], item["user_id"])
        return self._delete(self.workspaces, workspace_id, workspace_id)

    def add_member(self, membership: Membership) -> None:
        # SQLite has foreign keys; Cosmos DB doesn't, so check both ends explicitly.
        if self.get_user(membership.user_id) is None:
            raise NotFoundError(f"membership {membership.id}: user does not exist")
        if self.get_workspace(membership.workspace_id) is None:
            raise NotFoundError(f"membership {membership.id}: workspace does not exist")
        self._create(self.memberships, membership, f"membership {membership.id}")

    def remove_member(self, user_id: str, workspace_id: str) -> bool:
        return self._delete(self.memberships, f"{user_id}:{workspace_id}", user_id)

    def memberships_for(self, user_id: str) -> list[Membership]:
        items = self._query(
            self.memberships,
            "SELECT * FROM c ORDER BY c.created_at",
            [],
            partition_key=user_id,
        )
        return [Membership.model_validate(item) for item in items]

    # ── documents (always scoped by workspace_id = partition key) ────
    def create_document(self, document: Document) -> None:
        check_document_id(document)
        if self.get_workspace(document.workspace_id) is None:
            raise NotFoundError(f"document {document.id}: workspace does not exist")
        self._create(self.documents, document, f"document {document.id}")

    def get_document(self, workspace_id: str, document_id: str) -> Document | None:
        item = self._read(self.documents, document_id, workspace_id)
        return Document.model_validate(item) if item else None

    def update_document(self, workspace_id: str, document_id: str, **fields: Any) -> Document:
        unknown = set(fields) - UPDATABLE_DOCUMENT_FIELDS
        if unknown:
            raise ValueError(f"fields cannot be updated: {sorted(unknown)}")
        current = self.get_document(workspace_id, document_id)
        if current is None:
            raise NotFoundError(f"document {document_id} not found in workspace {workspace_id}")
        # Same rules as SQLite: updated_at always moves forward, and the merged document is
        # validated before anything is written.
        stamp = max(utcnow(), current.updated_at + timedelta(microseconds=1))
        updated = Document.model_validate({**current.model_dump(), **fields, "updated_at": stamp})
        changes = to_item(updated)
        operations = [
            {"op": "set", "path": f"/{name}", "value": changes[name]}
            for name in (*fields, "updated_at")
        ]
        try:
            item = self.documents.patch_item(
                item=document_id, partition_key=workspace_id, patch_operations=operations
            )
        except CosmosResourceNotFoundError as exc:  # deleted between the read and the patch
            raise NotFoundError(f"document {document_id} not found") from exc
        return Document.model_validate(upgrade_item(DOCUMENTS, dict(item)))

    def list_documents(self, workspace_id: str, limit: int = 50) -> list[Document]:
        items = self._query(
            self.documents,
            "SELECT TOP @n * FROM c ORDER BY c.created_at DESC",
            [{"name": "@n", "value": clamp_limit(limit)}],
            partition_key=workspace_id,
        )
        return [Document.model_validate(item) for item in items]

    def delete_document(self, workspace_id: str, document_id: str) -> bool:
        return self._delete(self.documents, document_id, workspace_id)

    # ── audit log (append-only: no update/delete method exists) ──────
    def append_audit(self, event: AuditEvent) -> None:
        self._create(self.audit, event, f"audit event {event.id}")

    def list_audit(self, workspace_id: str, limit: int = 100) -> list[AuditEvent]:
        items = self._query(
            self.audit,
            "SELECT TOP @n * FROM c ORDER BY c.at DESC",
            [{"name": "@n", "value": clamp_limit(limit)}],
            partition_key=workspace_id,
        )
        return [AuditEvent.model_validate(item) for item in items]
