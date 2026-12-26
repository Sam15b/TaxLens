"""The audit log writer: one append-only row per API call (docs/07-security-compliance.md § 7.6).

Routes take the ``audit_event(action)`` dependency from ``taxlens.api.deps``, which yields an
``AuditRecord`` for the route to fill in (workspace, hash of the masked text, model, tokens,
outcome) and hands it to ``write_audit_event`` once the request is over, whatever happened.

Never written: raw request text (only ``request_hash``, the sha256 of the *masked* text). Writing
is best effort: a failure is logged, not raised, because the response may already have been sent.
"""

import hashlib
import logging
import time
from dataclasses import dataclass, field

from fastapi.exceptions import RequestValidationError

from taxlens.storage.base import Repository
from taxlens.storage.models import AuditAction, AuditEvent, AuditOutcome

log = logging.getLogger(__name__)

SYSTEM_WORKSPACE_ID = "_system"
"""Audit partition for actions outside any workspace (login, redact, calculate) and for requests
that named a workspace that doesn't exist. Workspace ids that start with ``_`` are never created."""


def request_hash(masked_text: str) -> str:
    """sha256 of the masked text: equal requests can be matched without storing what they said."""
    return hashlib.sha256(masked_text.encode("utf-8")).hexdigest()


@dataclass
class AuditRecord:
    """What one request did, filled in by the route while it runs."""

    action: AuditAction
    outcome: AuditOutcome = "ok"
    user_id: str | None = None
    workspace_id: str | None = None
    resource_id: str | None = None
    request_hash: str | None = None
    route: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    trace_id: str | None = None
    pii_entity_counts: dict[str, int] = field(default_factory=dict)
    started: float = field(default_factory=time.perf_counter, repr=False)

    def to_event(
        self, *, workspace_id: str, user_id: str | None, request_id: str | None
    ) -> AuditEvent:
        return AuditEvent(
            workspace_id=workspace_id,
            user_id=user_id,
            action=self.action,
            outcome=self.outcome,
            resource_id=self.resource_id,
            request_hash=self.request_hash,
            route=self.route,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            latency_ms=round((time.perf_counter() - self.started) * 1000),
            # Without tracing, the request id is what links the row to the logs.
            trace_id=self.trace_id or request_id,
            pii_entity_counts=dict(self.pii_entity_counts),
        )


def outcome_for(exc: BaseException) -> AuditOutcome:
    status = 422 if isinstance(exc, RequestValidationError) else getattr(exc, "status_code", 500)
    if status == 404:
        return "not_found"
    return "refused" if 400 <= status < 500 else "error"


def partition_for(record: AuditRecord, claimed: str | None, repo: Repository) -> str:
    """The workspace a row is filed under: the one the route confirmed; else the one the caller
    named, if it exists, so a refused attempt shows up in that tenant's history; else
    ``_system``. A made-up header never creates a partition."""
    if record.workspace_id:
        return record.workspace_id
    if claimed and not claimed.startswith("_") and repo.get_workspace(claimed) is not None:
        return claimed
    return SYSTEM_WORKSPACE_ID


def write_audit_event(
    repo: Repository,
    record: AuditRecord,
    *,
    claimed_workspace: str | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
) -> None:
    """Append ``record``. ``user_id`` and ``request_id`` fill in what the route didn't set."""
    try:
        event = record.to_event(
            workspace_id=partition_for(record, claimed_workspace, repo),
            user_id=record.user_id or user_id,
            request_id=request_id,
        )
        repo.append_audit(event)
    except Exception:
        log.exception("could not write the %s audit event", record.action)
