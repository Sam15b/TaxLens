"""The ingest worker: ``python -m taxlens.worker.indexer --loop | --once``.

It takes jobs off the ``ingest-jobs`` queue, downloads each document's blob to a temporary file
and runs ``ingest_document`` on it (docs/01-architecture.md § 1.3 C):

- ``--loop`` polls forever (the docker-compose service); ``--once`` drains the queue and exits
  (the Container Apps Job, which KEDA starts when messages arrive).
- Two message shapes: the API's ``{"workspace_id", "document_id"}`` JSON, and a Base64-encoded
  Event Grid ``BlobCreated`` event for a file bulk-loaded under ``public/`` (it registers the
  document in the ``public`` workspace first, with its ``data/sources.yaml`` entry).
- Jobs are taken one at a time, and the message is renewed while its document is being indexed, so
  a document that takes hours is never handed to a second execution.
- A job that fails stays on the queue and comes back after the visibility timeout. Once it has
  been received more than ``MAX_DEQUEUE`` times it goes to the poison queue and its document is
  marked ``failed``. A message that can't be read at all goes there at once.
- Done jobs are deleted. So are jobs whose document was deleted, is already indexed, or is a PDF
  no retry can read (password-protected, over ``MAX_PDF_PAGES``): that one is ``failed`` at once.

Traced to Phoenix as ``taxlens-worker``: one ``ingest`` span per job, with the LlamaIndex spans of
the pipeline under it. Client text is masked before the pipeline chunks it, so no span holds PII.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import logging
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

from taxlens.config import settings
from taxlens.ingestion.loaders import UnreadablePdfError
from taxlens.ingestion.pipeline import ingest_document, load_sources
from taxlens.observability.tracing import request_span
from taxlens.retrieval.base import VectorStore
from taxlens.storage.base import AlreadyExistsError, Repository
from taxlens.storage.blob import BlobStore
from taxlens.storage.models import PUBLIC_WORKSPACE_ID, Document, Workspace
from taxlens.storage.queue import IngestQueue, QueueMessage

log = logging.getLogger(__name__)

MAX_DEQUEUE = 5
RENEWALS_PER_TIMEOUT = 3  # so two renewals in a row can fail before the message reappears
IDLE_SECONDS = 5.0


class BadMessage(ValueError):
    """A message no retry can fix: it goes straight to the poison queue."""


@dataclass(frozen=True)
class Job:
    workspace_id: str
    document_id: str


def parse_message(raw: str) -> dict[str, Any]:
    """The message body: our JSON as is, or Event Grid's Base64-encoded JSON."""
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        try:
            body = json.loads(base64.b64decode(raw, validate=True))
        except (binascii.Error, ValueError) as exc:
            raise BadMessage("neither JSON nor Base64-encoded JSON") from exc
    if isinstance(body, list) and len(body) == 1:  # an Event Grid batch of one
        body = body[0]
    if not isinstance(body, dict):
        raise BadMessage("the message is not a JSON object")
    return body


def blob_name_from_url(url: str, container: str) -> str:
    """``https://acct.blob.core.windows.net/documents/public/x.pdf`` → ``public/x.pdf``. Azurite
    URLs carry the account name first: ``http://azurite:10000/devstoreaccount1/documents/...``."""
    parts = unquote(urlparse(url).path).strip("/").split("/")
    if container not in parts[:2]:
        raise BadMessage(f"the blob is not in the {container!r} container")
    name = "/".join(parts[parts.index(container) + 1 :])
    if not name:
        raise BadMessage("the event names no blob")
    return name


def public_source(blob_name: str) -> dict[str, Any]:
    """The sources.yaml entry of a public blob: ``public/<id>.pdf``."""
    path = PurePosixPath(blob_name)
    if path.parts[:1] != ("public",) or len(path.parts) != 2 or path.suffix.lower() != ".pdf":
        raise BadMessage("only public/<source id>.pdf is indexed from blob events")
    source = load_sources().get(path.stem)
    if source is None:
        raise BadMessage(f"{path.stem!r} is not in data/sources.yaml")
    return source


class _Lease:
    """Keeps a received message hidden while its job runs: a thread renews it, so the visibility
    timeout only has to outlast a crash, not the longest document.

        with _Lease(queue, msg, 900) as lease:
            ...work...
        queue.delete(lease.msg)    # the renewed message: the old pop receipt no longer works
    """

    def __init__(self, queue: IngestQueue, msg: QueueMessage, visibility_timeout: int) -> None:
        self.queue, self.msg, self.visibility_timeout = queue, msg, visibility_timeout
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._renew, name="lease", daemon=True)

    def _renew(self) -> None:
        while not self._done.wait(self.visibility_timeout / RENEWALS_PER_TIMEOUT):
            try:
                self.msg = self.queue.renew(self.msg, self.visibility_timeout)
            except Exception as exc:  # a blip: the next renewal is still in time
                log.warning("could not renew message %s: %s", self.msg.id, type(exc).__name__)

    def __enter__(self) -> _Lease:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        self._thread.join()


class Indexer:
    def __init__(
        self,
        repo: Repository,
        store: VectorStore,
        blobs: BlobStore,
        queue: IngestQueue,
        *,
        visibility_timeout: int = 900,
        max_dequeue: int = MAX_DEQUEUE,
    ) -> None:
        self.repo, self.store, self.blobs, self.queue = repo, store, blobs, queue
        self.visibility_timeout = visibility_timeout
        self.max_dequeue = max_dequeue

    @classmethod
    def from_settings(cls) -> Indexer:
        from taxlens.retrieval.factory import get_vector_store
        from taxlens.storage.blob import get_blob_store
        from taxlens.storage.factory import get_repository
        from taxlens.storage.queue import get_ingest_queue

        return cls(
            get_repository(),
            get_vector_store(),
            get_blob_store(),
            get_ingest_queue(),
            visibility_timeout=settings.worker_visibility_timeout,
        )

    # ── the loop ────────────────────────────────────────────────────────────

    def process_next(self) -> int:
        """Receive one message and handle it; returns how many were received (0 or 1). Only one: a
        message waiting behind a big document would become visible again before its turn."""
        messages = self.queue.receive(1, self.visibility_timeout)
        for msg in messages:
            self.handle(msg)
        return len(messages)

    def handle(self, msg: QueueMessage) -> None:
        if msg.dequeue_count > self.max_dequeue:
            self.give_up(msg)
            return
        lease = _Lease(self.queue, msg, self.visibility_timeout)
        try:
            with lease:
                job = self.job_for(msg.content)
                self.index(job, attempt=msg.dequeue_count)
        except BadMessage as exc:
            log.error("message %s can't be processed (%s): moved to the poison queue", msg.id, exc)
            self.queue.to_poison(lease.msg)
            return
        except UnreadablePdfError as exc:
            # The document is marked failed with the reason: its uploader can act on it, and
            # neither a retry nor the poison queue would help.
            log.warning("message %s: unreadable PDF (%s)", msg.id, exc)
        except Exception:
            # Not deleted: the message becomes visible again after the visibility timeout.
            log.exception(
                "message %s failed (attempt %d of %d)", msg.id, msg.dequeue_count, self.max_dequeue
            )
            return
        self.queue.delete(lease.msg)

    def give_up(self, msg: QueueMessage) -> None:
        """Too many attempts: mark the document failed, keeping the last error, and park the
        message in the poison queue for a person to look at."""
        try:
            job = self.job_for(msg.content)
            doc = self.repo.get_document(job.workspace_id, job.document_id)
            if doc is not None:
                error = f"gave up after {self.max_dequeue} attempts: {doc.error or 'unknown error'}"
                self.repo.update_document(
                    job.workspace_id, job.document_id, status="failed", error=error[:500]
                )
        except Exception:  # the message goes to the poison queue whatever else fails
            log.exception("could not mark the document of message %s failed", msg.id)
        log.error("message %s failed %d times: moved to the poison queue", msg.id, self.max_dequeue)
        self.queue.to_poison(msg)

    # ── one job ─────────────────────────────────────────────────────────────

    def job_for(self, raw: str) -> Job:
        body = parse_message(raw)
        if "document_id" in body:
            workspace_id, document_id = body.get("workspace_id"), body.get("document_id")
            if not (isinstance(workspace_id, str) and isinstance(document_id, str)):
                raise BadMessage("workspace_id and document_id must be strings")
            return Job(workspace_id, document_id)
        url = (body.get("data") or {}).get("url") if isinstance(body.get("data"), dict) else None
        if not isinstance(url, str):
            raise BadMessage("neither a job nor a BlobCreated event")
        doc = self.register_public_blob(blob_name_from_url(url, settings.blob_container))
        return Job(doc.workspace_id, doc.id)

    def register_public_blob(self, blob_name: str) -> Document:
        """The ``public`` document for a bulk-loaded blob, created on first sight (its id comes
        from the file's sha256, so the same file is the same document)."""
        source = public_source(blob_name)
        if self.repo.get_workspace(PUBLIC_WORKSPACE_ID) is None:
            self.repo.create_workspace(
                Workspace(id=PUBLIC_WORKSPACE_ID, name="Public corpus", is_public=True)
            )
        with self.blobs.download_to_temp(blob_name) as local:
            sha256 = _sha256(local)
        doc = Document.new(
            workspace_id=PUBLIC_WORKSPACE_ID,
            sha256=sha256,
            blob_path=blob_name,
            doc_type=source["doc_type"],
            title=source.get("title") or PurePosixPath(blob_name).stem,
        )
        existing = self.repo.get_document(PUBLIC_WORKSPACE_ID, doc.id)
        if existing is not None:
            return existing
        try:
            self.repo.create_document(doc)
        except AlreadyExistsError:
            pass  # registered by another execution meanwhile
        return doc

    def index(self, job: Job, *, attempt: int = 1) -> int:
        doc = self.repo.get_document(job.workspace_id, job.document_id)
        if doc is None:
            log.info("%s was deleted before it was indexed: skipped", job.document_id)
            return 0
        if doc.status == "indexed":
            return 0
        source = None
        if doc.workspace_id == PUBLIC_WORKSPACE_ID:
            source = load_sources().get(PurePosixPath(doc.blob_path).stem)
        with (
            request_span(
                "ingest",
                document_id=doc.id,
                workspace_id=doc.workspace_id,
                doc_type=doc.doc_type,
                attempt=attempt,
            ),
            self.blobs.download_to_temp(doc.blob_path) as local,
        ):
            started = time.monotonic()
            chunks = ingest_document(
                self.repo, self.store, doc.workspace_id, doc.id, source=source, pdf_path=local
            )
        log.info("indexed %s: %d chunks in %.1fs", doc.id, chunks, time.monotonic() - started)
        return chunks

    # ── modes ───────────────────────────────────────────────────────────────

    def drain(self) -> int:
        """``--once``: until a receive comes back empty. Failed messages are hidden for the
        visibility timeout, so they don't keep this going."""
        total = 0
        while received := self.process_next():
            total += received
        return total

    def run_forever(self, stop: _Stop) -> None:
        """``--loop``: poll, sleeping ``IDLE_SECONDS`` when the queue is empty."""
        while not stop.requested:
            try:
                received = self.process_next()
            except Exception:  # the queue or the repository is unreachable: try again later
                log.exception("receiving from the ingest queue failed")
                received = 0
            if received == 0:
                stop.wait(IDLE_SECONDS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _Stop:
    """Set by SIGTERM/SIGINT: the current job finishes, then the loop ends."""

    def __init__(self) -> None:
        self.requested = False

    def __call__(self, signum: int, frame: Any) -> None:
        log.info("signal %d: stopping after this job", signum)
        self.requested = True

    def wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while not self.requested and time.monotonic() < deadline:
            time.sleep(0.2)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Index queued documents.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--loop", action="store_true", help="poll forever (docker compose)")
    mode.add_argument("--once", action="store_true", help="drain, then exit (default; the job)")
    args = p.parse_args(argv)

    from taxlens.logging_config import configure_logging
    from taxlens.observability.tracing import setup_tracing

    configure_logging()
    setup_tracing("taxlens-worker")
    if settings.db_backend == "sqlite":
        from taxlens.storage.migrations import upgrade_to_head

        upgrade_to_head(Path(settings.sqlite_path))
    indexer = Indexer.from_settings()
    if args.loop:
        stop = _Stop()
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        indexer.run_forever(stop)
    else:
        log.info("drained %d messages", indexer.drain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
