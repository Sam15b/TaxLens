"""Request-scoped PII: the raw question, the placeholder mapping and the unmasked answer.

Everything in the LangGraph state, including its initial input and final output, is exported to
Phoenix by the tracing callbacks and would be persisted by a checkpointer. So the originals live
here instead, and only masked text ever enters the state (docs/07-security-compliance.md § 7.2).

LangGraph runs every node in a *copy* of the caller's context, where setting a ContextVar is lost
when the node returns. The variable therefore holds one mutable object, set before the graph runs;
the nodes fill it in.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class RequestPII:
    """The originals of one request. ``repr`` shows none of them."""

    question: str = field(repr=False)
    mapping: dict[str, str] = field(default_factory=dict, repr=False)  # placeholder -> original
    answer: str | None = field(default=None, repr=False)  # unmasked, for the requesting user only


_current: ContextVar[RequestPII | None] = ContextVar("request_pii", default=None)


@contextmanager
def pii_scope(question: str = "") -> Iterator[RequestPII]:
    """Open the scope of one request. The originals are dropped when it ends, even if a copied
    context still refers to the object."""
    pii = RequestPII(question)
    token = _current.set(pii)
    try:
        yield pii
    finally:
        _current.reset(token)
        pii.question = ""
        pii.answer = None
        pii.mapping.clear()


def current_pii() -> RequestPII:
    """The scope of the current request. Raises outside one: a guard that can't see the request
    must stop it rather than let it through unmasked."""
    pii = _current.get()
    if pii is None:
        raise RuntimeError("no PII scope: run the graph through answer_question()")
    return pii
