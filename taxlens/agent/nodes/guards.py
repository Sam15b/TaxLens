"""Input and output guards around every request.

``input_guard`` refuses prompt injections and masks the question. It reads the original from the
request's PII scope, not from the state, because the state is traced. ``output_guard`` turns
validated source numbers into citations, answers refusals politely and attaches the disclaimer.
For ``/ask`` it also unmasks the answer, into the PII scope and not into the state; ``/review``
output stays masked.
"""

import logging
from collections import Counter
from typing import Any

from taxlens.agent.nodes.qa import citation_for
from taxlens.agent.prompts import DISCLAIMER, REFUSAL, format_sources
from taxlens.agent.state import TaxLensState
from taxlens.security import injection
from taxlens.security.context import current_pii
from taxlens.security.pii import PIIMasker, altered_placeholders, find_placeholders, get_masker
from taxlens.security.text import strip_invisible

log = logging.getLogger(__name__)

INJECTION_REASON = "possible prompt injection"


def input_guard(state: TaxLensState) -> dict[str, Any]:
    pii = current_pii()
    # Both on the original: masking could break up an attack, and invisible characters are one of
    # the things the injection scorer looks for.
    risk = injection.score(pii.question)
    masked = get_masker().mask(strip_invisible(pii.question))
    pii.mapping.update(masked.mapping)
    out = {
        "masked_question": masked.text,
        "attempts": state.get("attempts", 0),
        "pii_entity_counts": dict(Counter(e.type for e in masked.entities)),
    }
    if risk > injection.THRESHOLD:
        # The API records this as a `refused_injection` audit event (see routes/ask.py).
        log.warning("refused a question: injection score %.1f", risk)
        out |= {"route": "refuse", "route_reason": INJECTION_REASON}
    return out


def output_guard(state: TaxLensState) -> dict[str, Any]:
    out: dict[str, Any] = {"disclaimer": DISCLAIMER}
    if state.get("route") == "refuse":
        return {**out, "answer": REFUSAL, "cited": [], "citations": []}
    hits = state.get("hits") or []
    refs = [r for r in state.get("cited") or [] if 1 <= r <= len(hits)]
    out["citations"] = [citation_for(r, hits[r - 1]) for r in refs]
    if "answer" in state:
        _unmask_answer(state)
    return out


def _unmask_answer(state: TaxLensState) -> None:
    pii, answer = current_pii(), state["answer"]
    in_sources = find_placeholders(format_sources(state.get("hits") or []))
    in_question = find_placeholders(state.get("masked_question", ""))
    if altered := altered_placeholders(answer, in_question | in_sources):
        log.warning("the LLM altered %d placeholder(s): %s", len(altered), ", ".join(altered))
    if state.get("mode") != "ask":
        return
    # Client documents are stored masked with their own numbering, so a placeholder that is also
    # in a source may mean someone else there. It stays masked rather than name the wrong person.
    mine = {p: value for p, value in pii.mapping.items() if p not in in_sources}
    pii.answer = PIIMasker.unmask(answer, mine)
