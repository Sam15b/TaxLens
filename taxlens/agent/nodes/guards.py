"""Input and output guards around every request.

``input_guard`` masks the question. It reads the original from the request's PII scope, not from
the state, because the state is traced. ``output_guard`` turns validated source numbers into
citations, answers refusals politely and attaches the disclaimer.
"""

from typing import Any

from taxlens.agent.nodes.qa import citation_for
from taxlens.agent.prompts import DISCLAIMER, REFUSAL
from taxlens.agent.state import TaxLensState
from taxlens.security.context import current_pii
from taxlens.security.pii import get_masker
from taxlens.security.text import strip_invisible


def input_guard(state: TaxLensState) -> dict[str, Any]:
    pii = current_pii()
    masked = get_masker().mask(strip_invisible(pii.question))
    pii.mapping.update(masked.mapping)
    return {"masked_question": masked.text, "attempts": state.get("attempts", 0)}


def output_guard(state: TaxLensState) -> dict[str, Any]:
    out: dict[str, Any] = {"disclaimer": DISCLAIMER}
    if state.get("route") == "refuse":
        return {**out, "answer": REFUSAL, "cited": [], "citations": []}
    hits = state.get("hits") or []
    refs = [r for r in state.get("cited") or [] if 1 <= r <= len(hits)]
    out["citations"] = [citation_for(r, hits[r - 1]) for r in refs]
    return out
