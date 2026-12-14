"""PII masking with consistent placeholders (docs/07-security-compliance.md § 7.2).

``mask()`` replaces every detected value with ``<TYPE_n>``, numbered left to right per type. The
same value always gets the same placeholder, so the text stays readable to an LLM, and
``unmask(masked, mapping)`` restores it exactly. The ``mask`` and ``remove`` modes are one-way.

The mapping holds the originals: never log it, persist it or put it in a traced state.
"""

import logging
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Literal

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NerModelConfiguration, SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import SpacyRecognizer

from taxlens.once import load_once
from taxlens.security.recognizers import SAKA_DATE, TAX_TERMS, custom_recognizers

# At DEBUG, Presidio logs the words around each match: the PII itself.
logging.getLogger("presidio-analyzer").setLevel(logging.WARNING)

ENTITIES = [
    "IN_PAN",
    "IN_AADHAAR",
    "IN_GSTIN",
    "IN_IFSC",
    "BANK_ACCOUNT",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "PERSON",
]
SPACY_MODEL = "en_core_web_sm"
MaskMode = Literal["placeholder", "mask", "remove"]

# spaCy needs about 1 GB per 100k characters, so long text is analysed in overlapping windows.
WINDOW_CHARS = 10_000
WINDOW_OVERLAP = 300

_PLACEHOLDER = re.compile(rf"<(?:{'|'.join(ENTITIES)})_\d{{1,5}}>")
# A placeholder as an LLM may have rewritten it: no brackets, lower case, spaces, "\_" for "_"
_ALTERED = re.compile(
    "|".join(
        rf"<\s*{name}[\s_\\-]*\d{{0,5}}\s*/?>|\b{name}[_\\-]{{1,2}}\d{{1,5}}\b"
        for name in (e.replace("_", r"[\s_\\-]{1,2}") for e in ENTITIES)
    ),
    re.IGNORECASE,
)
_SAKA_DATE = re.compile(SAKA_DATE, re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*\.?")
_TITLES = frozenset("mr mrs ms miss shri shrimati sri smt kumari late dr".split())
_SPACE = re.compile(r"\s")
_ROMAN = re.compile(r"[IVX]{2,}")  # "Schedule XV"
# How many letters/digits stay visible at each end in "mask" mode.
_VISIBLE = {
    "IN_PAN": (5, 1),
    "IN_AADHAAR": (0, 4),
    "IN_GSTIN": (2, 3),
    "IN_IFSC": (4, 0),
    "BANK_ACCOUNT": (0, 4),
    "PHONE_NUMBER": (0, 2),
}


@dataclass(frozen=True)
class Entity:
    """A detected value: its type and position in the original text, never the value itself."""

    type: str
    start: int
    end: int
    score: float


@dataclass
class MaskResult:
    text: str
    mapping: dict[str, str] = field(default_factory=dict, repr=False)  # placeholder -> original
    entities: list[Entity] = field(default_factory=list)


class PIIMasker:
    def __init__(self) -> None:
        nlp = SpacyNlpEngine(
            models=[{"lang_code": "en", "model_name": SPACY_MODEL}],
            ner_model_configuration=NerModelConfiguration(
                model_to_presidio_entity_mapping={"PERSON": "PERSON"},
                # What else spaCy finds is not PII here, and Presidio warns about unmapped labels.
                labels_to_ignore=(
                    "CARDINAL DATE EVENT FAC GPE LANGUAGE LAW LOC MONEY NORP ORDINAL ORG PERCENT "
                    "PRODUCT QUANTITY TIME WORK_OF_ART"
                ).split(),
            ),
        )
        nlp.load()
        # Only these recognizers: Presidio's defaults would match dates, URLs, US ids, ...
        registry = RecognizerRegistry(
            recognizers=[SpacyRecognizer(supported_entities=["PERSON"]), *custom_recognizers()]
        )
        self._analyzer = AnalyzerEngine(nlp_engine=nlp, registry=registry)

    def analyze(self, text: str, score_threshold: float = 0.5) -> list[Entity]:
        """The entities to mask: in text order, not overlapping."""
        found: list[Entity] = []
        for start, end in _windows(text):
            results = self._analyzer.analyze(
                text=text[start:end],
                language="en",
                entities=ENTITIES,
                score_threshold=score_threshold,
            )
            for r in results:
                e = Entity(r.entity_type, start + r.start, start + r.end, round(r.score, 2))
                found.extend(_name_runs(text, e) if e.type == "PERSON" else [e])
        return _resolve_overlaps(text, [*found, *_repeats(text, found)])

    def mask(
        self, text: str, score_threshold: float = 0.5, mode: MaskMode = "placeholder"
    ) -> MaskResult:
        """``mapping`` is filled in ``placeholder`` mode only."""
        entities = self.analyze(text, score_threshold)
        placeholders = _number(text, entities) if mode == "placeholder" else {}
        out: list[str] = []
        pos = 0
        for e in entities:
            out.append(text[pos : e.start])
            original = text[e.start : e.end]
            if mode == "placeholder":
                out.append(placeholders[e.type, original])
            elif mode == "mask":
                out.append(partial_mask(e.type, original))
            pos = e.end
        out.append(text[pos:])
        mapping = {ph: original for (_, original), ph in placeholders.items()}
        return MaskResult("".join(out), mapping, entities)

    @staticmethod
    def unmask(text: str, mapping: dict[str, str]) -> str:
        """Put the originals back; placeholders that aren't in the mapping stay as they are."""
        return _PLACEHOLDER.sub(lambda m: mapping.get(m[0], m[0]), text)


@load_once
def get_masker() -> PIIMasker:
    """The shared masker: the spaCy model is loaded once, on first use."""
    return PIIMasker()


def find_placeholders(text: str) -> set[str]:
    return set(_PLACEHOLDER.findall(text))


def altered_placeholders(text: str, known: Iterable[str]) -> list[str]:
    """What looks like a placeholder in ``text`` but is none of the ``known`` ones. These stay in
    an unmasked text, so the user sees a placeholder instead of their own value."""
    known = set(known)
    rest = _PLACEHOLDER.sub(lambda m: " " if m[0] in known else m[0], text)
    return sorted({m[0] for m in _ALTERED.finditer(rest)})


def partial_mask(entity_type: str, value: str) -> str:
    """``AAAPZ1234C`` -> ``AAAPZ****C``: separators stay, so the shape is still readable."""
    if entity_type == "EMAIL_ADDRESS":
        local, _, domain = value.partition("@")
        return f"{local[0] if len(local) > 1 else ''}***@{domain}"
    if entity_type == "PERSON":
        return " ".join(w[0] + "***" if len(w.strip(".")) > 1 else "***" for w in value.split())
    first, last = _VISIBLE[entity_type]
    total = sum(c.isalnum() for c in value)
    if total <= first + last:  # a fragment left by overlap resolution: show nothing
        first = last = 0
    out: list[str] = []
    seen = 0
    for c in value:
        hidden = c.isalnum() and first <= seen < total - last
        seen += c.isalnum()
        out.append("*" if hidden else c)
    return "".join(out)


def _windows(text: str) -> Iterator[tuple[int, int]]:
    """Spans of about ``WINDOW_CHARS`` that overlap. Both ends are moved to whitespace where there
    is some, so a window doesn't see half a number."""
    start = 0
    while len(text) - start > WINDOW_CHARS:
        limit = start + WINDOW_CHARS
        cut = max(text.rfind(c, limit - WINDOW_OVERLAP, limit) for c in "\n ")
        end = cut if cut > 0 else limit
        yield start, end
        space = _SPACE.search(text, end - WINDOW_OVERLAP, end - WINDOW_OVERLAP // 2)
        start = space.end() if space else end - WINDOW_OVERLAP
    yield start, len(text)


def _name_runs(text: str, e: Entity) -> Iterator[Entity]:
    """The runs of words in a PERSON span that can be a name.

    NER spans run over line ends and table bars ("Lakshmi Narayanan\\nPAN") and cover headings
    ("Gross Salary"), so a span is split there and at tax terms, titles and numbers.
    """
    runs: list[list[re.Match[str]]] = [[]]
    for word in _WORD.finditer(text, e.start, e.end):
        run = runs[-1]
        bare = re.sub(r"['’]s$|\.$", "", word[0])
        if bare.lower() in TAX_TERMS or bare.lower() in _TITLES or _ROMAN.fullmatch(bare):
            runs.append([])
        elif run and text[run[-1].end() : word.start()].strip(" "):
            runs.append([word])
        else:
            run.append(word)
    for run in runs:
        # At least one real, capitalised word: not "A.", not "the".
        if any(w[0][0].isupper() and len(w[0].rstrip(".")) > 1 for w in run):
            # "Ravi Kumar's" and "Ravi Kumar." are the same person as "Ravi Kumar", so the ending
            # stays in the text. The dot of an initial ("Ravi K.") belongs to the name.
            ending = re.search(r"['’]s$|(?<=\w\w)\.$", run[-1][0])
            end = run[-1].end() - (len(ending[0]) if ending else 0)
            yield replace(e, start=run[0].start(), end=end)


def _repeats(text: str, found: list[Entity]) -> Iterator[Entity]:
    """Every other occurrence of a detected value: a name or account number is often recognised
    only next to its label, and must not stay readable further down."""
    first = {(e.type, text[e.start : e.end]): e for e in reversed(found)}
    for (entity_type, value), e in first.items():
        if entity_type == "PERSON" and " " not in value:
            continue  # one word is too likely to be something else elsewhere
        start = text.find(value)
        while start >= 0:
            end = start + len(value)
            if not (text[start - 1 : start].isalnum() or text[end : end + 1].isalnum()):
                yield replace(e, start=start, end=end)
            start = text.find(value, end)


def _resolve_overlaps(text: str, found: list[Entity]) -> list[Entity]:
    """One entity per character. The higher score wins, and the part of the loser that sticks out
    is masked too: dropping the whole loser would leak it. Existing placeholders and Saka dates
    are never touched, so masking masked text changes nothing."""
    taken = bytearray(len(text))  # one flag per character: linear, however many entities
    for m in (*_PLACEHOLDER.finditer(text), *_SAKA_DATE.finditer(text)):
        taken[m.start() : m.end()] = b"\1" * len(m[0])
    kept: list[Entity] = []
    for e in sorted(_merge_same_type(found), key=lambda e: (-e.score, e.start - e.end, e.start)):
        for free in re.finditer(rb"\0+", taken[e.start : e.end]):
            start, end = e.start + free.start(), e.start + free.end()
            while start < end and not (text[start].isalnum() or text[start] == "+"):
                start += 1
            while end > start and not (text[end - 1].isalnum() or text[end - 1] == "."):
                end -= 1
            if start < end:
                kept.append(replace(e, start=start, end=end))
                taken[start:end] = b"\1" * (end - start)
    return sorted(kept, key=lambda e: e.start)


def _merge_same_type(found: list[Entity]) -> list[Entity]:
    merged: list[Entity] = []
    for e in sorted(found, key=lambda e: (e.type, e.start)):
        last = merged[-1] if merged else None
        if last and last.type == e.type and e.start < last.end:
            merged[-1] = replace(last, end=max(last.end, e.end), score=max(last.score, e.score))
        else:
            merged.append(e)
    return merged


def _number(text: str, entities: list[Entity]) -> dict[tuple[str, str], str]:
    """(type, value) -> placeholder, left to right. Skips placeholders the text already contains:
    reusing one would make ``unmask`` replace text that was there before."""
    used = set(_PLACEHOLDER.findall(text))
    counters: Counter[str] = Counter()
    placeholders: dict[tuple[str, str], str] = {}
    for e in entities:
        key = (e.type, text[e.start : e.end])
        while key not in placeholders:
            counters[e.type] += 1
            placeholder = f"<{e.type}_{counters[e.type]}>"
            if placeholder not in used:
                placeholders[key] = placeholder
    return placeholders
