"""PIIMasker end to end (Presidio + spaCy), on synthetic data only."""

import json

import pytest
import yaml

from taxlens.security.pii import (
    WINDOW_CHARS,
    Entity,
    PIIMasker,
    _resolve_overlaps,
    get_masker,
    partial_mask,
)
from tests.pii import FIXTURES, aadhaar

AADHAAR = aadhaar("29990000111")
PAN, PAN_2, GSTIN = "AAAPZ1234C", "AAAPS4321K", "29AAAPZ1234C1Z5"


def samples() -> dict[str, str]:
    text = (FIXTURES / "pii_samples.txt").read_text(encoding="utf-8")
    parts = (p.split("\n", 1) for p in text.split("=== ")[1:])
    return {name: body.replace("{AADHAAR}", AADHAAR) for name, body in parts}


SAMPLES = samples()


@pytest.fixture(scope="module")
def masker() -> PIIMasker:
    return get_masker()


def test_the_masker_is_loaded_once() -> None:
    assert get_masker() is get_masker()


# ── placeholders ─────────────────────────────────────────────────────────────
def test_the_same_value_gets_the_same_placeholder(masker: PIIMasker) -> None:
    r = masker.mask(f"PAN {PAN} and PAN {PAN_2}, again {PAN}")
    assert r.text == "PAN <IN_PAN_1> and PAN <IN_PAN_2>, again <IN_PAN_1>"
    assert r.mapping == {"<IN_PAN_1>": PAN, "<IN_PAN_2>": PAN_2}  # numbered left to right


def test_numbering_is_per_type(masker: PIIMasker) -> None:
    r = masker.mask(f"Mr Ravi Kumar, PAN {PAN}, GSTIN {GSTIN}, Mr Arjun Menon")
    assert r.text == "Mr <PERSON_1>, PAN <IN_PAN_1>, GSTIN <IN_GSTIN_1>, Mr <PERSON_2>"


def test_entities_give_positions_in_the_original_text(masker: PIIMasker) -> None:
    text = f"Mr Ravi Kumar, PAN {PAN}"
    r = masker.mask(text)
    assert [(e.type, text[e.start : e.end]) for e in r.entities] == [
        ("PERSON", "Ravi Kumar"),
        ("IN_PAN", PAN),
    ]
    assert all(0.5 <= e.score <= 1 for e in r.entities)


def test_the_mapping_stays_out_of_repr(masker: PIIMasker) -> None:
    assert PAN not in repr(masker.mask(f"PAN {PAN}"))


@pytest.mark.parametrize("text", [*SAMPLES.values(), "", " ", "no pii here", f"{PAN}{AADHAAR}"])
def test_round_trip(masker: PIIMasker, text: str) -> None:
    r = masker.mask(text)
    assert PIIMasker.unmask(r.text, r.mapping) == text


def test_masking_masked_text_changes_nothing(masker: PIIMasker) -> None:
    once = masker.mask(SAMPLES["form16"]).text
    assert masker.mask(once).text == once


def test_a_placeholder_already_in_the_text_is_not_reused(masker: PIIMasker) -> None:
    text = f"The user typed <IN_PAN_1>; PAN {PAN}"
    r = masker.mask(text)
    assert r.text == "The user typed <IN_PAN_1>; PAN <IN_PAN_2>"
    assert PIIMasker.unmask(r.text, r.mapping) == text


def test_only_real_placeholders_are_protected(masker: PIIMasker) -> None:
    assert "9999900000" not in masker.mask("call <IN_PAN_9999900000> or <X_9999900000>").text


def test_unmask_is_a_single_pass() -> None:
    mapping = {"<IN_PAN_1>": "<IN_PAN_2>", "<IN_PAN_2>": PAN, "<IN_PAN_10>": PAN_2}
    masked = "<IN_PAN_1> <IN_PAN_10> <IN_PAN_3>"
    assert PIIMasker.unmask(masked, mapping) == f"<IN_PAN_2> {PAN_2} <IN_PAN_3>"


# ── detection in documents ───────────────────────────────────────────────────
def test_form16(masker: PIIMasker) -> None:
    masked = masker.mask(SAMPLES["form16"]).text
    for line in (
        "Name of the Employee: Smt. <PERSON_1>",
        "PAN of the Employee: <IN_PAN_1>",
        "Employee Aadhaar No.: <IN_AADHAAR_1>",
        "Salary credited to A/c No. <BANK_ACCOUNT_1>, IFSC <IN_IFSC_1>",
        "Contact: <EMAIL_ADDRESS_1> / <PHONE_NUMBER_1>",
        # section numbers, amounts and dates are untouched
        "Gross Salary u/s 17(1): Rs. 14,00,000. Standard deduction u/s 16(ia): ₹75,000.",
        "Deduction under Chapter VI-A: 80CCD(1B) ₹50,000. TDS deposited on 07/05/2025, "
        "challan 00123.",
        "I, <PERSON_2>, son of <PERSON_3>, certify that the sum of ₹1,50,000 was deducted.",
    ):
        assert line in masked


def test_table(masker: PIIMasker) -> None:
    assert masker.mask(SAMPLES["table"]).text.splitlines() == [
        "| Sl. | Name of the deductee | PAN | Section | Amount paid (Rs) | Date |",
        "| 1 | Name: <PERSON_1> | <IN_PAN_1> | 194J | 1,20,000 | 30.06.2025 |",
        "| 2 | Name: <PERSON_2> | <IN_PAN_2> | 194C | 45,500 | 31/07/2025 |",
        "Supplier GSTIN | <IN_GSTIN_1> | Invoice INV/2025-26/0042 | Taxable value 3,00,000",
    ]


def test_ocr_noise(masker: PIIMasker) -> None:
    masked = masker.mask(SAMPLES["ocr"]).text
    for value in (
        "AAAPZI234C",
        "RAVI",
        "SHARMA",
        "AAAPS 4321 K",
        "99999-00001",
        "2999 0000",
        "0011 2233",
    ):
        assert value not in masked


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("Shri Suresh Patel and Ms. Anita Desai", "Shri <PERSON_1> and Ms. <PERSON_2>"),
        ("Sri K. R. Narayanan, S/o Late P.V. Rao", "Sri <PERSON_1>, S/o Late <PERSON_2>"),
        ("Name: Lakshmi Narayanan\nPAN pending", "Name: <PERSON_1>\nPAN pending"),
        (f"RAVI KUMAR\nPAN: {PAN}", "<PERSON_1>\nPAN: <IN_PAN_1>"),
        ("Is 194J applicable to Ravi Kumar's fees?", "Is 194J applicable to <PERSON_1>'s fees?"),
        # context words (Presidio's enhancer) lift a bare account number over the threshold
        ("HDFC bank savings 50100099988877", "HDFC bank savings <BANK_ACCOUNT_1>"),
        ("Challan 50100099988877", "Challan 50100099988877"),
        ("landline phone 011-23456789", "landline phone <PHONE_NUMBER_1>"),
    ],
)
def test_in_context(masker: PIIMasker, text: str, masked: str) -> None:
    assert masker.mask(text).text == masked


def test_a_value_found_by_its_label_is_masked_everywhere(masker: PIIMasker) -> None:
    text = "A/c No. 00112233445. Later: ref 00112233445 was used, not 001122334456."
    assert masker.mask(text).text == (
        "A/c No. <BANK_ACCOUNT_1>. Later: ref <BANK_ACCOUNT_1> was used, not 001122334456."
    )


# ── long text ────────────────────────────────────────────────────────────────
def test_long_text_is_masked_across_window_borders(masker: PIIMasker) -> None:
    # A different phone number every ~40 characters, so some sit on every window border.
    lines = [f"{i:05d} taxable entry, phone 99999{i:05d}\n" for i in range(WINDOW_CHARS // 16)]
    text = "".join(lines)
    assert len(text) > 2 * WINDOW_CHARS
    r = masker.mask(text)
    assert len(r.mapping) == len(r.entities) == len(lines)
    assert PIIMasker.unmask(r.text, r.mapping) == text


# ── overlaps ─────────────────────────────────────────────────────────────────
def resolve(text: str, *found: tuple[str, str, float]) -> list[tuple[str, str]]:
    entities = [
        Entity(kind, text.index(value), text.index(value) + len(value), score)
        for kind, value, score in found
    ]
    return [(e.type, text[e.start : e.end]) for e in _resolve_overlaps(text, entities)]


def test_the_higher_score_wins() -> None:
    assert resolve(GSTIN, ("IN_PAN", PAN, 0.9), ("IN_GSTIN", GSTIN, 0.95)) == [("IN_GSTIN", GSTIN)]


def test_the_rest_of_a_losing_span_is_still_masked() -> None:
    text = f"Ravi Kumar {PAN}"
    assert resolve(text, ("PERSON", text, 0.85), ("IN_PAN", PAN, 0.9)) == [
        ("PERSON", "Ravi Kumar"),
        ("IN_PAN", PAN),
    ]


def test_overlapping_spans_of_one_type_are_merged() -> None:
    text = "Anita Rao Desai"
    assert resolve(text, ("PERSON", "Anita Rao", 0.85), ("PERSON", "Rao Desai", 0.8)) == [
        ("PERSON", text)
    ]


# ── one-way modes ────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("kind", "value", "masked"),
    [
        ("IN_PAN", PAN, "AAAPZ****C"),
        ("IN_AADHAAR", "2999 0000 1110", "**** **** 1110"),
        ("IN_GSTIN", GSTIN, "29**********1Z5"),
        ("IN_IFSC", "SBIN0009999", "SBIN*******"),
        ("BANK_ACCOUNT", "001122334455", "********4455"),
        ("PHONE_NUMBER", "+91 99999-00012", "+** *****-***12"),
        ("EMAIL_ADDRESS", "ravi@example.com", "r***@example.com"),
        ("EMAIL_ADDRESS", "r@example.com", "***@example.com"),
        ("PERSON", "Ravi K. Sharma", "R*** *** S***"),
        ("IN_AADHAAR", "110", "***"),  # a fragment: nothing stays visible
    ],
)
def test_partial_mask(kind: str, value: str, masked: str) -> None:
    assert partial_mask(kind, value) == masked


def test_mask_and_remove_modes_keep_no_mapping(masker: PIIMasker) -> None:
    text = f"PAN {PAN}, done"
    masked, removed = masker.mask(text, mode="mask"), masker.mask(text, mode="remove")
    assert (masked.text, masked.mapping) == ("PAN AAAPZ****C, done", {})
    assert (removed.text, removed.mapping) == ("PAN , done", {})
    assert len(masked.entities) == len(removed.entities) == 1


# ── false positives: tax text must come through unchanged ────────────────────
SNIPPETS = yaml.safe_load((FIXTURES / "snippets.yaml").read_text(encoding="utf-8"))
GOLDEN = [
    json.loads(line)
    for line in (FIXTURES.parents[1] / "eval" / "golden_set.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
]


@pytest.mark.parametrize("text", [s["text"] for s in SNIPPETS])
def test_real_snippets_are_not_masked(masker: PIIMasker, text: str) -> None:
    assert masker.mask(text).text == text


def test_golden_questions_and_answers_are_not_masked(masker: PIIMasker) -> None:
    texts = [t for g in GOLDEN for t in (g["question"], g["expected_answer"]) if t]
    assert len(texts) >= 150
    assert [t for t in texts if masker.mask(t).text != t] == []


@pytest.mark.parametrize(
    "text",
    [
        "TDS under section 194J at 10%, 80CCD(1B) up to ₹50,000, 10(13A) and 206C(7)",
        "₹1,50,000 and Rs. 12,75,000 and Rs 1500000 and INR 250000.00",
        "a turnover of ₹9876543210 and Rs. 9876543210",
        "CBDT Circular No. 3/2025 dated 20.02.2025, F. No. 275/192/2024-IT(B)",
        "Notification No. 12/2017-Central Tax (Rate), G.S.R. 691(E), S.O. 1234(E)",
        "the 28th June, 2017; 07/05/2025; 2025-04-01; August 21, 2025/Shravana 30, 1947 (Saka)",
        "Assessment Year 2026-27, FY 2025-26, tax year 2025-26",
        "Form 16, Form 26AS, Form 10BA, ITR-1, Form No. 12BB, Rule 31AA, Schedule XV",
        "HSN 9983, SAC 998231, Sl. No. 6(iii), BSR code 0510308, challan 00123, GST @ 18%",
        "Gross Salary, Net Tax Payable, Total Income, Professional Tax, Hindu Undivided Family",
        "Quote PAN, Aadhaar and GSTIN; the account number and IFSC of the bank are mandatory",
        "Name | PAN | Designation | Section | Amount",
    ],
)
def test_tax_text_is_not_masked(masker: PIIMasker, text: str) -> None:
    assert masker.mask(text).text == text
