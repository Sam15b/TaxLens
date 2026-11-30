"""Each recognizer on its own, without spaCy: what it must find and what it must leave alone.

Scores below 0.5 are not masked (``PIIMasker``'s threshold), so "found" here means 0.5 or more.
Context-word boosts need the NLP engine and are tested in ``test_pii.py``.
"""

import pytest
from presidio_analyzer import EntityRecognizer

from taxlens.security import recognizers as rec
from tests.pii import aadhaar, bad_aadhaar, verhoeff_valid


def found(text: str, *recognizers: EntityRecognizer) -> set[str]:
    return {
        text[r.start : r.end]
        for recognizer in recognizers
        for r in recognizer.analyze(text, recognizer.supported_entities, None)
        if r.score >= 0.5
    }


def test_the_verhoeff_helper_agrees_with_a_published_value() -> None:
    assert verhoeff_valid("2363") and not verhoeff_valid("2364")  # 236 -> check digit 3


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("PAN AAAPZ1234C", "AAAPZ1234C"),
        ("pan is aaapz1234c", "aaapz1234c"),
        ("(AAAPZ1234C)", "AAAPZ1234C"),
        ("ABCDE1234F", "ABCDE1234F"),  # not a real holder type, still PAN-shaped
        ("PAN No.: AAAPZ 1234 C", "AAAPZ 1234 C"),
        ("Permanent Account Number (PAN): AAAPZ1234C", "AAAPZ1234C"),
        ("PAN | AAAPZI234C |", "AAAPZI234C"),  # OCR read 1 as I
        ("PAN:\nAAAPZ1234C", "AAAPZ1234C"),
    ],
)
def test_pan_is_found(text: str, value: str) -> None:
    assert found(text, rec.pan_recognizer()) == {value}


@pytest.mark.parametrize(
    "text",
    [
        "section 80CCD(1B)",
        "MARCH 2025 A statement",  # 5 letters, 4 digits, 1 letter, but no PAN label
        "PAN is mandatory under section 139A",
        "29AAAPZ1234C1Z5",  # the PAN inside a GSTIN belongs to the GSTIN
        "Form 26AS for FY 2024-25",
        "quote PAN in correspondence",
    ],
)
def test_pan_is_not_found(text: str) -> None:
    assert found(text, rec.pan_recognizer()) == set()


@pytest.mark.parametrize("sep", ["", " ", "-"])
def test_aadhaar_with_a_valid_checksum_is_found_without_a_label(sep: str) -> None:
    number = aadhaar("29990000111", sep)
    assert found(f"seen: {number}.", *rec.aadhaar_recognizers()) == {number}


@pytest.mark.parametrize("label", ["Aadhaar No. ", "AADHAR: ", "Aadhaar card no - ", "UID "])
def test_a_labelled_aadhaar_is_found_even_with_a_bad_checksum(label: str) -> None:
    number = bad_aadhaar("29990000111")
    assert found(f"{label}{number}", *rec.aadhaar_recognizers()) == {number}


def test_aadhaar_is_not_found() -> None:
    text = f"Receipt {bad_aadhaar('29990000111')}; Aadhaar linking by 31.03.2025; ₹1,50,00,00,000"
    assert found(text, *rec.aadhaar_recognizers()) == set()


@pytest.mark.parametrize("value", ["29AAAPZ1234C1Z5", "38AAAPZ1234C1Z5", "97aaapz1234c1zk"])
def test_gstin_is_found(value: str) -> None:
    assert found(f"GSTIN: {value},", rec.gstin_recognizer()) == {value}


@pytest.mark.parametrize("text", ["AAAPZ1234C", "29AAAPZ1234C1X5", "X29AAAPZ1234C1Z5"])
def test_gstin_is_not_found(text: str) -> None:
    assert found(text, rec.gstin_recognizer()) == set()


@pytest.mark.parametrize("value", ["SBIN0001234", "hdfc0000999", "UTIB0CSBKVL"])
def test_ifsc_is_found(value: str) -> None:
    assert found(f"IFSC {value}.", rec.ifsc_recognizer()) == {value}


@pytest.mark.parametrize("text", ["SBIN1001234", "ABCDE012345", "Form 10BA0012345"])
def test_ifsc_is_not_found(text: str) -> None:
    assert found(text, rec.ifsc_recognizer()) == set()


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("A/c No. 00112233445566", "00112233445566"),
        ("a/c 123456789", "123456789"),
        ("Bank account number: 0011 2233 4455", "0011 2233 4455"),
        ("Account No. (SB): 001122334455", "001122334455"),
        ("Account No. | 001122334455 |", "001122334455"),
        ("my account number is 001122334455.", "001122334455"),
    ],
)
def test_bank_account_is_found(text: str, value: str) -> None:
    assert found(text, rec.bank_account_recognizer()) == {value}


@pytest.mark.parametrize(
    "text",
    [
        "Challan 001122334455",  # no label
        "on account of tax of 15,00,00,000",
        "on account of Rs 150000000",
        "account no. 12345678",  # 8 digits
        "account 123456789.50",  # an amount
    ],
)
def test_bank_account_is_not_found_without_an_account_label(text: str) -> None:
    assert found(text, rec.bank_account_recognizer()) == set()


@pytest.mark.parametrize(
    "value",
    [
        "+91 9999900000",
        "+91-99999-00000",
        "+919999900000",
        "9999900000",
        "99999 00000",
        "09999900000",
        "+44 20 7946 0000",
    ],
)
def test_phone_is_found(value: str) -> None:
    assert value in found(f"ph {value} (office)", *rec.phone_recognizers())


@pytest.mark.parametrize(
    "text",
    [
        "₹9999900000",
        "Rs. 9999900000",
        "9999900000.00",
        "Notification No. 12/2017",
        "FY 2025-26, AY 2026-27",
        "F. No. 275/12/2025-IT(B)",
        "dated 28.03.2025",
        "80000 to 90000",
        "1234567890",  # mobile numbers start with 6-9
    ],
)
def test_phone_is_not_found(text: str) -> None:
    assert found(text, *rec.phone_recognizers()) == set()


@pytest.mark.parametrize(
    "value", ["ravi.kumar+tax@example.co.in", "A_B@example.com", "a@mail.internal"]
)
def test_email_is_found(value: str) -> None:
    assert found(f"Write to {value}.", rec.email_recognizer()) == {value}


@pytest.mark.parametrize("text", ["GST @ 18% on fees", "@handle", "rate@4", "name @ example.com"])
def test_email_is_not_found(text: str) -> None:
    assert found(text, rec.email_recognizer()) == set()


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Mr Ravi Kumar, Mumbai", {"Ravi Kumar"}),
        ("Smt. LAKSHMI NARAYANAN\nPune", {"LAKSHMI NARAYANAN"}),
        ("Shri K. R. Narayanan is", {"K. R. Narayanan"}),
        ("Name of the assessee: Arjun Menon", {"Arjun Menon"}),
        ("| Employee | Priya Deshmukh |", {"Priya Deshmukh"}),
        ("Father's name - Suresh Kulkarni", {"Suresh Kulkarni"}),
        ("S/o P.V. Rao", {"P.V. Rao"}),
        ("I, Priya Sharma, declare", {"Priya Sharma"}),
        ("RAVI KUMAR\nPAN: AAAPZ1234C", {"RAVI KUMAR"}),
        ("to Arjun Menon (PAN AAAPZ1234C)", {"Arjun Menon"}),
    ],
)
def test_name_is_found(text: str, names: set[str]) -> None:
    assert found(text, rec.name_recognizer()) == names


@pytest.mark.parametrize(
    "text",
    [
        "the person responsible for paying",
        "name of the deductee and amount",
        "the employee shall furnish Form 12BB",
        "I, therefore, hold",
        "Permanent Account Number (PAN) of the payee",
    ],
)
def test_name_is_not_found(text: str) -> None:
    assert found(text, rec.name_recognizer()) == set()


def test_no_tax_term_is_a_name_used_in_these_tests() -> None:
    names = "ravi kumar lakshmi narayanan arjun menon priya deshmukh suresh kulkarni rao sharma"
    assert not rec.TAX_TERMS & set(names.split())
