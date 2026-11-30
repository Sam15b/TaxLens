"""Presidio recognizers for Indian PII (docs/07-security-compliance.md § 7.2).

Presidio 2.2 ships Indian recognizers but leaves them disabled, and their defaults miss real
documents, so every recognizer TaxLens uses is listed here and nothing else is loaded:

- **PAN:** Presidio's recognizer with our patterns. Its own rate a PAN with an unusual 4th letter
  at 0.1, which stays under the threshold even next to the word "PAN".
- **Aadhaar:** Presidio's checksum-validated recognizer, plus one for a *labelled* number, where a
  bad checksum means a typo or OCR error in a real Aadhaar, not a random number.
- **GSTIN:** ours. Presidio's rejects state codes above 37 (38 is Ladakh, 97 is other territory).
- **Email:** ours. Presidio's validates the domain with ``tldextract``, which downloads the public
  suffix list on first use and lets addresses on internal domains through unmasked.

Patterns that need a label ("A/c No.", "PAN") check it with a lookbehind, so only the value is
replaced. Presidio compiles patterns with IGNORECASE; ``(?-i:...)`` turns that off locally.
"""

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer
from presidio_analyzer.predefined_recognizers import (
    InAadhaarRecognizer,
    InPanRecognizer,
    PhoneRecognizer,
)

# Longer tokens (ids, hashes, URLs) around a match are not the entity we look for.
_START = r"(?<![A-Za-z0-9])"
_END = r"(?![A-Za-z0-9])"
# Between a label and its value: ": ", " - ", " No. ", a table bar, a line break.
_SEP = r"[\s.:|#\-–]{0,10}"
_NO = r"(?:\s*\(?(?:no|nos|number|num)\b\.?\)?)?"


def pan_recognizer() -> EntityRecognizer:
    label = r"(?<=\b(?:PAN|permanent\s+account\s+number)\b(?:\s*\(PAN\))?" + _NO + _SEP + ")"
    return InPanRecognizer(
        patterns=[
            # 4th letter: the holder type (P = individual, C = company, H = HUF, ...).
            Pattern("PAN", _START + r"[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]" + _END, 0.9),
            Pattern("PAN (any 4th letter)", _START + r"[A-Z]{5}\d{4}[A-Z]" + _END, 0.7),
            Pattern("PAN (labelled, spaced)", label + r"[A-Z]{5}[ -]?\d{4}[ -]?[A-Z]" + _END, 0.9),
            # OCR mixes up O/0, I/1, S/5: any 10 characters with 3+ digits after the label.
            Pattern("PAN (labelled, OCR)", label + r"(?=(?:[A-Z]*\d){3})[A-Z0-9]{10}" + _END, 0.8),
        ],
        name="PanRecognizer",
    )


def aadhaar_recognizers() -> list[EntityRecognizer]:
    label = r"(?<=\b(?:aadhaar|aadhar|adhaar|UIDAI|UID)\b(?:\s+card)?" + _NO + _SEP + ")"
    labelled = PatternRecognizer(
        supported_entity="IN_AADHAAR",
        name="LabelledAadhaarRecognizer",
        patterns=[
            Pattern("Aadhaar (labelled)", label + r"\d{4}[ :-]?\d{4}[ :-]?\d{4}" + _END, 0.95)
        ],
    )
    return [InAadhaarRecognizer(), labelled]


def gstin_recognizer() -> EntityRecognizer:
    return PatternRecognizer(
        supported_entity="IN_GSTIN",
        name="GstinRecognizer",
        patterns=[
            # state code + PAN + registration number + Z + check character
            Pattern("GSTIN", _START + r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]" + _END, 0.95)
        ],
    )


def ifsc_recognizer() -> EntityRecognizer:
    return PatternRecognizer(
        supported_entity="IN_IFSC",
        name="IfscRecognizer",
        patterns=[Pattern("IFSC", _START + r"[A-Z]{4}0[A-Z0-9]{6}" + _END, 0.85)],
    )


def bank_account_recognizer() -> EntityRecognizer:
    label = (
        r"(?<=\b(?:a/?c|acct|account)\b" + _NO + r"(?:\s*\([^)\n]{0,15}\))?(?:\s+is)?" + _SEP + ")"
    )
    return PatternRecognizer(
        supported_entity="BANK_ACCOUNT",
        name="BankAccountRecognizer",
        patterns=[
            Pattern(
                "Account number (labelled)", label + r"\d(?:[ -]?\d){8,17}(?![,.]?\d)" + _END, 0.9
            ),
            # Without a label, only a bank-like word just before it lifts this over the threshold.
            Pattern("Account number (context)", r"(?<![\w.,/-])\d{9,18}(?![\w]|[.,/-]\d)", 0.2),
        ],
        context=["bank", "account", "a/c", "savings", "ifsc"],
    )


def phone_recognizers() -> list[EntityRecognizer]:
    # An amount ("Rs 9876543210") has the shape of a mobile number: the currency sign rules it out.
    not_amount = r"(?<!(?:₹|\bRs\.?|\bINR)\s?)"
    indian = PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="IndianPhoneRecognizer",
        patterns=[
            Pattern(
                "Mobile with +91",
                r"(?<![\w+])(?:\+|00)91[ -]?(?:\(0\)|0)?[ -]?[6-9]\d{2}[ -]?\d{2}[ -]?\d[ -]?\d{4}"
                + _END,
                0.9,
            ),
            Pattern(
                "Mobile",
                r"(?<![\w.,/+-])" + not_amount + r"0?[6-9]\d{4}[ -]?\d{5}(?![\w]|[.,/-]\d)",
                0.6,
            ),
            Pattern(
                "International", r"(?<![\w+])\+[1-9]\d{0,2}(?:[ -]?\(?\d{2,5}\)?){2,4}" + _END, 0.6
            ),
        ],
    )
    # Everything else phonenumbers accepts for India (landlines, 3-4-3 grouping): 0.4 on its own,
    # so it needs a word that is about phones. Presidio's default list has "number", which would
    # also lift circular and notification numbers.
    general = PhoneRecognizer(
        supported_regions=("IN",),
        context=["phone", "telephone", "mobile", "cell", "whatsapp", "landline", "fax"],
    )
    return [indian, general]


def email_recognizer() -> EntityRecognizer:
    return PatternRecognizer(
        supported_entity="EMAIL_ADDRESS",
        name="EmailRecognizer",
        patterns=[
            Pattern(
                "Email",
                r"(?<![A-Z0-9._%+-])[A-Z0-9._%+'-]{1,64}@[A-Z0-9-]{1,63}(?:\.[A-Z0-9-]{1,63}){1,8}",
                0.95,
            )
        ],
    )


def custom_recognizers() -> list[EntityRecognizer]:
    return [
        pan_recognizer(),
        *aadhaar_recognizers(),
        gstin_recognizer(),
        ifsc_recognizer(),
        bank_account_recognizer(),
        *phone_recognizers(),
        email_recognizer(),
    ]
