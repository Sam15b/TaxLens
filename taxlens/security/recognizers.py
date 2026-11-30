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
_NO = r"(?:\s*\(?(?:n[o0]s?|number|num)\b\.?\)?)?"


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
            Pattern(
                "Account number (context)",
                r"(?<![A-Za-z0-9.,/-])\d{9,18}(?![A-Za-z0-9]|[.,/-]\d)",
                0.2,
            ),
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
                r"(?<![A-Za-z0-9+])(?:\+|00)91[ -]?(?:\(0\)|0)?[ -]?[6-9](?:[ -]?\d){9}" + _END,
                0.9,
            ),
            Pattern(
                "Mobile",
                r"(?<![A-Za-z0-9.,/+-])"
                + not_amount
                + r"0?[6-9]\d{4}[ -]?\d{5}(?![A-Za-z0-9]|[.,/-]\d)",
                0.6,
            ),
            Pattern(
                "International",
                r"(?<![A-Za-z0-9+])\+[1-9]\d{0,2}(?:[ -]?\(?\d{2,5}\)?){2,4}" + _END,
                0.6,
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
                r"(?<![A-Z0-9._%+-])[A-Z0-9._%+'-]{1,64}@(?:[A-Z0-9-]{1,63}\.){1,8}[A-Z][A-Z0-9-]{1,62}",
                0.95,
            )
        ],
    )


# A name on one line: 1-4 capitalised words or initials ("R. K. Sharma", "RAVI KUMAR").
_NAME_WORD = r"(?-i:[A-Z](?:[a-z'’]+[A-Z]?[a-z]*|[A-Z]+)?)(?![A-Za-z0-9])\.?"
_NAME = _NAME_WORD + r"(?:[ ]?(?<=[ .])" + _NAME_WORD + r"){0,3}"
_TITLE = r"(?:mr|mrs|ms|miss|shri|shrimati|sri|smt|kumari|late|dr)\b\.?[ ]+"


def name_recognizer() -> EntityRecognizer:
    """Names that forms introduce with a title or a label.

    The small spaCy model misses Indian names in exactly these places (tables, all caps, after
    "Shri"). Tax words that slip in ("Name | PAN") are dropped later, in ``PIIMasker``.
    """
    role = (
        r"(?:employee|assessee|deductee|payee|taxpayer|individual|person|director|partner|"
        r"proprietor|nominee|father|mother|husband|wife|spouse|(?:account\s+)?holder)"
    )
    label = (
        r"(?<=\b(?:name(?:\s+of\s+(?:the\s+)?" + role + r")?|" + role + r"(?:['’]?s)?"
        r"(?:\s+name)?)[ ]{0,3}[:|\-–][ ]{0,3}(?:" + _TITLE + ")?)"
    )
    relation = r"(?<=\b(?:[sdwc]/o\b|(?:son|daughter|wife)\s+of\b)\.?[ ]+(?:" + _TITLE + ")?)"
    before_pan = r"(?=[ ]?[\s,(|;-]\s?PAN\b\W{0,5}[A-Z]{5}[ -]?\d{4}[ -]?[A-Z])"
    return PatternRecognizer(
        supported_entity="PERSON",
        name="IndianNameRecognizer",
        patterns=[
            Pattern("Name after a title", r"(?<=\b" + _TITLE + ")" + _NAME, 0.8),
            Pattern("Name after a label", label + _NAME, 0.8),
            Pattern("Name after a relation", relation + _NAME, 0.8),
            Pattern("Declarant", r"(?<=\bI,[ ]?)" + _NAME + "(?=,)", 0.8),
            # "RAVI KUMAR\nPAN: AAAPZ1234C", "Ravi Kumar (PAN AAAPZ1234C)"
            Pattern("Name before a PAN", r"(?<![\w.])" + _NAME + before_pan, 0.8),
        ],
    )


# Words of tax forms that name models take for people ("Gross Salary", "Schedule XV"). Only words
# that aren't also given names or surnames: this list must never leave a name unmasked.
TAX_TERMS = frozenset(
    """
    aadhaar aadhar account act address advance allowance allowances amended amount annexure
    annual appeal appellate applicable assessee assessing assessment audit authority bank basic
    bima board branch business buyer capital cbdt cbic cell central cess cgst challan chapter
    circular cit clause code column commissioner company computation council crore database
    deducted deductee deduction deductions deductor department deposit deposited deptt
    description designation details dgit director directorate dividend due education email
    employee employer exempt exemption explanation family finance financial form gazette
    government gross gst gstin hindi hindu hra hsn huf ifsc igst income india individual
    information interest invoice itr lakh law limited lok loss ltd medical ministry mobile name
    net nil notification number numbers official paid pan part payable payee payment penalty
    pension permanent perquisite perquisites phone policy previous professional profit provident
    proviso public quarter quarterly rajya rate rebate receipt recipient refund regime
    registration reimbursement relief rent return revenue royalty rs rule rules rupees sabha sac
    salary savings schedule secretary section seller senior serial service services sgst
    signature sl slab spokesperson standard statement status subsection supplier surcharge tan
    tax taxable taxation taxpayer tcs tds threshold total tribunal turnover uid uidai
    undersigned undivided union utgst value vendor verification winnings year yojana
    """.split()
)
# Saka-calendar dates in Gazette mastheads ("Shravana 30, 1947"): several months are also names.
SAKA_DATE = (
    r"\b(?:chaitra|vaisakha|vaishakha|jyaistha|jyeshtha|asadha|ashadha|shravana|sravana|bhadra|"
    r"bhadrapada|asvina|ashvina|kartika|agrahayana|pausa|pausha|magha|phalguna)"
    r"\s+\d{1,2},?\s+\d{4}\b"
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
        name_recognizer(),
    ]
