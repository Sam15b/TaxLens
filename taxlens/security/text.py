"""Text clean-up shared by the PII masker's callers and the injection scorer."""

import re

# Characters that render as nothing: soft hyphen, zero-width space, bidi controls, word joiner, BOM,
# and the Unicode "tag" block. One of them inside a PAN hides it from every pattern.
# ZWNJ and ZWJ (200C, 200D) stay after an Indic letter, where they are part of the spelling.
_INVISIBLE = re.compile(
    "[\u00ad\u200b\u200e\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
    "|(?<![\u0900-\u0d7f])[\u200c\u200d]"
)


def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text)
