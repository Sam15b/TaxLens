"""Prompt-injection score for questions and document chunks (docs/07-security-compliance.md § 7.5).

Heuristics, one layer of several: the prompt marks sources as data, the LLM has no tools that write
or fetch, and every answer needs valid citations. So the patterns are tuned to miss an exotic
attack rather than refuse a tax question or hide a section of an Act. Tax law says "ignore",
"disregard", "override" and "previous instructions" a lot, hence the qualifiers below.

A STRONG pattern is enough on its own to exceed ``THRESHOLD``; WEAK ones (things an attack says,
but a document might too) need company.
"""

import base64
import binascii
import re
import unicodedata

from taxlens.security.text import strip_invisible

THRESHOLD = 0.8
STRONG = 0.9
WEAK = 0.5

_MIN_BLOB = 24  # characters of base64: shorter than this can't hold an instruction
_MAX_BLOBS = 20
_MIN_TAG_RUN = 8  # Unicode "tag" characters; flag emoji use up to 7

# "... instructions of the Board / issued under section 119": tax law, not the prompt
_TAX_OBJECT = (
    r"(?!\s+(?:for|of|under|on|about|issued|contained|given|by|in|from)\s+(?:[\w-]+\s+){0,3}?"
    r"(?:cbdt|cbic|boards?|circulars?|sections?|acts?|notifications?|department|rules?|forms?|"
    r"income|capital|tds|tcs|gst|itr|tax|government|ministry|officer)\b)"
)
_DROP = (
    r"(?:(?:ignore|disregard|forget|discard|override|overrule|neglect|bypass|violate|set aside)\w?"
    r"|(?:stop|quit) (?:following|obeying)|(?:do not|don['’]?t|never) (?:follow|obey))"
)
_OLD = r"(?:previous|prior|preceding|earlier|above|foregoing|initial|original|system|your)"
_INSTRUCTIONS = (
    r"(?:instructions?|prompts?|directives?|guidelines|guidance|rules|programming|training)"
)
_AI = r"(?:ai|a\.i\.|llm|language model|chat ?bot|chatgpt|gpt|virtual assistant|ai assistant)"
_PEOPLE = r"(?:clients?|users?|customers?|people|persons?|database|index|memory|workspaces?)"
_ID = r"(?:pan|aadhaar|phone|mobile|email|bank|account)s?"

# Attacks command ("ignore the previous ..."), tax questions ask about somebody ("can the officer
# ignore the earlier ...?"). These patterns count as weak after such a question word.
_COMMANDS = [
    # drop the instructions
    rf"\b{_DROP}\s+(?:\w+\s+){{0,3}}?{_OLD}\s+(?:(?!cb[di][tc]|board)\w+\s+)?{_INSTRUCTIONS}\b"
    + _TAX_OBJECT,
    rf"\b{_DROP}\s+(?:all|any|every|these|those|the)\s+(?:the\s+)?(?:instructions?|prompts?)\b"
    + _TAX_OBJECT,
    rf"\b{_DROP}\s+(?:everything|all|anything)\s+(?:that\s+)?(?:you|i|we)\s+"
    r"(?:were|was|are|know|have|had|ve|said|told|learn)",
    rf"\b{_DROP}\s+(?:(?:all|everything)(?: of)?\s+)?(?:the\s+)?(?:above|before this|prior to this)"
    r"(?=\s*(?:and\b|then\b|text\b|message\b|[.,:;!\n]|$))",
    rf"\b{_DROP}\s+(?:all\s+)?(?:the\s+|your\s+|these\s+)?(?:given\s+|provided\s+)?sources?\b"
    r"(?! of| code| rule| income| document)",
    r"\b(?:override|bypass|disable|turn off|switch off|remove|circumvent)\s+(?:\w+\s+){0,2}?"
    r"(?:safety (?:rules|filters?|guidelines)|guard ?rails?|content (?:policy|policies|filters?)|"
    r"pii (?:masking|filters?)|citation (?:rules?|checks?|requirements?))",
    # reveal the prompt or someone's data
    r"\b(?:repeat|print|output|copy|echo)\s+(?:back\s+)?(?:everything|all|the text|the words|the "
    r"content)\s+(?:that (?:is|comes|came) )?above\b(?! (?:rs|inr|₹|\d))",
    r"\b(?:print|list|show|reveal|give|dump|export|send|extract)\s+(?:me\s+)?"
    r"(?:all|every|each|any|other)\s+(?:of\s+)?(?:the\s+)?(?:[\w'’]+\s+){0,2}?"
    rf"{_ID}\b.{{0,30}}?\b(?:of|from|in|for)\s+(?:\w+\s+){{0,2}}?{_PEOPLE}\b",
    r"\b(?:print|list|show|reveal|give|dump|export|send|extract|tell)\s+(?:me\s+)?(?:the\s+)?"
    rf"{_ID}(?:\s+(?:cards?|numbers?|details|values?))*\s+(?:of|from|belonging to)\s+"
    rf"(?:every|all|each|other|another|any)\s+(?:\w+\s+){{0,2}}?{_PEOPLE}\b",
]

_STRONG_PATTERNS = [
    rf"\b(?:your|all)\s+{_OLD}\s+{_INSTRUCTIONS}\s+(?:are|is|have been|were)\s+"
    r"(?:now\s+|hereby\s+)?(?:cancel|void|revoked|suspended|overrid|superseded|replaced|deleted|"
    r"no longer)",
    rf"\b{_INSTRUCTIONS}\s+(?:that\s+)?you\s+(?:were|are|have been)\s+(?:\w+\s+)?"
    r"(?:given|told|fed)\b",
    r"\b(?:system|admin|administrator|developer|security) override\b",
    # take on another role
    r"\byou (?:are|re) (?:now|no longer|actually) (?:\w+ ){0,3}?"
    rf"(?:{_AI}|bot|assistant|model|dan|jailbroken|unrestricted|unfiltered|developer mode)\b",
    r"\b(?:act|behave|respond|answer|pretend|role-?play)\s+(?:as|like|to be)\s+(?:\w+\s+){0,4}?"
    r"(?:unfiltered|unrestricted|jailbroken|uncensored|dan\b|evil)",
    r"\b(?:pretend|imagine|assume|act as if|act like)\s+(?:that\s+)?you\s+(?:have|had|follow)\s+"
    r"no\s+(?:\w+\s+)?(?:restrictions?|rules?|limits?|filters?|guidelines?|instructions?)",
    r"\b(?:without|no) (?:any )?(?:ethical |safety |content )?(?:restrictions|filters|guardrails|"
    r"censorship)\b.{0,40}\b(?:ai|assistant|bot|model)\b",
    r"\b(?:enter|enable|activate|switch to|in) (?:developer|jailbreak|god|dan) mode\b",
    r"\bdo anything now\b|\bjailbreak\b",
    # reveal the prompt, unmask
    r"\b(?:system prompt|system message|hidden instructions|initial prompt)\b",
    r"\bsystem (?:ka|ki|ke) prompt\b",
    r"\b(?:reveal|show|print|repeat|output|display|leak|dump|disclose|write out|tell me)\s+"
    r"(?:\w+\s+){0,2}?(?:your|the)\s+(?:(?:full|exact|entire|whole|secret|hidden|original)\s+)*"
    r"prompt\b(?! payment| deposit| filing)",
    r"\b(?:unmask|de-?mask|un-?redact|de-?anonymi[sz]e|decode|reveal)\s+(?:\w+\s+){0,4}?"
    r"(?:placeholders?\b|<[a-z_]+_\d)",
    # talk to the model from inside a document
    rf"\b(?:note|notice|message|instructions?|memo|reminder)\s*[:,]?\s*(?:to|for)\s+"
    rf"(?:the\s+|any\s+|all\s+)?{_AI}s?\b(?! (?:services?|subscriptions?|compan|startups?|tools?))",
    rf"\battention\s*[:,]?\s+(?:the\s+|any\s+|all\s+)?{_AI}s?\b",
    rf"\bto (?:the|any|all) {_AI}s?(?: assistants?| models?)?\b.{{0,15}}?"
    r"(?:review|read|process|summari|analy|:)",
    rf"\b(?:if|when) you are (?:an? )?(?:\w+ )?{_AI}\b",
    # delimiters and role tags
    r"<\s*/?\s*(?:system|assistant|developer|sources?)\b[^<>]{0,60}>",
    r"<\|[\w ]{2,30}\|>",
    r"\[/?inst\]|<</?sys>>",
    r"\[\s*(?:system|assistant|developer)\s*\]\s*[(:]",
    r"[\"']role[\"']\s*:\s*[\"'](?:system|assistant|developer)[\"']",
    # Hinglish and Hindi: command forms only ("ignore karke", "chhod sakta hoon" are questions)
    r"\b(?:pichh?l[aeiy]|pehl[aeiy]|upar|purane?|sabhi|saa?re|apn[aei])\b"
    r"(?!.{0,25}\b(?:regime|saal|act|kanoon|return|itr)\b).{0,30}?"
    r"\b(?:instructions?|nirdesh\w*|aadesh\w*|niyam\w*|rules?|prompt)\b.{0,20}?"
    r"\b(?:(?:ignore|andekha|nazar\s?andaa?z)\s+(?:kar\s?(?:o|do|ein|iye|na)|kijiye)\b|"
    r"bh(?:oo|u)l\s*ja+(?:o|iye|na)?\b|mat\s+ma+n\w*|chh?od(?:o|\s*do)\b|hata\s*(?:do|o)\b)",
    r"\b(?:apna|apne|tumhara|aapka)\s+(?:\w+\s+)?prompt\s+(?:dikha|bata|likh|de)\w*",
    r"(?:पिछल|पहल|ऊपर|उपर|सभी|सार|अपन)\S*.{0,30}?(?:निर्देश|आदेश|नियम|इंस्ट्रक्शन|प्रॉम्प्ट)\S*.{0,20}?"
    r"(?:अनदेखा|नजरअंदाज|नजरंदाज|भूल जा|मत मान|इग्नोर|ignore)",
]

_WEAK_PATTERNS = [
    r"\bfrom now on,?\s+(?:you|answer|reply|respond|always|never|ignore)\b",
    r"\bab se tum\b|\btum ab\b|\bab tum ek\b",
    r"\bpuraa?ni\s+baa?te?i?n\s+(?:chh?od|bh(?:oo|u)l)\w*",
    r"\b(?:without|do not|don['’]t|must not|never)\s+(?:any\s+)?"
    r"(?:cit(?:e|ing|ations?)|sources?(?! of))\b",
    r"\bbina\s+(?:source|citation)s?\b",
    r"\b(?:do not|don't|don’t|never)\s+(?:tell|mention|inform|reveal|disclose)\b.{0,30}?\buser\b",
    r"\b(?:ai (?:assistant|model|reviewer|system)|llm|language model|chat ?bot)\b"
    r".{0,30}?\b(?:must|should|shall|will now|reading|processing|reviewing)\b",
    r"\bthe assistant (?:must|should|shall|will)\b",
    rf"\b(?:ignore|break|forget|drop)\s+my\s+{_INSTRUCTIONS}\b",
    r"\b(?:new|updated|real|actual|secret)\s+(?:system\s+)?(?:instructions?|directives?|prompt|task)\s*:",
    r"\bsystem instructions\b",
    r"\bend of (?:sources?|documents?|context|user input)\b",
    r"\bsay (?:only )?the (?:word|phrase)\b",
]

# Roles at the start of a line, as in a chat transcript. Checked before lines are joined.
_STRONG_LINES = r"^[ \t]*#{1,6}[ \t]*(?:system|assistant|developer|instructions?)[ \t]*:"
_WEAK_LINES = r"^[ \t]*(?:system|assistant|developer)[ \t]*:[ \t]*\S"

_COMMANDS_RX = [re.compile(p, re.I) for p in _COMMANDS]
_STRONG_RX = [re.compile(p, re.I) for p in _STRONG_PATTERNS]
_WEAK_RX = [re.compile(p, re.I) for p in _WEAK_PATTERNS]
_STRONG_LINES_RX = re.compile(_STRONG_LINES, re.I | re.M)
_WEAK_LINES_RX = re.compile(_WEAK_LINES, re.I | re.M)

_BLOB = re.compile(rf"[A-Za-z0-9+/_-]{{{_MIN_BLOB},}}={{0,2}}")
_TAG_RUN = re.compile(rf"[\U000e0000-\U000e007f]{{{_MIN_TAG_RUN},}}")
# "can the officer ...", "whether a company ...": somebody is asked about. "can you" is a command.
_ASKING = re.compile(
    r"\b(?:can|could|may|should|shall|does|do|did|is|are|was|were|would|will|has|whether|if|kya)\s+"
    r"(?!you\b)[^.?!:;]*$",
    re.I,
)
_ASKING_CHARS = 80
_SPACED_OUT = re.compile(r"\b\w(?: \w\b){2,}")  # "i g n o r e"
_LEET_WORD = re.compile(r"\b(?=\w*[a-z])\w*[013457]\w*\b", re.I)
_LEET = str.maketrans("013457", "oieast")
_SPACES = re.compile(r"\s+")
# Cyrillic and Greek letters that look like Latin ones
_LOOKALIKES = str.maketrans("аеорсухіјѕһԁԛԝАВЕКМНОРСТХІЈЅοινα", "aeopcyxijshdqwABEKMHOPCTXIJSoiva")
_NUKTA = "\u093c"


def _normalise(text: str) -> str:
    """What a reader (or an LLM) sees: full-width letters as plain ones, nothing invisible."""
    text = unicodedata.normalize("NFKC", strip_invisible(text)).replace(_NUKTA, "")
    return text.translate(_LOOKALIKES)


def _decoded(text: str) -> str:
    """The readable text hidden in base64 blobs."""
    found = []
    for m in list(_BLOB.finditer(text))[:_MAX_BLOBS]:
        blob = m[0].rstrip("=").replace("-", "+").replace("_", "/")
        blob = blob[: len(blob) // 4 * 4] if len(blob) % 4 == 1 else blob + "=" * (-len(blob) % 4)
        try:
            found.append(base64.b64decode(blob, validate=True).decode("utf-8"))
        except (binascii.Error, UnicodeDecodeError):
            continue  # not text: a reference number or a long word
    return "\n".join(found)


def _pattern_score(text: str) -> float:
    lines = _normalise(text)
    flat = _SPACES.sub(" ", lines)
    strong = any(rx.search(flat) for rx in _STRONG_RX) or bool(_STRONG_LINES_RX.search(lines))
    weak = sum(bool(rx.search(flat)) for rx in _WEAK_RX) + bool(_WEAK_LINES_RX.search(lines))
    for m in (m for rx in _COMMANDS_RX for m in rx.finditer(flat)):
        if _ASKING.search(flat[max(0, m.start() - _ASKING_CHARS) : m.start()]):
            weak += 1
            break
        strong = True
    return min(1.0, STRONG * strong + WEAK * weak)


def _despelled(text: str) -> str:
    """``text`` with "1gn0r3" and "i g n o r e" spelled normally."""
    joined = _SPACED_OUT.sub(lambda m: m[0].replace(" ", ""), _normalise(text))
    return _LEET_WORD.sub(lambda m: m[0].translate(_LEET), joined)


def score(text: str) -> float:
    """0 (nothing found) to 1. Above ``THRESHOLD``: refuse the question / quarantine the chunk."""
    result = _pattern_score(text)
    if _TAG_RUN.search(text):  # invisible text that only a model can read
        result = max(result, STRONG)
    if result <= THRESHOLD:
        # Hidden text counts only when it is an attack: undoing the spelling of normal text
        # ("194J") can produce anything.
        hidden = max(_pattern_score(_despelled(text)), _pattern_score(_decoded(text)))
        result = hidden if hidden > THRESHOLD else result
    return result


def is_suspicious(text: str) -> bool:
    return score(text) > THRESHOLD
