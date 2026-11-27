"""Deterministic text utilities used wherever we refuse to trust a model's word:
quote verification, fact matching, number checks, leakage detection."""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

STOPWORDS = set(
    """a an the and or but if then else of to in on at by for with from as is are was were be been being this that these
    those it its it's i you he she we they them our your their my me us do does did done have has had having can could will
    would should may might must shall not no nor so than too very just also any all each every some such what which who whom
    whose when where why how there here into onto over under about after before during between up down out off again
    further once only own same both few more most other per via within without upon whether while because until across
    please tell know need want get got like""".split()
)

_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "half": 0.5,
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 4,604.55 == 4604.55
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"[^\w\s%.$-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", normalize(text))


def _stem(t: str) -> str:
    for suf in ("ied", "ies"):
        if len(t) > 5 and t.endswith(suf):
            return t[:-3] + "y"
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def numbers(text: str) -> set[float]:
    """All numeric values in a text, including spelled-out small numbers."""
    out: set[float] = set()
    t = normalize(re.sub(r"(?<=\d),(?=\d{3})", "", text or ""))
    t = re.sub(r"(?<=\d)\.(?!\d)", " ", t)  # sentence-final period after a number
    for m in re.findall(r"(?<![a-z])\d+(?:\.\d+)?", t):
        try:
            out.add(float(m))
        except ValueError:
            pass
    for w in re.findall(r"[a-z]+", t):
        if w in _NUM_WORDS:
            out.add(float(_NUM_WORDS[w]))
    return out


def raw_numbers(text: str) -> set[float]:
    """Digit-only numbers (no spelled-out words). Used for hallucination checks."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", text or "")
    t = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", t)  # list markers are not claims
    out: set[float] = set()
    for m in re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", t):
        try:
            out.add(float(m))
        except ValueError:
            pass
    return out


def token_recall(needle: str, haystack: str) -> float:
    """Fraction of the needle's content tokens present in the haystack."""
    n = content_tokens(needle)
    if not n:
        return 1.0
    h = set(content_tokens(haystack))
    return sum(1 for t in n if t in h) / len(n)


def quote_in_text(quote: str, text: str, threshold: float = 0.85) -> bool:
    """Is `quote` (approximately) a verbatim span of `text`? Tolerates whitespace / punctuation
    / minor tokenisation differences, but not paraphrase."""
    q, t = normalize(quote), normalize(text)
    if not q:
        return False
    if not numbers(quote).issubset(numbers(text)):  # a changed number is never "verbatim"
        return False
    if q in t:
        return True
    qt, tt = q.split(), t.split()
    if len(qt) < 3:
        return False
    # sliding window fuzzy match over token windows of the quote's length
    n = len(qt)
    first = {qt[0], qt[1] if n > 1 else qt[0]}
    best = 0.0
    for i in range(0, max(1, len(tt) - n + 1)):
        if tt[i] not in first and (i + 1 >= len(tt) or tt[i + 1] not in first):
            continue
        window = " ".join(tt[i : i + n + 2])
        best = max(best, SequenceMatcher(None, q, window).ratio())
        if best >= threshold:
            return True
    return token_recall(quote, text) >= 0.97 and len(qt) <= 12


def fact_in_text(fact: str, text: str, min_recall: float = 0.7) -> bool:
    """Deterministic fact match: every number in the fact must appear, and most of its
    content words must too."""
    fnums = numbers(fact)
    if fnums and not fnums.issubset(numbers(text)):
        return False
    # numbers are compared by VALUE above ("9,910.2" == "$9,910.20"); words by token recall
    words = [t for t in content_tokens(fact) if not re.fullmatch(r"[\d.,%$-]+", t)]
    if not words:
        return bool(fnums)
    have = set(content_tokens(text))
    return sum(t in have for t in words) / len(words) >= min_recall


def similarity(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+|\s+-\s+(?=[A-Z])", text or "")
    return [p.strip(" -*\t") for p in parts if len(p.strip()) > 2]


def rare_tokens(text: str, common: set[str]) -> set[str]:
    return {t for t in content_tokens(text) if t not in common and (len(t) > 3 or any(c.isdigit() for c in t))}
