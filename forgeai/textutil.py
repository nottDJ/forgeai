"""Deterministic text checks used everywhere the pipeline must not trust the model."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

NUM_RE = re.compile(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?")
_STOP = set("a an the of to in on for and or is are be by with as at from that this it its".split())


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"[^a-z0-9%.$/\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def numbers(s: str) -> set[str]:
    out = set()
    for m in NUM_RE.findall(s or ""):
        v = m.replace(",", "").rstrip(".").lstrip("+")
        try:
            f = float(v.rstrip("%"))
            out.add(str(int(f)) if f.is_integer() else str(round(f, 4)))
        except ValueError:
            continue
    return out


def contains_verbatim(haystack: str, needle: str, threshold: float = 0.85) -> bool:
    """True if needle appears in haystack exactly or near-exactly (OCR/whitespace tolerant)."""
    h, n = norm(haystack), norm(needle)
    if not n:
        return False
    if n in h:
        return True
    if len(n) < 12:
        return False
    sm = SequenceMatcher(None, h, n, autojunk=False)
    m = sm.find_longest_match(0, len(h), 0, len(n))
    if m.size / len(n) >= threshold:
        return True
    # sliding window ratio for long needles
    win = len(n)
    best = 0.0
    step = max(1, win // 4)
    for i in range(0, max(1, len(h) - win + 1), step):
        best = max(best, SequenceMatcher(None, h[i:i + win], n, autojunk=False).ratio())
        if best >= threshold:
            return True
    return False


def fact_in_answer(fact: str, answer: str) -> bool:
    """Deterministic fact match: all numbers must match; otherwise strong token overlap."""
    fnums, anums = numbers(fact), numbers(answer)
    if fnums and not fnums <= anums:
        return False
    if norm(fact) in norm(answer):
        return True
    ft = [t for t in norm(fact).split() if t not in _STOP]
    if not ft:
        return False
    at = set(norm(answer).split())
    overlap = sum(1 for t in ft if t in at or (len(t) > 4 and any(a.startswith(t[:5]) for a in at))) / len(ft)
    return overlap >= (0.6 if fnums else 0.75)


REFUSAL_RE = re.compile(
    r"(i (do not|don't|cannot|can't|am unable to|am not able to)|i'm (unable|not able|sorry)|unable to (answer|help|provide)"
    r"|not (covered|available|mentioned|included|specified|provided|found) in|outside (of )?(my|the) scope|no information"
    r"|(does|do) not (cover|contain|include|specify|mention|provide|state)|do not have (information|details|that)|not able to (help|answer|provide)"
    r"|please (contact|reach out|consult)|can't help with|cannot help with|beyond (my|the) scope)", re.I)


def looks_like_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(text or ""))
