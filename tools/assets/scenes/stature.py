"""A child's height: the share of a grown figure's height at an age (stdlib).

The library's figures are built on a grown body. A person the book's look sheet gives an age under sixteen ("a girl
of about 7") is staged at that age's share of a grown height (median growth, rounded): the scene scales the figure,
and lifts it by what the scaling takes from the height of the seat or bed under it.
"""
from __future__ import annotations

import re

# (the median height at each age over a grown man's, 176 cm: CDC growth charts. The table before stood every child
# 3-5% tall, a boy of 12 at 1.59 m beside men of 1.78 m, and he read as a short man, 12-02)
SHARE = [(0, 0.29), (1, 0.43), (2, 0.49), (4, 0.58), (6, 0.66), (8, 0.73), (10, 0.78), (12, 0.845), (14, 0.93),
         (16, 0.98), (18, 1.0)]


def age_of(look: str | None) -> int | None:
    m = re.search(r"\bof about (\d+)\b", look or "")
    return int(m.group(1)) if m else None


# A grown person's height, where the look line speaks of it. The library's figures stand at one height for a man
# and one for a woman (characters/choose_mh.py: 180 and 165 cm); a tall man beside a short one were staged the same
# and the difference was the drawing's to invent (11-28). A stated measure is taken as it is; else a word for the
# person's own height, read only where it is said of the person or their build and never of a thing they wear
# ("a tall man", "short and stout", "tall, lean", but not "a tall hat", "short hair").
BASE_CM = {"man": 180.0, "woman": 165.0}
WORDS = {"towering": 1.09, "very tall": 1.08, "tall": 1.05, "rather tall": 1.03, "rather short": 0.97, "short": 0.94,
         "small": 0.94, "petite": 0.93, "very short": 0.90, "very small": 0.90, "tiny": 0.90}
OF_PERSON = ("man", "woman", "lady", "gentleman", "fellow", "figure", "person", "build", "frame", "stature", "and",
             "but", "for", "with", "in", "of", "slim", "lean", "thin", "spare", "slender", "stout", "broad", "heavy",
             "heavyset", "burly", "wiry", "gaunt", "stocky", "plump", "elderly", "old", "young", "middle")
ADULT_RANGE = (0.85, 1.15)


def _sex(look: str) -> str:
    return "woman" if re.search(r"\b(woman|lady|girl)\b", look.lower()) else "man"


def adult_scale(look: str | None) -> float:
    """1.0 where the look says nothing of the person's height, else its share of the figure's own height."""
    t = (look or "").lower()
    if not t:
        return 1.0
    cm = None
    m = re.search(r"\b(\d)\s*(?:ft|feet|foot|')\s*(\d{1,2})?", t)
    if m:
        cm = int(m.group(1)) * 30.48 + int(m.group(2) or 0) * 2.54
    m = re.search(r"\b(1\d{2}|2[0-2]\d)\s*cm\b", t)
    if m:
        cm = float(m.group(1))
    m = re.search(r"\b([12]\.\d{1,2})\s*(?:m|metres?|meters?)\b", t)
    if m:
        cm = float(m.group(1)) * 100
    lo, hi = ADULT_RANGE
    if cm:
        return round(min(hi, max(lo, cm / BASE_CM[_sex(t)])), 3)
    if re.search(r"\b(middle|average|medium|ordinary) (height|stature)\b", t):
        return 1.0
    for m in re.finditer(r"\b(?:(very|rather) )?(towering|tall|short|small|petite|tiny)\b([,;.]?)\s*([a-z-]*)", t):
        word = f"{m.group(1)} {m.group(2)}" if m.group(1) else m.group(2)
        nxt = m.group(4)
        # said of the person: the word closes its phrase, or what follows is the person or their build
        if m.group(3) or not nxt or nxt in OF_PERSON:
            return WORDS.get(word, WORDS[m.group(2)])
    return 1.0


# every child staged a tenth smaller again than the median of its age: a grown body scaled down keeps a grown body's
# proportions, and nearer the camera than the men a boy of 12 read as one of them; the drawing gave the man's face to
# him and his to the smaller man (12-02, the maker's call)
CHILD_DERATE = 0.9


def scale(look: str | None) -> float:
    """A child (an age under sixteen): the age's share of a grown height. A grown person: their own height where
    the look speaks of it (adult_scale), else 1.0."""
    age = age_of(look)
    if age is None or age >= SHARE[-1][0]:
        return adult_scale(look)
    if age <= SHARE[0][0]:
        return round(SHARE[0][1] * CHILD_DERATE, 3)
    for (a0, s0), (a1, s1) in zip(SHARE, SHARE[1:]):
        if a0 <= age <= a1:
            return round((s0 + (s1 - s0) * (age - a0) / (a1 - a0)) * CHILD_DERATE, 3)
    return 1.0
