"""How the film's maker wants a place laid out and dressed, by hand (`bookcaster dress <book> "<place>" "<words>"`):
"the desk on the other side of the room, an armchair drawn up by the fire". Kept in the book's dress.json:

    {"places": [{"place": words of the place's name, "words": what the maker asks of it}]}

The words go to the place's art director (scenes/world_sheet.py) as what the maker asks, over the story's own words
of where things stand, and the place's drawing is drawn again when they change (story_keys): its set is built from
that drawing. Stdlib only.
"""
from __future__ import annotations

import json
from pathlib import Path


def read(book: Path) -> list:
    try:
        return [p for p in json.loads((Path(book) / "dress.json").read_text()).get("places") or []
                if isinstance(p, dict) and p.get("place") and p.get("words")]
    except (OSError, ValueError, AttributeError):
        return []


def write(book: Path, places: list) -> None:
    f = Path(book) / "dress.json"
    if places:
        f.write_text(json.dumps({"places": places}, indent=1) + "\n")
    else:
        f.unlink(missing_ok=True)


def for_place(book: Path, name: str) -> str:
    """What the maker asks of the place of this name: every direction whose place words the name holds, joined."""
    low = str(name).lower()
    return " ".join(str(p["words"]).strip().rstrip(".") + "." for p in read(book) if str(p["place"]).lower() in low)
