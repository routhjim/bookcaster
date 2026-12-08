"""No figure is ever shaped from, or staged as, an unclothed body: the vision model looks at each figure drawing.

12-01: a shepherd's look lost all its clothes on the way to the figure drawing ("a heavy cloak over a rough tunic",
the cloak left out and the tunic with it); the drawing showed a naked man, every gate passed it (they measure the
arms) and the figure was shaped and staged naked. The words are not trusted to have done it: the picture itself is
asked. The garment parser (parse_figure.py) cannot tell: trained on clothed people, it labelled the naked body
"top" and "dress". The vision model (tools/vl_judge.py, Qwen3-VL) answered all 256 figure drawings of the library
rightly: the two naked ones no, the 254 clothed ones yes (Regency necklines, a swaddled baby, a sleeveless tunic).

Fail-closed: a drawing the model did not answer for is not clothed.
"""
from __future__ import annotations

import json
from pathlib import Path

QUESTION = ("Look at the person's chest, belly and hips. Is that part of the body covered by clothing or armour (a tunic, "
            "shirt, dress, robe, coat, apron, armour, mail or swaddling cloth)? Answer yes or no.")
VERSION = 2   # 2 (12-08): armour is clothing (a knight in full plate was answered "no" in all 14 of his drawings)


def questions(paths) -> str:
    """The judge's input (tools/vl_judge.py JSON lines), one question a drawing."""
    return "".join(json.dumps({"id": str(p), "images": [str(p)], "max_new_tokens": 3, "max_side": 1024,
                               "ask": {"clothed": QUESTION}}) + "\n" for p in paths)


def answers(log_text: str) -> dict:
    """{drawing path: True (clothed) | False}, from the judge's output; a drawing missing from it is absent."""
    out = {}
    for ln in log_text.splitlines():
        i = ln.find("{")
        if i < 0 or '"answers"' not in ln:
            continue
        try:
            r = json.loads(ln[i:])
        except ValueError:
            continue
        a = str((r.get("answers") or {}).get("clothed") or "").strip().lower()
        if r.get("id"):
            out[r["id"]] = a.startswith("yes")
    return out


def clothed(paths, got: dict) -> list:
    """The drawings among PATHS the judge said are clothed (one it did not answer for is not)."""
    return [p for p in paths if got.get(str(p)) is True]


def record(path, ok: bool) -> dict:
    return {"drawing": Path(path).name, "clothed": bool(ok), "version": VERSION}
