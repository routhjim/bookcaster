"""The director squares a room with its scene: where its loose furniture should stand for what happens in it.

    python tools/assets/scenes/blocking.py IN.json OUT.json [--cache DIR] [--url http://127.0.0.1:18100/v1/chat/completions]

A place's room is built from its drawing, each thing where the drawing has it. The drawing was made for the place,
not for the scene: a desk stood between the fire and the people who talk by it, a visitor's seat faced a wall. The
user, 12-08: "I want the director to evaluate how a room is drawn and square that with the scene... basic layout
options... let the director move furniture once a room is built off the drawing."

IN.json  {"room_m": [W, D], "things": [{"id", "name", "xy", "size_m", "fixed": bool}], "scene": words}
         (set frame: x right, y away from the eye, the room's middle at 0, 0)
For each loose thing worth asking of (the largest first, at most ASK_MOST), ONE closed question of the directing
model, as the staging pass asks its own (staging_pass.Asker: temperature 0, a fixed seed, cached by its words): where
should it stand for this scene? The options are built from the room: where it is, beside each fixed thing, against
each wall, in the middle. An answer that is not one of them changes nothing.

OUT.json {"moves": {id: {"to": "beside:<id>" | "wall:left|right|back" | "middle", "said": the option}},
          "asked": {id: {"q": the options, "a": the answer}}}   for sets/place_build.py fit_staged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import staging_pass as SP  # noqa: E402

ASK_MOST = 6               # how many loose things of a room are asked of
ASK_LEAST_M = 0.45         # ... each at least this long or wide (a chair; not a candlestick)
BESIDE_MOST = 4            # how many fixed things a thing may be put beside
STAY = "where it is"
WALLS = {"left": "against the left wall", "right": "against the right wall", "back": "against the back wall"}
MIDDLE = "in the middle of the room"
HEAD = ("You are the director of a film, laying out a room for one scene. The room was built from a drawing of the "
        "place; its furniture stands where the drawing has it. Move a piece only where the scene is better for it: "
        "people who talk together sit or stand near each other and can be seen from the room's open side (the eye's "
        "side, the near side), a seat that is used stands where its sitter is in the scene, and a big piece nobody "
        "uses is not between the people and the eye.\n")


def where(xy, room) -> str:
    """A spot of the room in words: left / centre / right, near / middle / far (far: toward the back wall)."""
    W, D = float(room[0]), float(room[1])
    a = "left" if xy[0] < -W / 6 else "right" if xy[0] > W / 6 else "centre"
    b = "near" if xy[1] < -D / 6 else "far" if xy[1] > D / 6 else "middle"
    return f"{b} {a}"


def loose(things: list) -> list:
    """The loose things worth asking of: not fixed, big enough to matter, the largest footprint first."""
    out = [t for t in things if not t.get("fixed") and max(float(t["size_m"][0]), float(t["size_m"][1])) >= ASK_LEAST_M]
    return sorted(out, key=lambda t: -float(t["size_m"][0]) * float(t["size_m"][1]))[:ASK_MOST]


def options(t: dict, things: list) -> dict:
    """{the option's words: what it means} for one loose thing."""
    fixed = sorted((u for u in things if u.get("fixed") and u["id"] != t["id"]),
                   key=lambda u: -float(u["size_m"][0]) * float(u["size_m"][1]))[:BESIDE_MOST]
    out = {STAY: None}
    for u in fixed:
        out.setdefault(f"beside the {u['name']}", f"beside:{u['id']}")
    out.update({w: f"wall:{k}" for k, w in WALLS.items()})
    out[MIDDLE] = "middle"
    return out


def question(t: dict, things: list, room, scene: str, opts: dict) -> str:
    lines = [f"- the {u['name']}: {where(u['xy'], room)}" + (" (fixed: built in, or on a wall)" if u.get("fixed") else "")
             for u in things]
    return (HEAD + f"The room is {float(room[0]):.1f} m wide and {float(room[1]):.1f} m deep. What stands in it:\n"
            + "\n".join(lines) + "\nWhat happens in this room:\n<<<\n" + scene.strip() + SP.PASSAGE_END
            + f"Question: for this scene, where should the {t['name']} (now {where(t['xy'], room)}) stand?"
            + "\nAnswer with exactly one of these, nothing else: " + "; ".join(opts))


def review(job: dict, asker) -> dict:
    things, room, scene = job.get("things") or [], job["room_m"], str(job.get("scene") or "")
    moves, asked = {}, {}
    if not scene.strip():
        return {"moves": moves, "asked": asked}
    for t in loose(things):
        opts = options(t, things)
        a = asker.choose(question(t, things, room, scene, opts), list(opts))
        asked[t["id"]] = {"q": list(opts), "a": a}
        if a in opts and opts[a]:
            moves[t["id"]] = {"to": opts[a], "said": a}
    return {"moves": moves, "asked": asked}


def main():
    a = sys.argv[1:]
    opt = lambda k, dflt="": a[a.index(k) + 1] if k in a else dflt          # noqa: E731
    job = json.loads(Path(a[0]).read_text())
    asker = SP.Asker(opt("--url", "http://127.0.0.1:18100/v1/chat/completions"),
                     Path(opt("--cache", str(Path(a[1]).parent / "cache_blocking"))), 1)
    out = review(job, asker)
    Path(a[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps({"asked": len(out["asked"]), "moves": {k: v["said"] for k, v in out["moves"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
