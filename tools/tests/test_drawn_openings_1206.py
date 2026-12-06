"""12-06: a room stood by its drawing's things has its doorways and windows where the drawing has them. The stable's
drawn doorway was made as a thing (a frame's solid, stood behind the back wall) while the plan's doorway was a closed
leaf in the wall's finish: no doorway was seen. The study's shell had a window guessed in its back wall, a white slit;
its drawn windows are in its right wall. A plan's post stood floor to roof in the stable's middle.
Run: python tools/tests/test_drawn_openings_1206.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", ""):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402

room = {"kind": "room", "name": "r", "size_m": [4.0, 7.0, 2.2],
        "doors": [{"side": "north", "at_m": 0.0, "width_m": 2, "height_m": 2}],
        "windows": [{"side": "north", "at_m": 1.5, "width_m": 0.5, "z_m": 0.6, "height_m": 1.2}]}
plan = {"parts": [room, {"kind": "lights", "name": "lamps"}]}


def pc(i, look, drawn=True):
    return {"id": i, "kind": "work_piece", "look": look, "_drawn": drawn}


def ft(x, y, w, h, wall, z=0.0):
    return {"xy": [x, y], "z": z, "size_m": [w, 0.3, h], "facing": [0, -1], "at_wall": wall}


pieces = [pc("p5", "Doorframe: a wooden frame surrounding an opening", False), pc("s19", "far doorway, wood"),
          pc("s3", "amphora, by the doorway"), pc("s8", "window, glass"), pc("s9", "jar, clay")]
fit = {"things": {"p5": ft(0.54, 3.6, 1.33, 1.73, "back"), "s19": ft(1.1, 4.4, 0.87, 1.7, "back"),
                  "s3": ft(-0.5, 3.2, 0.4, 0.8, None), "s8": ft(1.9, 1.0, 0.7, 1.2, "right", 0.8),
                  "s9": ft(0.6, 3.3, 0.2, 0.3, None)}}
depth = {"boxes": {"p5": [0.5, 0.2, 0.66, 0.6]},
         "drawn": [{"id": "s19", "box": [0.55, 0.27, 0.6, 0.48]}, {"id": "s3", "box": [0.42, 0.43, 0.48, 0.63]},
                   {"id": "s9", "box": [0.56, 0.4, 0.6, 0.55]}]}
p2, got = PB.drawn_openings(plan, pieces, depth, fit)
r = p2["parts"][0]
assert [(d["side"], d["at_m"], d["width_m"], d["material"]) for d in r["doors"]] == \
    [("north", 0.54, 1.33, PB.DOORWAY_DARK)], r["doors"]
assert not r["doors"][0].get("open") and r["windows"] == []
# (the doorway and what is seen through it are no things of the room; the amphora beside it and the window are)
assert [p["id"] for p in got if not p.get("_doorway")] == ["s3", "s8"], [p["id"] for p in got]
assert [p["id"] for p in got if p.get("_doorway")] == ["p5", "s19", "s9"] and len(got) == len(pieces)   # (marked, kept)
import place_layout as _L  # noqa: E402
assert _L.take_structure({"pieces": [dict(p, kind="work_piece", _fitted=True) for p in got]})[1] == ["p5", "s19", "s9"]
assert plan["parts"][0]["doors"][0]["width_m"] == 2                 # (the plan given is not changed)
print("ok a drawn doorway is a doorway in its wall")

# no fit, or too few fitted: as it was
assert PB.drawn_openings(plan, pieces, depth, None) == (plan, pieces)
assert PB.drawn_openings(plan, pieces, depth, {"things": {"p5": fit["things"]["p5"]}}) == (plan, pieces)
# none of the drawing's things a doorway or a window: the plan's stay
f3 = {"things": {k: fit["things"][k] for k in ("s3", "s9")} | {"s1": ft(0, 0, 1, 1, None)}}
assert PB.drawn_openings(plan, pieces, depth, f3) == (plan, pieces)
# a doorway wider than its wall, or off its end, stays within it
f4 = {"things": {"a": ft(-3.2, 3.5, 0.98, 1.8, "back", 0.29), "b": ft(0, 0, 1, 1, None), "c": ft(1, 0, 1, 1, None)}}
p4, g4 = PB.drawn_openings(plan, [pc("a", "open doorway to dark passage"), pc("b", "anvil"), pc("c", "table")], {}, f4)
d = p4["parts"][0]["doors"][0]
assert d["at_m"] - d["width_m"] / 2 >= -2.0 and abs(d["height_m"] - 2.09) < 1e-6 and \
    [p["id"] for p in g4 if not p.get("_doorway")] == ["b", "c"], d
assert p4["parts"][0]["windows"] == room["windows"]                 # (no drawn window: the shell's windows stay)
print("ok a doorway stays within its wall")

# a plan's post or beam stays when the drawing's words name it
pl = {"parts": [room, {"kind": "pole", "name": "rope tie ring post"}, {"kind": "pole", "name": "ceiling beam south"},
                {"kind": "pole", "name": "west wall post"}]}
sp = {"_sheet_shows": ["Hanging oil lamps; 7; on a chain.", "Ceiling: rough timber beams.", "Coil of rope; 1; hung."]}
assert [p["name"] for p in PB.drawn_dressing(pl, sp)["parts"]] == ["r", "ceiling beam south"]
assert [p["name"] for p in PB.drawn_dressing(pl, {"_sheet_shows": ["Timber posts; 4; along the walls."]})["parts"]] == \
    ["r", "rope tie ring post", "west wall post"]
print("ok a plan's post stays when the drawing names one")

# the drawing's things are listed anew for building them, once, and kept; a judge gone round is one line
import json  # noqa: E402
import tempfile  # noqa: E402
sys.path.insert(0, str(A / "scenes"))
import concept as CO  # noqa: E402
td = Path(tempfile.mkdtemp())
(td / "world_sheet.json").write_text(json.dumps({"shows": ["book; 1; left; 0.3; paper"] * 5 + ["desk; 1; centre; 1.2; wood"]}))
asked = []


def ask(items):
    if items[0]["id"] == "lacks":
        assert "glass-door bookcase" in items[0]["ask"]["shows"]
        return {"lacks": {"shows": "A side chair; 1; middle distance, centre; about 1 m tall; wood.\nnone"}}
    asked.append(items[0]["ask"]["shows"])
    return {"things": {"shows": "1. A writing desk; 1; near, centre; about 1.5 m wide; wood.\n"
                                "- A glass-door bookcase; 1; far, left; about 2 m tall; wood.\n"
                                "A sash window; 1; near, right; about 1.5 m tall; wood.\n"
                                "A sash window; 1; near, right; about 1.5 m tall; wood.\n"
                                "A sash window; 1; middle distance, right; about 1.5 m tall; wood."}}


got = CO.things_lines(td / "world_sheet.png", ask)
assert len(got) == 5 and got[-1].startswith("A side chair") and asked == [CO.THINGS_ASK], got
assert CO.things_lines(td / "world_sheet.png", ask) == got and len(asked) == 1          # (kept: asked once)
inv = CO.sheet_inventory(got)
assert [(t["name"], t["n"]) for t in inv] == [("writing desk", 1), ("glass-door bookcase", 1), ("sash window", 2), ("side chair", 1)], inv
assert inv[1]["said_m"] == 2.0 and inv[1]["said_dim"] == "h"
# no judge, or an answer too thin: the sheet's first list
t2 = Path(tempfile.mkdtemp())
(t2 / "world_sheet.json").write_text(json.dumps({"shows": ["desk; 1; centre; 1.2; wood"]}))
assert CO.things_lines(t2 / "world_sheet.png") == ["desk; 1; centre; 1.2; wood"]
assert CO.things_lines(t2 / "world_sheet.png", lambda items: {"things": {"shows": "A desk; 1; near; 1 m; wood."}}) == \
    ["desk; 1; centre; 1.2; wood"] and not CO.things_file(t2 / "world_sheet.png").exists()
print("ok the drawing's things are listed anew")
