"""12-28, the Beautiful Gate from a new drawing: the plan's writer set each thing at its measured place and left
"of" off every part, under its own names; its sizes copied from the measure were faults; a colonnade was boxed as the
temple a line before it; a paved court was strewn with boulders. Synthetic, no model, no book."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for d in ("tools", "tools/assets", "tools/assets/scenes"):
    sys.path.insert(0, str(ROOT / d))
import concept as CO  # noqa: E402
import world_drawn as WD  # noqa: E402
import world_land as WL  # noqa: E402
import world_plan as WP  # noqa: E402

SHOWS = ["Temple-front building with columns; 1; near, left; about 9 m tall; stone.",
         "Columned portico building; 1; near, right; about 6 m tall; stone.",
         "Donkey; 1; near, left; about 1.5 m long; animal."]
MEAS = {"things": [{"line": 0, "name": "Temple-front building with columns", "box": [0, 0, .4, .6], "x": [-9.0, -3.7],
                    "y": [6.6, 13.4], "top_m": 7.0, "cut": ""},
                   {"line": 1, "name": "Columned portico building", "box": [.75, .2, 1, .8], "x": [2.3, 8.8],
                    "y": [1.4, 7.9], "top_m": 2.5, "cut": ""},
                   {"line": 2, "name": "Donkey", "box": [.1, .5, .15, .6], "x": [-6.5, -4.7], "y": [6.0, 7.6],
                    "top_m": 1.2, "cut": ""}], "parts": [], "sight": [], "build": [0, 1]}


def plan():
    return {"stage_m": [14, 14], "spots": {}, "parts": [
        {"kind": "building", "name": "temple front", "at": [-6.35, 10.0, 0], "size_m": [5.3, 6.8, 7.0]},
        {"kind": "arcade", "name": "colonnade", "at": [6.0, 8.0, 0], "size_m": [6.0, 4.0, 6.0]},
        {"kind": "tree", "name": "evergreen tree", "at": [5.0, 5.0, 0], "height_m": 3.5},
        {"kind": "beast", "name": "ass", "at": [-5.6, 6.8, 0], "height_m": 1.3},
        {"kind": "building", "name": "barn", "at": [20.0, 20.0, 0], "size_m": [6.0, 6.0, 5.0]}]}


# each unlabelled part standing in a measure's footprint, about as high, is that thing; the part most like the
# footprint takes it (the colonnade, not the tree nearer its middle); a part elsewhere is nobody's
p = plan()
assert WD.name_lines(p, SHOWS) == 0
assert WD.place_lines(p, MEAS, len(SHOWS)) == 3
of = {q["name"]: q.get("of") for q in p["parts"]}
assert of == {"temple front": 1, "colonnade": 2, "evergreen tree": None, "ass": 3, "barn": None}, of
print("PASS parts written where a thing was measured are that thing, whatever they are named")

# a part that already says its line keeps it, and its measure is not given to another
p = plan()
p["parts"][1]["of"] = 2
p["parts"].append({"kind": "arcade", "name": "second colonnade", "at": [5.5, 4.6, 0], "size_m": [6.0, 6.0, 3.0]})
WD.place_lines(p, MEAS, len(SHOWS))
assert p["parts"][-1].get("of") is None and p["parts"][1]["of"] == 2
print("PASS a measure spoken for is not given twice")

# a thing far higher or lower than the measure is not it (a jar in a temple's footprint)
p = {"parts": [{"kind": "jars", "name": "jars", "at": [-6.0, 10.0, 0], "height_m": 0.8}]}
assert WD.place_lines(p, MEAS, len(SHOWS)) == 0 and p["parts"][0].get("of") is None
print("PASS what is nothing like as high is not that thing")

# fitted, the tree the drawing does not show inside the measured colonnade is left out
p = plan()
WD.place_lines(p, MEAS, len(SHOWS))
WD.fit(p, MEAS, len(SHOWS), WP.RANGES)
said = WD.clear_view(p, MEAS, len(SHOWS))
names = [q["name"] for q in p["parts"]]
assert "evergreen tree" not in names and "colonnade" in names and "barn" in names, (names, said)
print("PASS a thing the drawing does not show is not built inside one it does")

# an answer whose only faults the measure mends is fitted and kept; one still at fault is left word for word
spec = {"sheet": {"place": "Gate", "kind": "outdoors", "pieces": []}, "kind": "outdoors"}
base = {"schema": "world/1", "stage_m": [14, 14, 8], "ground": [{"name": "court ground", "material": "stone", "z_m": 0}], "spots": {}, "parts": [
    {"kind": "deck", "name": "court", "at": [0, 0, 0], "size_m": [14, 14], "material": "stone"},
    {"kind": "building", "name": "temple front", "at": [-6.35, 10.0, 0], "size_m": [1.7, 6.8, 7.0], "wall": "stone",
     "roof": "flat", "roof_material": "stone", "door_side": "south"}]}
fl0 = WP.faults(json.loads(json.dumps(base)), spec)
assert len(fl0) == 1 and "temple front" in fl0[0], fl0          # (1.7 m wide: no building's size)
q = json.loads(json.dumps(base))
said = WP.drawn_fit(q, spec, {"shows": SHOWS}, MEAS, len(SHOWS))
assert not WP.faults(q, spec) and q["parts"][1].get("_measured") and any("mended" in s_ for s_ in said), said
print("PASS an answer whose faults the measure mends is fitted")
bad = json.loads(json.dumps(base))
bad["parts"].append({"kind": "building", "name": "shed", "at": [30.0, 30.0, 0], "size_m": [0.5, 0.5, 0.5]})
was = json.loads(json.dumps(bad))
assert WP.faults(bad, spec) and WP.drawn_fit(bad, spec, {"shows": SHOWS}, MEAS, len(SHOWS)) == [] and bad == was
print("PASS an answer the measure does not mend is sent back word for word")

# a line boxed as another line's thing is asked for again by its name alone and takes the box nobody has
calls = []


def ask(items):
    out = {}
    for it in items:
        q = it["ask"]["boxes"]
        calls.append(it["id"])
        if "temple-front" in q:
            out[it["id"]] = {"boxes": "[[0, 13, 386, 562]]"}
        elif "(near, right)" in q:                       # (its words for where point at the temple)
            out[it["id"]] = {"boxes": "[[0, 0, 388, 570]]"}
        elif "columned portico building" in q:
            out[it["id"]] = {"boxes": "[[0, 10, 388, 562], [755, 172, 1000, 833]]"}
        else:
            out[it["id"]] = {"boxes": "[]"}
    return out


import tempfile  # noqa: E402
from PIL import Image  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    png = Path(td) / "world_sheet.png"
    Image.new("RGB", (64, 36), (120, 110, 90)).save(png)
    res = CO.shown_boxes(png, SHOWS[:2], ask)
    got = {t["line"]: t["box"] for t in res["shown"]}
    assert set(got) == {0, 1} and got[1][0] > 0.7, got
    assert any(c.startswith("_shownb1@") for c in calls) and not any(c.startswith("_shownb0@") for c in calls)
print("PASS a line boxed as another's thing is asked again by its name and keeps its own box")

# paving is a ground the drawing can be read to have: nothing stands scattered on it for being stone
assert "paving" in CO.LAND_COVERS and CO.LAND_COVERS.index("paving") < CO.LAND_COVERS.index("stones")
assert "paving" in CO.LAND_ASKS["cover"] and WL.COVERS["paving"][0] is None
assert CO._one_of("Paving stones.", CO.LAND_COVERS, "bare earth") == "paving"
assert CO._one_of("stones", CO.LAND_COVERS, "bare earth") == "stones"
print("PASS a paved ground is read as paving, not as loose stones")

# the drawing's own near things that the plan has from its measure already are not made a second time: the thing
# itself (its box the part's), and a part of a structure made whole (inside its box, on its ground); what stands
# before it in the picture, off its ground, stays
sys.path.insert(0, str(ROOT / "tools/assets/sets"))
import place_build as PB  # noqa: E402
pl = {"parts": [{"kind": "arcade", "name": "colonnade", "at": [6.0, 4.5, 0], "size_m": [5.0, 6.5, 2.5],
                 "_box": [.75, .2, 1, .8], "_measured": True},
                {"kind": "jars", "name": "jars", "at": [4.4, 9.0, 0], "height_m": 0.9, "_box": [.72, .57, .74, .64],
                 "_measured": True}]}
own = [{"id": "s1", "look": "stone column"}, {"id": "s2", "look": "clay jar"}, {"id": "s3", "look": "bench"}]
bx = {"s1": [.80, .3, .84, .7], "s2": [.72, .57, .742, .642], "s3": [.78, .66, .85, .76]}
ms = {"s1": {"_drawn_xy": [4.9, 6.4]}, "s2": {"_drawn_xy": [4.4, 9.0]}, "s3": {"_drawn_xy": [5.0, -1.0]}}
got = PB.of_measured(own, bx, ms, pl)
assert set(got) == {"s1", "s2"} and got["s1"].startswith("part of"), got
less = PB.open_plan_less_drawn(dict(pl, stage_m=[14, 14, 8]), [{"id": "s2", "look": "clay jar"}])
assert len(less["parts"]) == 2
print("PASS what the plan has from the drawing's measure is not made again, nor dropped as a guess")
print("all passed")
