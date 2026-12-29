"""12-28, Acts 3's temple court: the far right of its drawing stands behind the temple, was read "paving, level" and
built as level ground to the horizon; keys looking that way were painted with the sea. And a broad tree stood as a
ball on a post. Synthetic, no model, no book."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for d in ("tools", "tools/assets", "tools/assets/scenes", "tools/assets/sets"):
    sys.path.insert(0, str(ROOT / d))
import world_land as WL  # noqa: E402
import world_parts as WPA  # noqa: E402


def cell(row, col, cover, lies, thick="thick", also="nothing"):
    return {"row": row, "col": col, "cover": cover, "thick": thick, "lies": lies, "also": also}


land = [cell("far", "left", "bare earth", "low hills"), cell("far", "centre", "dry grass", "high hills"),
        cell("far", "right", "paving", "level", "none")]
land += [cell(r, c, "paving", "level") for r in ("middle", "near") for c in WL.COLS]
by = {(c["row"], c["col"]): c for c in land}
got = WL.far_seen(by)
assert got[("far", "right")]["lies"] == "high hills" and got[("far", "right")]["_from"] == "centre", got[("far", "right")]
assert got[("far", "left")] == by[("far", "left")] and got[("middle", "right")]["cover"] == "paving"
print("PASS a far part read as a made floor takes the land of the nearest far part that is land")

plan = {"schema": "world/1", "name": "court", "stage_m": [14, 14, 8], "ground": [{"material": "stone"}],
        "materials": {}, "parts": []}
cols = {(r, c): "#806040" for r in WL.ROWS for c in WL.COLS}
cols[("far", "right")] = "#ddd0b0"
out = WL.lay(plan, {"land": land, "ground": "stone, grey"}, cols=cols)
rises = [p for p in out["parts"] if p["kind"] == "rise"]
right = [p for p in rises if "far_right" in p["name"]]
assert len(right) >= 4, [p["name"] for p in rises]           # (before and behind)
assert all(out["materials"][p["material"]]["color"] == out["materials"][
    next(q for q in rises if "far_centre" in q["name"])["material"]]["color"] for p in right)
assert cols[("far", "right")] == "#ddd0b0"                   # (the caller's colours are not written over)
print("PASS ... and is built with its rises and its colour, before and behind")

sea = [cell("far", c, "water", "level") for c in WL.COLS] + [cell(r, c, "paving", "level") for r in ("middle", "near")
                                                              for c in WL.COLS]
by = {(c["row"], c["col"]): c for c in sea}
assert WL.far_seen(by) == by
town = {(c["row"], c["col"]): c for c in [cell(r, c, "paving", "level") for r in WL.ROWS for c in WL.COLS]}
assert WL.far_seen(town) == town
print("PASS a far part that is land or water, and a place paved all round, are left as read")


class O:
    def __init__(self):
        self.structure, self.solids = [], []

    def pole(self, name, a, b, d, mat):
        self.structure.append({"kind": "pole", "name": name, "a": a, "b": b})

    def ball(self, name, c, d, mat, size=None, up=None):
        self.structure.append({"kind": "ball", "name": name, "center": c, "d": d, "size": size or [d, d, d]})


o = O()
WPA._tree(o, "olive", [0.0, 0.0, 0.0], 6.0, "broad", WPA._rnd("olive"))
balls = [s for s in o.structure if s["kind"] == "ball"]
xs = [b["center"][0] + sx * b["size"][0] / 2 for b in balls for sx in (-1, 1)]
zs = [b["center"][2] + sz * b["size"][2] / 2 for b in balls for sz in (-1, 1)]
wide, high = max(xs) - min(xs), max(zs) - min(zs)
assert len(balls) >= 5 and wide > 1.3 * high, (len(balls), wide, high)
assert max(zs) <= 6.0 + 0.3 and min(zs) > 6.0 * 0.4, (min(zs), max(zs))
assert sum(1 for s in o.structure if s["kind"] == "pole" and s["name"].endswith("_limb")) >= 4
assert len(o.solids) == 1
print("PASS a broad tree's crown is wider than high, of masses on limbs, no ball on a post")

# the writer's answer that ran on into a list of far trees and was cut off: what it had written whole before, its
# list cut to a few, is the place's plan at the first ask; one that cannot be built is asked for again
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
import json  # noqa: E402
import world_plan as WP  # noqa: E402

spec = {"sheet": {"place": "Court", "kind": "outdoors", "pieces": []}, "kind": "outdoors"}
head = {"schema": "world/1", "stage_m": [14, 14, 8], "ground": [{"name": "paving", "material": "stone", "z_m": 0}]}
whole = [{"kind": "deck", "name": "paving", "at": [0, 0, 0], "size_m": [14, 14], "material": "stone"},
         {"kind": "building", "name": "temple", "at": [9, 12, 0], "size_m": [8, 6, 6], "material": "stone"},
         {"kind": "bench", "name": "stone bench", "at": [-5, 5, 0]}]
run = [{"kind": "tree", "name": "olive tree", "at": [(-1) ** i * (20 + i), 30 + 4 * i, 0], "height_m": 5, "form": "broad"}
       for i in range(120)]
txt = json.dumps(head)[:-1] + ', "parts": [' + ", ".join(json.dumps(q) for q in whole + run) + ', {"kind": "tree", "na'
assert WP.parse(txt) is None and len(txt) > 2000
asked = []


def ask_(url, said, cache):
    asked.append(said)
    return txt


shows = ["Temple; 1; middle, right; about 6 m tall; stone."]
drawn = {"land": land, "shows": shows, "ground": "stone, grey",    # (its land is laid from its drawing: no side bare)
         "measured": {"things": [{"line": 0, "name": "Temple", "box": [.6, .1, 1, .6], "x": [5.0, 13.0], "y": [9.0, 15.0],
                                  "top_m": 6.0, "cut": ""}]}}
assert WP.land_drawn(drawn) and WP.measured_of(drawn)
got, fl, n = WP.write(spec, drawn, "day", "", None, log=lambda *_: None, ask_=ask_)
assert not fl and n == 1 and len(asked) == 1, (fl, n)
assert got.get("_ran_on") and "_cut" not in got
assert sum(1 for q in got["parts"] if q.get("name") == "olive tree") <= 6, len(got["parts"])
assert {"paving", "temple", "stone bench"} <= {q.get("name") for q in got["parts"]} and got.get("spots") is not None
print("PASS an answer that ran on and was cut off is the plan as far as it was written whole, at the first ask")

bad = json.dumps(dict(head, stage_m=[300, 300, 8]))[:-1] + ', "parts": [' + ", ".join(
    json.dumps(q) for q in whole + run) + ', {"ki'
asked.clear()
got, fl, n = WP.write(spec, drawn, "day", "", None, log=lambda *_: None, ask_=lambda u, s, c: (asked.append(s), bad)[1])
assert len(asked) == WP.MAX_ASKS and "ran on" in asked[1], (len(asked), asked[1][-200:])
print("PASS ... and one whose plan cannot be built is asked for again, whole")
lacks = txt.replace('"name": "temple"', '"name": "shed"').replace('"at": [9, 12, 0], "size_m": [8, 6, 6]',
                                                               '"at": [-30, 40, 0], "size_m": [3, 3, 2]')
asked.clear()
got, fl, n = WP.write(spec, drawn, "day", "", None, log=lambda *_: None, ask_=lambda u, s, c: (asked.append(s), lacks)[1])
assert len(asked) == WP.MAX_ASKS and "ran on" in asked[1] and got.get("_cut"), (len(asked), got.get("_cut"))
print("PASS ... as is one that lacks a thing its drawing is built of")

# a thing hung in the air ends at its measured top
import world_drawn as WD  # noqa: E402
pl = {"stage_m": [14, 14, 8], "spots": {}, "parts": [
    {"kind": "block", "name": "roof beams", "of": 1, "at": [-5.7, 7.6, 4.2], "size_m": [3.0, 4.0, 0.3]},
    {"kind": "block", "name": "lintel", "of": 2, "at": [5.0, 9.0, 2.0], "size_m": [2.0, 0.5, 0.4]}]}
ms = {"things": [{"line": 0, "name": "Roof beams", "box": [0, .05, .2, .18], "x": [-7.2, -4.3], "y": [8.7, 12.5],
                  "top_m": 4.23, "cut": "L"},
                 {"line": 1, "name": "Lintel", "box": [.7, .3, .8, .35], "x": [4.0, 6.0], "y": [9.0, 9.5],
                  "top_m": 3.0, "cut": ""}]}
WD.fit(pl, ms, 2, {})
beams, lintel = pl["parts"]
assert abs(beams["at"][2] + beams["size_m"][2] - 4.23) < 0.02 and beams["size_m"][2] <= 0.31, beams
assert lintel["at"][2] == 2.0 and abs(lintel["size_m"][2] - 1.0) < 0.02, lintel
print("PASS a thing hung in the air ends at its measured top, as thick as it was written")
print("all passed")
