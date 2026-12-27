"""A place in the open set down where its drawing has it (12-27): its buildings, walls and trees stood where the
directing model guessed from "near left" and "middle distance"; a street drawn open had a wall built across it."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for sub in ("scenes", "img3d", "sets"):
    sys.path.insert(0, str(HERE.parent / "assets" / sub))
import concept as CO            # noqa: E402
import concept_depth as CD      # noqa: E402
import world_drawn as WD        # noqa: E402
import world_plan as W          # noqa: E402

fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name, why if not ok else "")
    if not ok:
        fails.append(name)


# ---- the boxes: a line asked with its own words for where, a box two sizes agree on, one box one line
ls = CO.shown_lines(["Stone house; 1; near left; about 5 m wide; stone", "Lit windows; 0; none visible; 0 m; none",
                     "Jars; about 3; near right; 0.5 m; clay", "there is nothing else in this picture."])
check("lines: a thing that is there, with its count and its words for where",
      [(t["line"], t["name"], t["n"], t["where"]) for t in ls] == [(0, "Stone house", 1, "near left"), (2, "Jars", 3, "near right")], ls)
a, b = [0.1, 0.1, 0.4, 0.7], [0.11, 0.1, 0.4, 0.71]
check("a box two readings agree on is the thing's; one reading alone is not",
      CO.agreed_boxes([[a, [0.6, 0.6, 0.7, 0.7]], [b], []]) == [[0.11, 0.1, 0.4, 0.71]], CO.agreed_boxes([[a], [b], []]))
sh = CO.shown_once([{"line": 0, "name": "house", "box": [0.1, 0.1, 0.6, 0.8]},
                    {"line": 1, "name": "window", "box": [0.2, 0.2, 0.25, 0.3]},
                    {"line": 2, "name": "houses", "box": [0.1, 0.1, 0.6, 0.79]}])
check("one box given two lines is the earlier line's; a small box inside a big one says which it lies in",
      [t["line"] for t in sh] == [0, 1] and sh[1].get("in") == 0 and "in" not in sh[0], sh)

# ---- the measure: a made picture 200 x 400, the eye 1.5 m up looking level; ground below, a wall left 10 m off,
# a house ahead 30 m off with a window flat on it and a donkey 8 m off before it, open to the right
h, w, f = 200, 400, 200.0
gx, gy, gz = np.zeros((h, w)), np.zeros((h, w)), np.zeros((h, w))
ok = np.ones((h, w), bool)
for r in range(h):
    for c in range(w):
        u, v = (c - w / 2) / f, (r - h / 2) / f            # ray (u, v, 1): right, down, ahead
        if v > 0.02:
            y = 1.5 / v                                     # the ground
            gx[r, c], gy[r, c], gz[r, c] = u * y, y, 0.0
        else:
            ok[r, c] = False                                # the sky
def stand(c0, c1, dist, top, r_low=None):
    for c in range(c0, c1):
        for r in range(h):
            v = (r - h / 2) / f
            z = 1.5 - v * dist
            if 0.0 < z <= top and (r_low is None or r <= r_low):
                gx[r, c], gy[r, c], gz[r, c], ok[r, c] = (c - w / 2) / f * dist, dist, z, True
stand(0, 80, 10.0, 6.0)          # the wall on the left
stand(160, 240, 30.0, 5.0)       # the house ahead
stand(192, 208, 8.0, 1.2)        # the donkey before it
box = lambda c0, c1, r0, r1: [2 * c0 / w, 2 * r0 / h, 2 * c1 / w, 2 * r1 / h]      # noqa: E731  (in half-size cells)
shown = [{"line": 0, "name": "wall", "box": box(0, 40, 0, 66)},
         {"line": 1, "name": "house", "box": box(80, 120, 33, 56)},
         {"line": 2, "name": "window", "box": box(86, 90, 42, 46), "in": 1},
         {"line": 3, "name": "donkey", "box": box(96, 104, 52, 69), "in": 1},
         {"line": 4, "name": "yard", "box": box(40, 200, 60, 100)},
         {"line": 5, "name": "sky", "box": box(130, 200, 0, 40)}]
got = CD.shown_places(gx, gy, gz, ok, shown)
by = {t["name"]: t for t in got["things"]}
check("the wall: 10 m ahead, on the left, cut by the picture's top and left edges",
      "wall" in by and abs(by["wall"]["y"][0] - 10) < 0.5 and by["wall"]["x"][1] < -5 and by["wall"]["cut"] == "TL", by.get("wall"))
check("the house: 30 m ahead, about its height", "house" in by and abs(by["house"]["y"][0] - 30) < 1 and 4 < by["house"]["top_m"] <= 5.1, by.get("house"))
check("a window flat on the house is a part of it; the donkey with ground under it stands on its own, 8 m off",
      [(p["name"], p["of"]) for p in got["parts"]] == [("window", 1)] and "donkey" in by and abs(by["donkey"]["y"][0] - 8) < 0.5, (got["parts"], by.get("donkey")))
check("ground and sky are measured as no thing", sorted(got["flat"]) == [4, 5], got["flat"])
sg = {tuple(s["deg"]): s["open_m"] for s in got["sight"]}
left = [v for (a_, b_), v in sg.items() if b_ <= -36]
right = [v for (a_, b_), v in sg.items() if a_ >= 18]
ahead = [v for (a_, b_), v in sg.items() if a_ >= -6 and b_ <= 6]
check("the view: closed at the wall on the left, open on the right, to the house ahead (the donkey is under a person's height)",
      left and all(v and v < 15 for v in left) and right and all(v is None for v in right) and ahead and all(v and 25 < v < 33 for v in ahead), sg)

# ---- the plan: written with the measures, set on them, held to the open view
m = WD.in_plan(got)
shows = ["Wall; 1; near left; 6 m high; stone", "House; 1; middle distance centre; 5 m; stone", "Window; 1; centre; 0.5 m; dark",
         "Donkey; 1; near centre; 1.2 m; brown", "Yard; 1; near; 10 m; earth", "Sky; 1; far; blue"]
txt = "\n".join(WD.lines(shows, m))
check("the lines: numbered, a measured one with its metres in the plan's frame, a part named as a part",
      "1. Wall" in txt and "MEASURED" in txt.split("\n")[0] and f"y {10 - WD.EYE_BACK_M:+.1f}" in txt.split("\n")[0]
      and "a part of line 2's thing" in txt.split("\n")[2] and "MEASURED" not in txt.split("\n")[4], txt)
check("the eye's frame is the set builder's own", WD.EYE_BACK_M == __import__("place_build").OPEN_EYE_BACK_M)
con = {"shows": shows, "measured": m}
pr = W.prompt({"place": "A yard", "kind": "outdoors", "pieces": []}, con, "day")
check("the writer is told the measures, the \"of\" mark and how far the view is open",
      "MEASURED" in pr and '"of"' in pr and "open to the horizon" in pr and "The drawing's eye stands at x 0, y -3" in pr)
check("a plan with no measure is asked for as before",
      "MEASURED" not in W.prompt({"place": "A yard", "kind": "outdoors", "pieces": []}, {"shows": shows}, "day")
      and "- Wall; 1" in W.prompt({"place": "A yard", "kind": "outdoors", "pieces": []}, {"shows": shows}, "day"))
plan = {"parts": [
    {"kind": "building", "name": "house", "of": 2, "at": [9, 9, 0], "size_m": [8, 6, 5]},        # guessed off to the east
    {"kind": "block", "name": "wall", "of": 1, "at": [-3, 0, 0], "size_m": [12, 1, 4]},
    {"kind": "beast", "name": "donkey", "of": 4, "at": [5, 5, 0], "height_m": 1.2},
    {"kind": "block", "name": "great gate", "at": [0, 12, 0], "size_m": [10, 1, 7]},              # no thing of the drawing, across its view
    {"kind": "block", "name": "shed", "at": [0, -9, 0], "size_m": [4, 3, 3]},                      # behind the eye
    {"kind": "bench", "name": "bench", "at": [1, 3, 0], "size_m": [1.5, 0.5, 0.5]},               # low: closes no view
    {"kind": "rise", "_land": True, "at": [0, 15, 0], "size_m": [50, 50, 9]}]}
said = WD.fit(plan, m, len(shows))
hs, wl, dk = plan["parts"][0], plan["parts"][1], plan["parts"][2]
check("the house is set where it was measured: ahead, 27 m north of the stage's middle, its own depth kept",
      abs(hs["at"][0]) < 1.5 and abs(hs["at"][1] - hs["size_m"][1] / 2 - (30 - WD.EYE_BACK_M)) < 1.0 and hs["size_m"][1] >= 6 and hs.get("_measured"), hs)
check("the wall the edges cut keeps the side the drawing shows, its written width beyond it, and is no lower than written",
      abs(wl["at"][0] + wl["size_m"][0] / 2 - by["wall"]["x"][1]) < 0.3 and wl["size_m"][0] >= 11.5 and wl["size_m"][2] >= 5.5, wl)
check("the donkey is moved to its place, its height its kind's own", abs(dk["at"][1] - (8 - WD.EYE_BACK_M)) < 1.0 and dk["height_m"] == 1.2, dk)
check("what was moved is said", any("house" in x for x in said), said)
fl = WD.faults(plan, m, len(shows))
check("a tall part the drawing does not show, across its open view, is a fault that names it; nothing else is",
      len(fl) == 1 and fl[0].startswith("great gate: ") and "move it out of the view" in fl[0], fl)
plan["parts"].append({"kind": "block", "name": "x", "of": 40, "at": [0, -9, 0], "size_m": [1, 1, 1]})
check("an \"of\" that names no line is a fault", any(x.startswith('x: "of" is 40') for x in WD.faults(plan, m, len(shows))))
late = {"parts": [{"kind": "tree", "name": "olive", "of": 5, "at": [0.5, 6, 0], "height_m": 6}]}      # of an unmeasured line
check("a part written for a line of the drawing is no fault where the measure found it no place",
      WD.faults(late, m, len(shows)) == [], WD.faults(late, m, len(shows)))
mid = {"parts": [{"kind": "tree", "name": "well tree", "of": 4, "at": [5, 5, 0], "height_m": 3}]}
m2 = dict(m, things=[dict(t, y=[-0.5, 0.5], x=[-0.5, 0.5]) if t["line"] == 3 else t for t in m["things"]])
check("a thing measured in the people's own middle is left where it was written", WD.fit(mid, m2, len(shows)) == [] and mid["parts"][0]["at"][:2] == [5, 5], mid)
small = {"stage_m": [14, 14, 6], "spots": {"p1": {"at": [0.5, 27.5 - 24, 0]}}, "parts": [
    {"kind": "building", "name": "house", "of": 2, "at": [9, 9, 0], "size_m": [8, 6, 5]}]}
m3 = dict(m, things=[dict(t, x=[-0.5, 1.5], y=[3.0, 4.0]) if t["line"] == 1 else t for t in m["things"]])
said3 = WD.fit(small, m3, len(shows), {"building": {"w": (2.5, 60), "d": (2.5, 80), "h": (2.2, 45)}})
hp, spt = small["parts"][0], small["spots"]["p1"]["at"]
check("a measured building is no smaller than its kind may be", hp["size_m"][0] >= 2.5, hp)
check("a spot the measured building stands on is moved to its side, on the stage, and said",
      not (hp["at"][0] - hp["size_m"][0] / 2 <= spt[0] <= hp["at"][0] + hp["size_m"][0] / 2
           and hp["at"][1] - hp["size_m"][1] / 2 <= spt[1] <= hp["at"][1] + hp["size_m"][1] / 2)
      and abs(spt[0]) <= 7 and abs(spt[1]) <= 7 and any('spot "p1" moved' in x for x in said3), (hp, spt, said3))
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import world_land as WL         # noqa: E402
far = WL.far_as_drawn([{"kind": "building", "name": "church", "at": [0, 30, 0], "_measured": True},
                       {"kind": "building", "name": "church", "at": [0, 30, 0]}], {"shows": ["Church; 1; far; 20 m; stone"]}, 7.0)
check("a measured part is not sent out to the far ring; an unmeasured one of a far line still is",
      far[0]["at"][1] == 30 and far[1]["at"][1] > 30, far)
check("no measure: nothing is moved and nothing faulted", WD.fit({"parts": [dict(hs)]}, {}, 6) == [] and WD.faults({"parts": [dict(hs)]}, {}, 6) == [])
# ---- steps and a roof on posts are kinds of their own, not plain blocks
import world_parts as WPT       # noqa: E402
pl = {"schema": WPT.SCHEMA, "stage_m": [14, 14, 8], "ground": [{"name": "g", "material": "stone", "z_m": 0}], "spots": {},
      "parts": [{"kind": "deck", "name": "court", "at": [0, 0, 0], "size_m": [14, 14], "material": "stone", "rail_m": 0},
                {"kind": "steps", "name": "stair", "at": [-4, 9, 0], "size_m": [5, 4, 2.4], "up": "north", "material": "stone"},
                {"kind": "arcade", "name": "walkway", "at": [6, 6, 0], "size_m": [3, 12, 3], "posts": 5, "back": "east",
                 "material": "stone", "roof_material": "tile"}]}
bt = WPT.build(pl)
st = [x for x in bt["structure"] if x["name"] == "stair"]
tops = sorted(round(x["base"][2] + x["size_m"][2], 2) for x in st)
check("steps: built step on step, the lowest at the front and the highest at the back, as high as written",
      len(st) == 12 and tops[0] == 0.2 and tops[-1] == 2.4
      and min(st, key=lambda x: x["base"][2])["size_m"][1] == 4 and max(st, key=lambda x: x["base"][2])["base"][1] > 9, tops)
posts = [x for x in bt["structure"] if x["name"] == "walkway_post"]
check("an arcade: posts on its open side, a wall on its closed one, a roof over, and room to walk under",
      len(posts) == 5 and all(abs(x["from"][0] - (6 - 1.5 + 0.175)) < 0.01 for x in posts)
      and any(x["name"] == "walkway_wall" for x in bt["structure"]) and any(x["name"] == "walkway_roof" for x in bt["structure"])
      and not any(abs(sol[0] - 6) < 0.5 and sol[2] > 1.0 for sol in bt["solids"]), [x["from"] for x in posts])
check("the plan's checker knows both", W.faults(pl, {"place": "x", "kind": "outdoors", "pieces": []}) == [])
check("... and a flight of steps too low to be one is a fault",
      any("stair: h" in x for x in W.faults(dict(pl, parts=pl["parts"][:1] + [dict(pl["parts"][1], size_m=[5, 4, 0.1])] + pl["parts"][2:]),
                                             {"place": "x", "kind": "outdoors", "pieces": []})))
check("a plan made before is kept: the measure is no part of what it is asked for by",
      W.inputs_key({}, {"shows": shows, "measured": m}, "day") == W.inputs_key({}, {"shows": shows}, "day"))
# ---- what the drawing was measured to show is made to order from its own cut, whatever its kind
import place_build as PB        # noqa: E402
check("a measured part carries its own cut of the drawing", plan["parts"][0].get("_box") == by["house"]["box"], plan["parts"][0])
wplan = {"stage_m": [14, 14, 6], "parts": [
    {"kind": "steps", "name": "temple stair", "of": 1, "at": [-4, 12, 0], "size_m": [5, 4, 2.4], "_measured": True, "_box": [0.1, 0.4, 0.4, 0.7]},
    {"kind": "arcade", "name": "market shelter", "at": [5, 12, 0], "size_m": [3, 8, 3]},                       # not measured
    {"kind": "building", "name": "far house", "of": 2, "at": [0, 60, 0], "size_m": [6, 6, 4], "_measured": True, "_box": [0.5, 0.4, 0.6, 0.5]}]}
src = {"w0": __file__, "w2": __file__}
props, left = PB.world_props({"_sheet_png": __file__, "pieces": []}, wplan, records=[], sources=src)
ids = {q["id"]: q for q in props}
check("the measured stair is a piece made from its cut, at its measured place and size; its solid stands meanwhile",
      "w0" in ids and ids["w0"].get("_box") == [0.1, 0.4, 0.4, 0.7] and ids["w0"]["at_xy"] == [-4.0, 12.0]
      and ids["w0"].get("_seen_size_m") == [5.0, 4.0, 2.4] and ids["w0"].get("_drawn_at")
      and any(q.get("_piece") == "w0" for q in left["parts"]), (ids.get("w0"), left["parts"]))
check("a part the drawing was not measured to show stays the plan's solid; one the director chose is made however far off",
      "w1" not in ids and "w2" in ids and len(left["parts"]) == 3, list(ids))
# ---- what is built in full is the director's choice for the place, not a reach in metres
rows = WD.choice_rows(shows, m)
check("the director is shown each measured line with how far off, how big and how much of the picture it is",
      sorted(rows) == [0, 1, 3] and rows[0].startswith("1. Wall: ") and " m off, " in rows[1] and "% of the picture" in rows[3], rows)
qd = WD.choice_ask("A yard", "people meet before the house", shows, m)
check("... with the place, its story and the two ways a thing may be built", '"A yard"' in qd and "people meet before the house" in qd
      and '"build"' in qd and '"background"' in qd and "2. House" in qd)
chd = WD.choice_of({"build": [2, 2, 9, "x", 1], "background": [4]}, m)
check("its answer: the lines it builds, in its order, each once, only measured ones; the rest are background",
      chd == {"build": [1, 0], "background": [3]}, chd)
check("no answer that is one: none", WD.choice_of({"background": [1]}, m) is None and WD.choice_of("yes", m) is None)
check("with no choice every measured line is built, the nearest first", WD.built_lines(m) == [3, 0, 1], WD.built_lines(m))
chosen = {"parts": [{"kind": "building", "name": "house", "of": 2, "at": [9, 9, 0], "size_m": [8, 6, 5]},
                    {"kind": "block", "name": "wall", "of": 1, "at": [-3, 0, 0], "size_m": [12, 1, 4]}]}
WD.fit(chosen, dict(m, choice={"build": [1], "background": [0, 3]}), len(shows))
check("only what the director builds carries its cut; a background thing is still set where the drawing has it",
      chosen["parts"][0].get("_box") and chosen["parts"][0].get("_build") == 1
      and "_box" not in chosen["parts"][1] and chosen["parts"][1].get("_measured"), chosen)
oplan = {"stage_m": [14, 14, 6], "parts": [
    {"kind": "block", "name": "pots", "at": [2, 2, 0], "size_m": [0.6, 0.6, 0.6]}] + [
    {"kind": "block", "name": f"crate {k}", "at": [3 + 0.1 * k, 3, 0], "size_m": [0.8, 0.8, 0.8]} for k in range(7)] + [
    {"kind": "building", "name": "great house", "of": 2, "at": [0, 40, 0], "size_m": [9, 9, 6], "_measured": True,
     "_box": [0.4, 0.3, 0.6, 0.6], "_build": 1}]}
op, _ = PB.world_props({"_sheet_png": __file__, "pieces": []}, oplan, records=[], sources={"w8": __file__})
check("the director's own is asked for first, however far off and however many nearer things there are",
      op and op[0]["id"] == "w8", [q["id"] for q in op])
props0, _ = PB.world_props({"_sheet_png": __file__, "pieces": []}, wplan, records=[], sources={})
check("no cut found for it: no piece is asked for", not props0, props0)
bare = {"parts": [{"kind": "building", "name": "house", "at": [9, 9, 0], "size_m": [8, 6, 5]},
                  {"kind": "beast", "name": "Donkeys", "at": [5, 5, 0], "height_m": 1.2},
                  {"kind": "block", "name": "old house wall", "at": [0, -9, 0], "size_m": [4, 1, 3]}]}
check("a part with no \"of\" named as a line of the drawing is that line's; one only named alike is not",
      WD.name_lines(bare, shows) == 2 and [p.get("of") for p in bare["parts"]] == [2, 4, None], bare)
stand(300, 360, 150.0, 30.0)     # hills far off to the right
gotf = CD.shown_places(gx, gy, gz, ok, shown + [{"line": 6, "name": "hills", "box": box(150, 180, 30, 50)}])
check("what stands only beyond the far limit is the far land's", 6 in gotf["far"] and 6 not in gotf["flat"], (gotf["far"], gotf["flat"]))
mf = WD.in_plan(gotf)
lf = WD.lines(shows + ["Hills; 1; far; 30 m high; grey"], mf)
check("the writer is told to build no part for it", "FAR OFF" in lf[6] and "FAR OFF" not in lf[0], lf[6])
hills = {"parts": [{"kind": "block", "name": "hill backdrop", "of": 7, "at": [0, 90, 0], "size_m": [80, 10, 30]},
                   {"kind": "town", "name": "far village", "of": 7, "at": [0, 90, 0], "size_m": [60, 20]}]}
fh = WD.faults(hills, mf, 7)
check("a block written for the far land is a fault that names it; a town there is not", len(fh) == 1 and fh[0].startswith("hill backdrop: "), fh)
# ---- which way a thing climbs; a measured footprint kept out of the open view
rng_ = np.random.default_rng(3)
Xs, Ys = rng_.uniform(-4, -1, 600), rng_.uniform(5, 9, 600)
check("a flight that climbs to the west is measured so", CD.rise_of(Xs, Ys, 0.3 + (-1 - Xs) * 0.6) == {"rise": "west"})
check("a level top and an upright face climb no way",
      CD.rise_of(Xs, Ys, np.full(600, 1.0) + rng_.normal(0, 0.02, 600)) == {} and CD.rise_of(np.full(600, 2.0) + rng_.normal(0, 0.02, 600), Ys, rng_.uniform(0, 5, 600)) == {})
sgt = [{"deg": [-30.0, -10.0], "open_m": 8.0}, {"deg": [-10.0, 10.0], "open_m": None}, {"deg": [10.0, 30.0], "open_m": 8.0}]
got_r = WD.clear_of_view((-6.0, 1.0, 4.0, 12.0), sgt)       # a west building measured out into the open street
check("a footprint reaching into the open view is drawn back on that side only, to its edge",
      got_r[0] == -6.0 and got_r[2:] == (4.0, 12.0) and got_r[1] < -0.9 and WD._in_view(got_r, sgt) == 0, got_r)
check("one clear of the view is left as it is", WD.clear_of_view((-6.0, -3.0, 5.0, 12.0), sgt) == (-6.0, -3.0, 5.0, 12.0))
stp = {"parts": [{"kind": "steps", "name": "stair", "of": 1, "at": [0, 5, 0], "size_m": [4, 3, 2], "up": "north"}]}
mst = dict(m, things=[dict(t, rise="west") if t["line"] == 0 else t for t in m["things"]])
WD.fit(stp, mst, len(shows))
check("steps climb the way the drawing has them climb", stp["parts"][0]["up"] == "west", stp["parts"][0])
import place_build as PB2       # noqa: E402
mo = PB2.measured_in_the_open({"eye": [0, -5], "eye_yaw_deg": 0, "things": {
    "spec:far_donkey": {"xy": [1, 2], "size_m": [1.2, 0.5, 1.1], "raised_m": 0.33},
    "spec:pot": {"xy": [2, 2], "size_m": [0.4, 0.4, 0.5], "raised_m": 0.45}}}, {"stage_m": [14, 14, 6]})
check("a thing raised a little for its height has its foot hidden and stands on the ground; one raised its own height is up on something",
      mo["far_donkey"].get("at_z") is None and mo["pot"].get("at_z") == 0.45, mo)
# ---- a measure is believed by the size its own line says
check("the size a line says: its largest, of a pair or a span; none where it says none",
      WD.said_size("Hall; 1; near left; about 12 m wide x 8 m high; stone") == 12 and WD.said_size("Jars; 3; near; 0.5-0.8 m high; clay") == 0.8
      and WD.said_size("Post; 1; near; wood") is None)
raw = {"things": [{"line": 0, "name": "hall", "box": [0, 0, .3, .7], "x": [-6.0, -2.0], "y": [8.0, 17.0], "top_m": 6.0, "cut": ""},
                  {"line": 1, "name": "jars", "box": [.5, .5, .6, .7], "x": [3.0, 9.0], "y": [9.0, 16.0], "top_m": 4.0, "cut": ""},
                  {"line": 2, "name": "post", "box": [.7, .2, .72, .7], "x": [4.0, 35.0], "y": [9.0, 40.0], "top_m": 3.0, "cut": ""},
                  {"line": 3, "name": "fire", "box": [.4, .6, .5, .7], "x": [0.0, 1.6], "y": [14.0, 26.0], "top_m": 1.2, "cut": ""}]}
lines4 = ["Hall; 1; near left; about 12 m wide x 8 m high; stone", "Jars; 3; near; 0.5-0.8 m high; clay", "Post; 1; near; wood",
          "Campfire; 1; middle; about 1 m; flames"]
mp = WD.in_plan(raw, lines4)
kept = {t["name"]: t for t in mp["things"]}
check("a thing measured as its line says is believed; one many times off, or with no size said, is not, and is named unsure",
      sorted(kept) == ["fire", "hall"] and mp.get("unsure") == [1, 2], (sorted(kept), mp.get("unsure")))
check("a thing reaches no farther back than it is wide or said to be big",
      kept["fire"]["y"] == [11.0, 12.6] and kept["hall"]["y"] == [5.0, 14.0], (kept["fire"]["y"], kept["hall"]["y"]))
check("with no lines given every measure is taken as it is", len(WD.in_plan(raw)["things"]) == 4)
# ---- the plan is set right by the drawing without being asked for again
cv = {"parts": [dict(q) for q in plan["parts"] if q.get("name") != "x"]}
n0 = len(cv["parts"])
done = WD.clear_view(cv, m, len(shows))
check("a part the drawing does not show in its open view is left out, and said; nothing else goes",
      len(done) == 1 and done[0].startswith("great gate: ") and done[0].endswith("left out")
      and len(cv["parts"]) == n0 - 1 and not any(q.get("name") == "great gate" for q in cv["parts"]) and WD.faults(cv, m, len(shows)) == [], done)
b4 = {"spots": {"s": {"at": [1, 1]}}, "parts": [{"name": "a", "at": [5, 5, 0]}, {"name": "b", "at": [4, 9, 0]}]}
af = {"spots": {"s": {"at": [2, 2]}}, "parts": [{"name": "a", "at": [0.5, 0.5, 0]}, {"name": "b", "at": [4, 12, 0]}]}
bad = lambda q: ["in the middle"] if any(abs(x["at"][0]) < 1.5 and abs(x["at"][1]) < 1.5 for x in q["parts"]) else []   # noqa: E731
put = WD.fit_kept(b4, af, bad)
check("a move that made a fault the plan did not have is undone, that one alone; the other stays where the drawing has it",
      put == ["the spots", "a"] and af["parts"][0]["at"] == [5, 5, 0] and af["parts"][1]["at"] == [4, 12, 0], (put, af))
check("no new fault: nothing is undone", WD.fit_kept(b4, {"spots": {"s": {"at": [2, 2]}}, "parts": [{"name": "a", "at": [5, 6, 0]}, {"name": "b", "at": [4, 12, 0]}]}, bad) == [])
tw = {"parts": [{"kind": "building", "name": "colonnade", "of": 2, "at": [8, 6, 0], "size_m": [6, 9, 3], "_measured": True},
                {"kind": "block", "name": "roofed walkway east", "at": [9, 4, 0], "size_m": [2, 12, 5]},
                {"kind": "block", "name": "well house", "at": [15, -9, 0], "size_m": [3, 3, 3]}]}
dn = WD.clear_view(tw, {"things": [], "sight": []}, len(shows))
check("a part standing where a measured thing of the drawing stands is that thing written twice: left out; one elsewhere stays",
      [q["name"] for q in tw["parts"]] == ["colonnade", "well house"] and len(dn) == 1 and dn[0].startswith("roofed walkway east: "), (dn, tw))
sgv = [{"deg": [-30.0, -15.0], "open_m": 9.0}, {"deg": [-15.0, 15.0], "open_m": None}, {"deg": [15.0, 30.0], "open_m": 9.0}]
sv = {"stage_m": [14, 14, 6], "spots": {"p1": {"at": [1.0, 6.5]}, "p2": {"at": [-1.0, 6.5]}, "p3": {"at": [-5.5, 6.5]}}}
mv = WD.spots_out_of_view(sv, {"sight": sgv}, ["p1", "p3"])
check("a big piece's spot in the open view is slid to the nearer side out of it; a small piece's and one out of the view stay",
      len(mv) == 1 and 'spot "p1"' in mv[0] and sv["spots"]["p1"]["at"][0] > 2.4 and sv["spots"]["p1"]["at"][1] == 6.5
      and sv["spots"]["p2"]["at"] == [-1.0, 6.5] and sv["spots"]["p3"]["at"] == [-5.5, 6.5], (mv, sv["spots"]))
# ---- a made thing is looked at from behind too
import tempfile                 # noqa: E402
from PIL import Image           # noqa: E402
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    Image.new("RGB", (200, 100), "grey").save(td / "sheet.png")
    for n_ in ("a", "b", "c"):
        for v in ("medium", "back"):
            Image.new("RGB", (64, 64), "grey").save(td / f"{n_}_{v}.png")
    (td / "c_back.png").unlink()
    blocks = {k: {"name": "house", "box": [0.1, 0.1, 0.6, 0.9]} for k in ("a", "b", "c")}
    stills = {k: str(td / f"{k}_medium.png") for k in blocks}
    asked = []
    def judge(items):
        asked.extend(i for it in items for i in it["ask"])
        return {it["id"]: {k: ("no: its back is open" if k == "whole" and it["id"] == "b" else
                               "a stone house with a tiled roof" if k == "look" else "yes") for k in it["ask"]} for it in items}
    r = CO.set_like(td / "sheet.png", blocks, stills, judge, td / "out")
check("a model whole from behind passes; one open at the back is to be made again, with the drawing's words for it",
      r["a"]["like"] and r["a"].get("whole") is True and not r["b"]["like"] and r["b"].get("whole") is False
      and "not whole from behind" in r["b"]["why"] and r["b"].get("look"), r)
check("one with no still from behind is judged by its front as before", r["c"]["like"] and "whole" not in r["c"], r["c"])
# ---- a piece that comes with its box is cut by it, and is not lost among the drawing's small things
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    Image.new("RGB", (400, 200), "grey").save(td / "world_sheet.png")
    spc = {"pieces": [{"id": "w2", "kind": "work_piece", "look": "stone building, tan stone", "_box": [0.5, 0.1, 0.9, 0.8]},
                      {"id": "p1", "kind": "bench", "look": "bench, of wood"}]}
    seen_ids = []
    def none(items):
        seen_ids.extend(it["id"] for it in items)
        return {it["id"]: {k: "" for k in it["ask"]} for it in items}
    cuts = CO.sheet_props(td / "world_sheet.png", spc, none, td / "cuts")
    bj = json.loads((td / "cuts" / "boxes.json").read_text())
    cut_there = "w2" in cuts and Path(cuts["w2"]).exists()
check("it is cut from its own box, kept for the measure, and never asked for by name",
      cut_there and bj["spec"].get("w2", {}).get("box") == [0.5, 0.1, 0.9, 0.8]
      and "w2" not in bj.get("unseen", []) and "w2" not in seen_ids and "p1" in seen_ids, (cuts, bj.get("spec"), bj.get("unseen"), seen_ids[:6]))
# ---- a thing set down by the drawing stands there, on the stage or beyond it
import place_layout as PL       # noqa: E402
lay = PL.solve({"kind": "outdoors", "_room_m": [14, 14, 6], "_open_top": True, "openings": [], "pieces": [
    {"id": "w3", "kind": "work_piece", "look": "stone staircase", "against": "free", "at_xy": [-4.0, 12.0],
     "facing_xy": [0.0, -1.0], "_seen_size_m": [3.0, 4.0, 2.0], "_measured": True, "_fitted": True, "_drawn_at": True},
    {"id": "p9", "kind": "work_piece", "look": "bench", "against": "free", "at_xy": [-4.0, 12.0],
     "facing_xy": [0.0, -1.0], "_seen_size_m": [1.5, 0.5, 0.5], "_measured": True, "_fitted": True}]}, {}, None, 0)
pos = {q["id"]: q.get("position") or q.get("c") for q in lay.get("pieces") or []}
check("a structure measured 5 m beyond the stage stands there; a room-style piece given the same spot is kept on the stage",
      pos.get("w3") and abs(pos["w3"][1] - 12.0) < 0.01 and pos.get("p9") and pos["p9"][1] <= 7.0, pos)
sys.exit(print("all passed") if not fails else f"{len(fails)} failed")
