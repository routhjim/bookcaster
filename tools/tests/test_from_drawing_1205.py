"""12-05: a room's drawing is the list of what the room holds. Of the quarters' twelve drawn things two were built
(the story's pieces were the list), three were measured, and the cabin stood 6.8 m wide with a bunk 3.4 m high (a
round hatch taken for a 2 m door). Every thing the drawing shows is boxed in it and is a piece, made from its own
picture; each made model is stood on its outline in the drawing (img3d/sheet_fit.py) and the set stands it exactly
so; the drawing's own words for its things' sizes set its scale.
Run: python tools/tests/test_from_drawing_1205.py"""
import json
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", "places", ""):
    sys.path.insert(0, str(A / sub))
sys.path.insert(0, str(A.parent))
import concept as CO  # noqa: E402
import place_build as PB  # noqa: E402
from PIL import Image  # noqa: E402

SHOWS = ["Plastic stool; 1; near, left; about 0.5 m; moulded plastic, grey.",
         "Bunk bed with two mattresses; 1; middle distance, left; about 2 m tall, 2 m long; rusted steel frame.",
         "Hanging curtain; 1; middle distance, right; about 2 m tall, 1 m wide; fabric, grey.",
         "Wall shelf/table; 1; near, left; about 0.6 m; wood with white top.",
         "Pair of boots; 1; middle distance, left floor; about 0.3 m; leather, brown.",
         "Metal cup; 1; near, left on shelf; about 0.1 m; metal, silver.",
         "Recessed ceiling light; 1; far, top left; about 0.3 m; fixture, warm white.",
         "Recessed ceiling light; 1; far, top right; about 0.3 m; fixture, warm white.",
         "Riveted steel wall; 1; all round; about 3 m; steel."]

# the sheet's lines, thing by thing
inv = {t["name"]: t for t in CO.sheet_inventory(SHOWS)}
assert "riveted steel wall" not in inv, inv.keys()               # (the room's own part: no thing)
assert inv["recessed ceiling light"]["n"] == 2
assert inv["bunk bed with two mattresses"]["said_m"] == 2.0 and inv["bunk bed with two mattresses"]["said_dim"] == "h"
assert inv["plastic stool"]["said_dim"] == "longest"
assert CO.thing_heads("wall shelf or table") == {"shelf", "table"}
assert CO.thing_heads("pair of boots") == {"boots"} and CO.thing_heads("bunk bed with two mattresses") == {"bed"}
print("ok inventory")

# every drawn thing boxed; the story's pieces are the drawn things of their names; the rest are things of the place
d = Path(tempfile.mkdtemp())
pic = d / "world_sheet.png"
Image.new("RGB", (1000, 600), (110, 105, 95)).save(pic)
pic.with_suffix(".json").write_text(json.dumps({"shows": SHOWS}))
spec = {"pieces": [{"id": "p1", "kind": "bed", "look": "bunk, a narrow sleeping platform"},
                   {"id": "p2", "kind": "curtain", "look": "heavy grey fabric curtain, frayed"},
                   {"id": "p3", "kind": "locker", "look": "storage locker, a narrow box with a door"},
                   {"id": "p5", "kind": "chair", "look": "lightweight moulded plastic stool with no back, grey"}]}
TH = {"plastic stool": "[[10, 700, 160, 985]]", "bunk bed with two mattresses": "[[95, 155, 375, 862]]",
      "hanging curtain": "[[565, 125, 775, 735]]", "wall shelf or table": "[[0, 550, 172, 690]]",
      "pair of boots": "[[346, 651, 415, 751]]", "metal cup": "[[38, 520, 72, 575]]",
      "recessed ceiling light": "[[185, 0, 276, 48], [700, 0, 790, 48]]"}
OWN = {"p1": "[100, 160, 372, 858]"}                              # (only the bed is found by its own name)


def ask(asks):
    out = {}
    for a in asks:
        q = a["ask"]
        if "boxes" in q:
            nm = next((n for n in TH if f"each {n} in" in q["boxes"] or f"each {n} (" in q["boxes"]), None)
            out[a["id"]] = {"boxes": TH.get(nm, "")}
        else:
            out[a["id"]] = {"seen": "yes" if a["id"] in OWN else "no", "box": OWN.get(a["id"], ""), "facing": "front"}
    return out


got = CO.sheet_props(pic, spec, ask, d / "cuts")
bj = json.loads((d / "cuts" / "boxes.json").read_text())
by = {t["name"]: t for t in bj["things"]}
assert by["bunk bed with two mattresses"]["of"] == "p1"           # (its own box is the drawn bunk's)
assert by["hanging curtain"]["of"] == "p2" and by["plastic stool"]["of"] == "p5"   # (by their names)
assert "p3" in bj["unseen"] and "p2" not in bj["unseen"] and "p5" not in bj["unseen"], bj["unseen"]
assert by["metal cup"].get("on") == by["wall shelf or table"]["id"]               # (in the shelf's own picture)
own = [t for t in bj["things"] if not t.get("of") and not t.get("on")]
assert {t["name"] for t in own} == {"wall shelf or table", "pair of boots", "recessed ceiling light"}, own
assert len([t for t in own if t["name"] == "recessed ceiling light"]) == 2
for t in own:                                                     # (each cut out for itself and measured)
    assert t["id"] in bj["spec"] and bj["_spec_kinds"][t["id"]] == "work_piece"
assert "p2" in got and "p5" in got and by["pair of boots"]["id"] in got, got
print("ok drawn things")

# the drawing's words for its things' sizes set its scale; the fit's sizes speak before the measure's
depth = {"room_m": [6.0, 10.0, 4.0], "eye": [0.0, -3.0, 2.0], "camera": {"scale": 1.6},
         "things": {"spec:p1": {"xy": [-2.0, 3.0], "size_m": [2.0, 3.5, 3.4]},
                    "spec:p2": {"xy": [2.0, 4.0], "size_m": [2.4, 0.4, 4.2]},
                    "spec:p5": {"xy": [-2.5, 1.0], "size_m": [0.8, 0.8, 1.0]}},
         "drawn": [dict(by[n], id=by[n]["id"]) for n in by]}
k = PB.said_scale(depth, None)
assert k is not None and abs(k - 0.5) < 0.1, k                    # (2 / 3.4, 2 / 4.2, 0.5 / 1.0: the middle)
assert PB.said_scale({"drawn": depth["drawn"][:1], "things": depth["things"]}, None) is None   # (too few speak)
fit = {"things": {"p1": {"xy": [-2.2, 3.2], "z": 0.0, "facing": [-1.0, 0.0], "yaw_deg": 270, "size_m": [3.4, 1.7, 3.4]},
                  "s9": {"xy": [3.3, 2.2], "z": 3.4, "facing": [1.0, 0.0], "yaw_deg": 90, "size_m": [1.2, 0.1, 0.7]}}}
f2 = PB.fit_scaled(fit, 0.5)
assert f2["things"]["p1"]["size_m"] == [1.7, 0.85, 1.7] and f2["things"]["s9"]["z"] == 1.7
d2 = PB.scaled(depth, 0.5)
assert d2["room_m"] == [3.0, 5.0, 2.0] and d2["things"]["spec:p1"]["xy"] == [-1.0, 1.5] and d2["camera"]["scale"] == 0.8
print("ok scale by the drawing's words")

# a fitted piece stands as its fit has it; up off the floor it hangs there
ps = PB.fitted_pieces([{"id": "p1", "kind": "bed", "at_xy": [0, 0], "hangs_m": 1.0, "_plan_size_m": [1, 1, 1]},
                       {"id": "s9", "kind": "work_piece"}, {"id": "p9", "kind": "chair", "at_xy": [1, 1]}], f2)
assert ps[0]["at_xy"] == [-1.1, 1.6] and ps[0]["facing_xy"] == [-1.0, 0.0] and "hangs_m" not in ps[0]
assert ps[0]["_seen_size_m"] == [1.7, 0.85, 1.7] and ps[0]["_fitted"]
assert ps[1]["hangs_m"] == 1.7 and ps[2] == {"id": "p9", "kind": "chair", "at_xy": [1, 1]}
# ... and the layout is set exactly so, a piece it left out put back
lay = {"pieces": [{"id": "p1", "name": "bed_p1", "kind": "bed", "asset": "a1", "position": [0.3, 0.3],
                   "facing": [0, -1], "size_m": [1.7, 0.85, 1.7], "rect": [0, 0, 1, 1], "on": "x", "on_z_m": 0.4}]}
rec = {"p1": {"asset": "a1", "size_m": [1.7, 0.85, 1.7]}, "s9": {"asset": "a9", "size_m": [0.6, 0.05, 0.35]}}
done = PB.as_fitted(lay, {"pieces": ps}, rec, f2)
q1, q9 = lay["pieces"]
assert done == ["p1", "s9"] and q1["position"] == [-1.1, 1.6] and q1["facing"] == [-1.0, 0.0] and "on" not in q1
assert q1["rect"] == [-1.525, 0.75, -0.675, 2.45], q1["rect"]     # (turned a quarter: its length along y)
assert q9["hang"] and q9["z_m"] == 1.7 and q9["asset"] == "a9" and q9["position"] == [1.65, 1.1]
print("ok fitted")
# ... called by its own name, as any piece is (12-08: the hangar's hung lockers were "the work piece s2" in its keys)
lay = {"pieces": []}
PB.as_fitted(lay, {"pieces": [dict(ps[1], look="storage locker, metal, grey; far future")]}, rec, f2)
assert lay["pieces"][0]["called"] == "storage locker", lay["pieces"][0]
print("ok fitted, by its own name")

# the plan's plain solids for things go once the drawing gives its own; the room's own parts stay
plan = {"parts": [{"kind": "room", "name": "crew quarters"}, {"kind": "block", "name": "ventilation grate"},
                  {"kind": "block", "name": "wall access panel"}, {"kind": "block", "name": "dais step"},
                  {"kind": "barrel", "name": "barrel"}, {"kind": "pole", "name": "west wall post"},
                  {"kind": "stalls", "name": "west wall stalls"}, {"kind": "barrel", "name": "barrel near west wall"},
                  {"kind": "bench", "name": "bench along south wall"}, {"kind": "block", "name": "step at the north wall"}]}
kept = [p["name"] for p in PB.plan_less_drawn(plan, depth, {})["parts"]]
assert kept == ["crew quarters", "dais step", "west wall post", "step at the north wall"], kept
assert PB.plan_less_drawn(plan, {"drawn": depth["drawn"][:1]}, {}) == plan       # (too few drawn things: as it was)
print("ok plan less drawn")

# a size is read from the part that says one, wherever the sheet's reader put it (a hangar's lines came with the
# distance and the side as two parts: "left" was read for the size and none of its fifteen things said one)
SIX = ["Spacecraft; 1; middle distance; left; about 5 m; grey metal hull.",
       "Storage locker; 10; middle distance; right; about 1 m each; grey metal, stacked in two rows.",
       "Fuel nozzle with hanging hose; 1; near; left; about 1 m tall; brass nozzle and black rubber hose.",
       "Yellow floor line; 2; near; about 3 m long"]
six = {t["name"]: t for t in CO.sheet_inventory(SIX)}
assert six["spacecraft"]["said_m"] == 5.0 and six["spacecraft"]["where"] == "middle distance, left"
assert six["spacecraft"]["words"] == "grey metal hull" and six["storage locker"]["n"] == 10
assert six["fuel nozzle with hanging hose"]["said_dim"] == "h" and six["yellow floor line"]["said_m"] == 3.0
assert inv["hanging curtain"]["where"] == "middle distance, right" and inv["hanging curtain"]["words"] == "fabric, grey"
assert inv["plastic stool"]["said_m"] == 0.5 and inv["plastic stool"]["words"] == "moulded plastic, grey"
print("ok a size from the part that says one")
# ... and kept things take their sizes from the lines as they are read now (their boxes are not asked again)
old = [{"id": "s5", "name": "spacecraft", "said_m": None, "said_dim": None, "box": [0, 0, 1, 1]}, {"id": "s9", "name": "gone"}]
new = CO.said_anew(old, SIX)
assert new[0]["said_m"] == 5.0 and new[0]["said_dim"] == "longest" and new[0]["box"] == [0, 0, 1, 1] and new[1] == old[1]
print("ok kept things' sizes")

# which drawn thing a piece is: asked of the drawing with its things numbered in it. (A stable's "cradle", found by
# its name alone, was boxed round its gate and its manger together and a third thing was built there; its plan's
# "straw pile" had the manger's box and its "left manger" the gate's.)
d3 = Path(tempfile.mkdtemp())
pic3 = d3 / "world_sheet.png"
Image.new("RGB", (1000, 600), (120, 100, 80)).save(pic3)
pic3.with_suffix(".json").write_text(json.dumps({"shows": [
    "Wooden manger trough; 2; middle distance; about 1.5 m; wood.", "Metal barred gate; 1; far, left; about 1.5 m; iron.",
    "Scattered hay; 1; near; about 1 m; straw.", "Iron gate or grille; 1; far, left; about 1.5 m; iron."]}))
TH3 = {"wooden manger trough": "[[180, 490, 430, 680], [600, 580, 810, 780]]", "metal barred gate": "[[200, 210, 430, 520]]",
       "iron gate or grille": "[[202, 212, 428, 518]]",
       "scattered hay": "[[0, 690, 200, 950]]"}
OWN3 = {"p1": "[180, 220, 440, 670]", "w2": "[200, 210, 430, 520]", "w8": "[180, 480, 440, 680]"}   # (as it was found)
WHICH = {"p1": "1", "w2": "Box 1.", "w3": "2", "w8": "4", "w5": "0", "p9": "the gate"}
seen_asks = {}


def ask3(asks):
    out = {}
    for a in asks:
        q = a["ask"]
        if "which" in q and "1 wooden manger trough; 2 wooden manger trough" not in q["which"]:
            out[a["id"]] = {"which": "0"}          # (asked again among the things no piece is yet: none of them)
        elif "which" in q:
            seen_asks[a["id"]] = (a["image"], q["which"])
            out[a["id"]] = {"which": WHICH.get(a["id"][7:], "")}
        elif "boxes" in q:
            nm = next((n for n in TH3 if f"each {n} in" in q["boxes"] or f"each {n} (" in q["boxes"]), None)
            out[a["id"]] = {"boxes": TH3.get(nm, "")}
        else:
            out[a["id"]] = {"seen": "yes" if a["id"] in OWN3 else "no", "box": OWN3.get(a["id"], ""), "facing": "front"}
    return out


spec3 = {"pieces": [{"id": "p1", "kind": "cradle", "look": "manger, a rectangular wooden feeding trough"},
                    {"id": "w2", "kind": "work_piece", "look": "left manger trough, wood, brown.; Judea"},
                    {"id": "w3", "kind": "work_piece", "look": "right manger trough, wood, brown."},
                    {"id": "w5", "kind": "work_piece", "look": "donkey, a living animal"},
                    {"id": "w8", "kind": "work_piece", "look": "a heap of straw pile, of dry grass"},
                    {"id": "p9", "kind": "gate", "look": "iron gate"}]}
got3 = CO.sheet_props(pic3, spec3, ask3, d3 / "cuts")
b3 = json.loads((d3 / "cuts" / "boxes.json").read_text())
of3 = {t["id"]: t.get("of") for t in b3["things"]}
assert of3 == {"s1": "p1", "s2": "w3", "s3": "p9", "s4": "w8"}, of3     # (the gate by its name: its answer was no number)
assert b3["spec"]["p1"]["box"] == [0.18, 0.49, 0.43, 0.68], b3["spec"]["p1"]      # (the manger's own box, not both)
assert "w2" in b3["unseen"] and "w5" in b3["unseen"] and "p1" not in b3["unseen"], b3["unseen"]   # (w2 is p1's thing)
assert b3["spec"]["w8"]["box"] == [0.0, 0.69, 0.2, 0.95] and "w2" not in b3["spec"]
img, q = seen_asks["_which_p1"]
assert img.endswith("world_sheet_things.png") and Path(img).exists()
assert "1 wooden manger trough; 2 wooden manger trough; 3 metal barred gate; 4 scattered hay" in q, q
assert "the cradle (manger, a rectangular wooden feeding trough)?" in q and "left manger trough, wood, brown.?" in seen_asks["_which_w2"][1]
print("ok which thing a piece is")

# a piece left without a thing is asked for again among the things no piece is yet. (12-07: the quarters' "small
# cot" got no plain answer beside its "bed"; the drawing's list called the cot a bench, so the bench was built from
# the drawing and the cot, unseen, from its words, in front of the bed.)
d4 = Path(tempfile.mkdtemp())
pic4 = d4 / "world_sheet.png"
Image.new("RGB", (1000, 600), (90, 90, 90)).save(pic4)
pic4.with_suffix(".json").write_text(json.dumps({"shows": [
    "Bed; 1; centre, middle distance; about 2 m long; grey.", "Bench; 1; left, middle distance; about 1.8 m long; grey.",
    "Wall lamp; 1; right, near; about 0.4 m tall; metal."]}))
TH4 = {"bed": "[[318, 521, 701, 722]]", "bench": "[[142, 553, 325, 810]]", "wall lamp": "[[888, 152, 925, 300]]"}
asked4 = []


def ask4(asks):
    out = {}
    for a in asks:
        q = a["ask"]
        if "which" in q:
            full = "1 bed; 2 bench" in q["which"]
            asked4.append((a["id"][7:], full))
            out[a["id"]] = {"which": ({"p1": "1", "p2": "1 or 2"} if full else {"p2": "1", "p3": "0"}).get(a["id"][7:], "0")}
        elif "boxes" in q:
            nm = next((n for n in TH4 if f"each {n} in" in q["boxes"] or f"each {n} (" in q["boxes"]), None)
            out[a["id"]] = {"boxes": TH4.get(nm, "")}
        else:
            out[a["id"]] = {"seen": "no", "box": "", "facing": "front"}
    return out


spec4 = {"pieces": [{"id": "p1", "kind": "bed", "look": "bunk, a narrow flat sleeping platform"},
                    {"id": "p2", "kind": "single_bed", "look": "small cot with thin mattress"},
                    {"id": "p3", "kind": "locker", "look": "storage locker"}]}
CO.sheet_props(pic4, spec4, ask4, d4 / "cuts")
b4 = json.loads((d4 / "cuts" / "boxes.json").read_text())
assert {t["name"]: t.get("of") for t in b4["things"]} == {"bed": "p1", "bench": "p2", "wall lamp": None}, b4["things"]
assert b4["spec"]["p2"]["box"] == [0.142, 0.553, 0.325, 0.81] and b4["unseen"] == ["p3"], (b4["spec"], b4["unseen"])
assert ("p2", False) in asked4 and ("p1", False) not in asked4          # (only the pieces left without a thing)
print("ok a piece left without a thing is asked for among the things no piece is yet")

# a room stood by its drawing's own things: no rule remakes a kind of thing from words after
assert PB.drawn_first({"things": {"a": {}, "b": {}, "c": {}}}) and not PB.drawn_first({"things": {"a": {}}}) and not PB.drawn_first(None)
print("ok drawn first")

# a thing's cut shows it alone: the other, smaller things inside its box are covered (a hangar's window was drawn
# and shaped with the fighter that stood before it); a bigger thing behind it, and its own box, are not
win, ship, lamp, wall = [0.2, 0.2, 0.8, 0.6], [0.25, 0.4, 0.5, 0.7], [0.9, 0.1, 0.95, 0.2], [0.0, 0.0, 1.0, 0.9]
assert CO.others_in(win, [win, ship, lamp, wall, [0.21, 0.2, 0.8, 0.6]]) == [ship]
assert CO.others_in(ship, [win, ship, lamp, wall]) == []
d4 = Path(tempfile.mkdtemp())
Image.new("RGB", (100, 100), (200, 30, 30)).save(d4 / "p.png")
CO.cut(d4 / "p.png", win, d4 / "a.png", hide=[ship])
a = Image.open(d4 / "a.png")
assert a.getpixel((15, 30)) == CO.HIDE_GREY and a.getpixel((50, 10)) == (200, 30, 30), (a.size, a.getpixel((15, 30)))
CO.cut(d4 / "p.png", win, d4 / "b.png")
assert Image.open(d4 / "b.png").getpixel((15, 30)) == (200, 30, 30)
print("ok a cut shows its thing alone")

# 12-06: a thing is drawn without the other things in its cut, said by name (the study's desk, cut with the chair
# behind it, was made desk and chair)
import tempfile as _tf  # noqa: E402
from PIL import Image as _Im  # noqa: E402
_d = Path(_tf.mkdtemp())
_Im.new("RGB", (200, 100), (90, 90, 90)).save(_d / "sheet.png")
desk, chair, lamp, far = [0.14, 0.58, 0.47, 0.98], [0.27, 0.48, 0.41, 0.88], [0.22, 0.35, 0.28, 0.62], [0.8, 0.1, 0.9, 0.3]
named = [("desk", desk), ("chair", chair), ("lamp", lamp), ("clock", far)]
assert CO.beside(desk, named) == ["chair"] and CO.beside(far, named) == [] and CO.beside(lamp, named) == []
assert chair in CO.others_in(desk, [desk, chair, lamp, far])            # (a third of the desk: covered now)
CO.cut(_d / "sheet.png", desk, _d / "p1.png", without=["chair"])
assert (_d / "p1.without.txt").read_text() == "chair"
sys.path.insert(0, str(A / "places")); sys.path.insert(0, str(A / "refs"))
import pieces as _P  # noqa: E402
m1 = _P.cut_mark(_d / "p1.png")
CO.cut(_d / "sheet.png", desk, _d / "p1.png")
assert not (_d / "p1.without.txt").exists() and _P.cut_mark(_d / "p1.png") == m1    # (the picture alone marks it)
import ref_draw as _RD  # noqa: E402
pr = _RD.cut_prompt("One single object, alone: desk, oak", "", ["chair", "books"])
# (named as things not to draw, they were drawn: the study's desk with a chair under it, 12-07)
assert "chair" not in pr and "books" not in pr and "desk" in pr
print("ok a thing is drawn again with no other thing named")

# 12-06: a thing is drawn again by the drawing's own name for it; that name marks the cut only where the story's
# words name another thing, and what a drawing came with (found while it is made) marks nothing
CO.cut(_d / "sheet.png", desk, _d / "p2.png", name="stone fireplace")
assert (_d / "p2.name.txt").read_text() == "stone fireplace"
m_same = _P.cut_mark(_d / "p2.png", "fireplace, stone, grey")
(_d / "p2.hide.json").write_text('{"names": ["bench"], "boxes": []}')
assert _P.cut_mark(_d / "p2.png", "A forge fire of burning coals") == m_same
CO.cut(_d / "sheet.png", desk, _d / "p2.png")
assert not (_d / "p2.name.txt").exists() and _P.cut_mark(_d / "p2.png") == m_same
print("ok a thing is drawn by the drawing's own name")

# (12-07: a piece whose box went to a thing of another kind, with no drawn thing its own, is unseen: the stable's
# "barrel" had its amphora's box, was neither measured nor unseen, and was built before the bench by the plan's guess.
# One a drawn thing is, is not: it stands by the thing that kept the box.)
_bj = {"unseen": ["w5"], "spec": {"p3": {"box": [0, 0, 1, 1]}, "s4": {"box": [0, 0, 1, 1]}},
       "things": [{"id": "s9", "of": "p3"}, {"id": "s2", "of": "p6"}],
       "_spec_kinds": {"p3": "work_piece", "w5": "work_piece", "w9": "work_piece", "p6": "bench", "s4": "work_piece"}}
assert CO.unseen_in(_bj) == ["w5", "w9"], CO.unseen_in(_bj)
print("ok a piece left without a box of its own is unseen")
