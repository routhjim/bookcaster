"""12-04: every drawn room was laid out from the language model's words (the study 8 m by 6.5, its bookcases on the
side walls, its fireplace small and far), and nothing measured the drawing. A room's world sheet is measured
(img3d/concept_depth.py) and the set laid out by it: the room that size, each thing where the drawing has it and as
big, a camera where the drawing was seen from. Run: python tools/tests/test_measured_room_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "", "places", "scenes"):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402
sys.path.insert(0, str(A / "scenes"))

plan = {"stage_m": [8, 6.5, 3.2], "spots": {"p9": {"at": [2.0, -1.0]}},
        "parts": [{"kind": "room", "name": "study", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2],
                   "windows": [{"side": "west", "at_m": 1.0}, {"side": "north", "at_m": 2.0}]},
                  {"kind": "block", "name": "mantelpiece", "at": [0, 3.0, 1.2], "size_m": [1.4, 0.7, 0.1]}]}
depth = {"room_m": [5.0, 4.0, 2.2], "eye": [0.0, -2.4, 1.5], "hfov_deg": 60.0,
         "things": {"spec:p1": {"xy": [0.2, 0.1], "facing": [0, -1], "size_m": [1.6, 0.85, 0.78], "against": None},
                    "spec:w1": {"xy": [0.0, 1.8], "facing": [0, -1], "size_m": [1.9, 0.6, 1.5], "against": "north"},
                    "spec:p8": {"xy": [0.0, 0.3], "facing": [0, -1], "size_m": [2.4, 1.6, 0.02]}}}
m = PB.measured_room(plan, depth)
room = m["parts"][0]
assert room["size_m"] == [5.0, 4.0, 2.6] and m["stage_m"][:2] == [5.0, 4.0], room      # (its height at least 2.6)
assert room["windows"][0]["at_m"] == round(1.0 * 4 / 6.5, 3) and room["windows"][1]["at_m"] == round(2.0 * 5 / 8, 3)
mantel = m["parts"][1]
assert mantel["at"] == [0.0, round(3.0 * 4 / 6.5, 3), 1.2], mantel                     # (by the back wall still)
assert m["spots"]["p9"]["at"] == [round(2.0 * 5 / 8, 3), round(-1.0 * 4 / 6.5, 3)]
assert PB.measured_room(plan, None) is plan and PB.measured_room(plan, {"room_m": None}) is plan

ps = PB.measured_pieces([{"id": "p1", "kind": "writing_desk", "at_xy": [0, -1.8]},
                         {"id": "w1", "kind": "work_piece", "at_xy": [0, 3.0]},
                         {"id": "p5", "kind": "books", "at_xy": [0.2, -1.0], "at_z": 0.76}], depth)
assert ps[0]["at_xy"] == [0.2, 0.1] and ps[0]["_seen_size_m"] == [1.6, 0.85, 0.78] and ps[0]["facing_xy"] == [0, -1]
assert ps[1]["at_xy"] == [0.0, 1.68] and ps[1]["longest_m"] == 1.9 and ps[1]["_seen_size_m"] == [1.9, 0.6, 1.5]
assert ps[2]["at_xy"] == [0.2, -1.0]                    # (not measured: as it was)

# the whole: with a measured sheet the room is its size and no front strip is cleared; a camera at the eye
sp = {"pieces": [{"id": "p1", "kind": "writing_desk", "look": "desk"}], "period_words": ""}
w = PB.with_world(sp, {"stage_m": [8, 6.5, 3.2], "spots": {"p1": {"at": [0, -1.8]}},
                       "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2]}]}, depth=depth)
assert w["_room_m"][:2] == [5.0, 4.0] and w["_sheet_eye"] == [0.0, -2.4, 1.5]
assert next(p for p in w["pieces"] if p["id"] == "p1")["at_xy"] == [0.2, 0.1]
print("ok")
# a room is no smaller than its kind's medium size where its drawing does not show a wall
assert PB.kind_least("study") == (4.4, 3.8)
m2 = PB.measured_room(plan, {"room_m": [3.0, 3.0, 3.0]}, least=(4.4, 3.8))
assert m2["parts"][0]["size_m"][:2] == [4.4, 3.8], m2["parts"][0]
# a thing the drawing has against a wall stands at that wall, its back to it
fp = PB.measured_pieces([{"id": "w1", "kind": "work_piece"}], depth)[0]
assert abs(fp["at_xy"][1] - (4.0 / 2 - 0.6 / 2 - 0.02)) < 1e-6, fp
print("ok walls")
# the room's windows where its drawing has them, each within its wall; the plan's curtain then beside its window
dw = dict(depth, things={f"spec:q{i}": {"xy": [0, 0], "size_m": [1, 1, 1]} for i in range(3)}, off_floor={"seen:0": {"kind": "window", "hangs_m": 0.7, "wall": "west", "xy": [-2.5, -1.0],
                                       "size_m": [1.1, 0.15, 2.0]},
                            "seen:1": {"kind": "window", "hangs_m": 0.7, "wall": "east", "xy": [2.5, -9.0],
                                       "size_m": [1.1, 0.15, 2.0]}})
wn = PB.measured_windows(dw, [5.0, 4.0, 2.8])
assert wn[0] == {"side": "west", "at_m": -1.0, "width_m": 1.1, "z_m": 0.7, "height_m": 1.95}, wn
assert wn[1]["at_m"] == round(-2.0 + 0.55 + 0.1, 3)                                    # (kept within its wall)
cplan = {"stage_m": [8, 6.5, 3.2], "spots": {},
         "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2],
                    "windows": [{"side": "west", "at_m": 0, "width_m": 1.0}]},
                   {"kind": "block", "name": "curtain_west", "at": [-3.9, 0.0, 0], "size_m": [0.1, 1.2, 2.5]}]}
cw = PB.with_world({"pieces": [], "period_words": ""}, cplan, depth=dw)
room_ = cw["_solid_world"]["parts"][0]
assert room_["windows"][0]["at_m"] == -1.0, room_["windows"]
cur = next(p for p in cw["pieces"] if "curtain" in p.get("look", "")) if any("curtain" in p.get("look", "") for p in cw["pieces"]) \
    else next(p for p in cw["_solid_world"]["parts"] if "curtain" in p["name"])
y_ = (cur.get("at_xy") or cur.get("at"))[1]
assert abs(abs(y_ - (-1.0)) - (0.55 + PB.CURTAIN_W_M / 2 - PB.CURTAIN_OVERLAP_M)) < 1e-6, y_   # (over its edge)
print("ok windows")
# a window measured as a thing on a raised part of the floor is a window: its sill that height, at least half
# as wide as it is tall in a side wall
dt = {"room_m": [4.67, 6.57, 2.33], "things": {"seen:0": {"kind": "window", "xy": [-2.235, 2.443], "against": "west",
                                                          "size_m": [0.348, 0.155, 1.613], "raised_m": 0.524}}}
wt = PB.measured_windows(dt, [4.67, 6.57, 2.6])
assert len(wt) == 1 and wt[0]["side"] == "west" and wt[0]["z_m"] == 0.524 and wt[0]["width_m"] >= 0.55 * 1.613 - 1e-3, wt
print("ok raised windows")
# every window has a curtain drawn back on either side of it, twins of the room's curtain; its words the drawing's
cp = {"stage_m": [5, 4, 3], "spots": {},
      "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [5, 4, 3],
                 "windows": [{"side": "west", "at_m": -0.5, "width_m": 1.0}, {"side": "east", "at_m": 0.5, "width_m": 1.0}]},
                {"kind": "block", "name": "curtain_east", "at": [2.4, 3.0, 0], "size_m": [0.1, 1.2, 2.5], "material": "canvas"}]}
cs = PB.with_world({"pieces": [], "period_words": "", "_sheet_shows": ["curtains; 2; left and right; 1.2; fabric, red"]}, cp)
curt = [p for p in cs["pieces"] if "curtain" in p.get("look", "")]
assert len(curt) == 4 and len({p["id"] for p in curt}) == 4, curt
assert all("fabric, red" in p["look"] and "canvas" not in p["look"] and not p.get("source") for p in curt)
west = sorted(p["at_xy"][1] for p in curt if p["at_xy"][0] < 0)
assert west == [-1.125, 0.125], west                                        # (over either edge of the west window)
assert all(p["_seen_size_m"][0] == PB.CURTAIN_W_M and "single curtain panel" in p["look"] for p in curt)
assert all(p["_seen_size_m"][2] > 1.5 for p in curt)                         # (from the floor to its rod)
print("ok curtains")
# a thing not measured moves with the measured one the plan stood nearest it (the desk chair with its desk)
mv = PB.measured_pieces([{"id": "p1", "kind": "writing_desk", "at_xy": [0.0, -1.0]},
                         {"id": "p2", "kind": "desk_chair", "at_xy": [0.0, -0.4]},
                         {"id": "p9", "kind": "armchair", "at_xy": [-2.4, 1.9]}],
                        {"room_m": [5, 4, 3], "things": {"spec:p1": {"xy": [0.2, 0.5], "facing": [0, -1],
                                                                       "size_m": [1.5, 0.8, 0.76]}}})
by_ = {p["id"]: p for p in mv}
assert by_["p2"]["at_xy"] == [0.2, 1.1], by_["p2"]                          # (as far as its desk moved)
assert by_["p9"]["at_xy"] == [-2.4, 1.9]                                     # (too far from it: where it was)
# a floor thing measured standing up off the floor (its foot hidden) is as tall as from the floor to its top
bc = PB.measured_pieces([{"id": "p6", "kind": "bookcase", "at_xy": [0, 0]}],
                        {"room_m": [5, 4, 3], "things": {"spec:p6": {"xy": [-1.5, 1.8], "facing": [0, -1],
                                                                       "size_m": [1.2, 0.4, 1.34], "raised_m": 0.7}}})
assert bc[0]["_seen_size_m"][2] == 2.04, bc
print("ok follow")
# a desk's chair behind its desk, facing as the desk does; a piece with no picture of its own in the drawing's words
dc = PB.desk_chairs([{"id": "p1", "kind": "writing_desk", "at_xy": [0.0, 1.0], "facing_xy": [0, -1],
                      "_seen_size_m": [1.5, 0.8, 0.76]},
                     {"id": "p2", "kind": "desk_chair", "at_xy": [0.0, 0.2]}])
assert dc[1]["at_xy"] == [0.0, 1.75] and dc[1]["facing_xy"] == [0.0, -1.0], dc[1]
assert PB.sheet_words(["chair; 1; left; 0.8; wood and fabric, dark brown and patterned"], "armchair") == \
    "wood and fabric, dark brown and patterned"
ww = PB.with_world({"pieces": [{"id": "p7", "kind": "armchair", "look": "Upholstered armchair; 1883"}],
                    "period_words": "", "_sheet_shows": ["chair; 1; left; 0.8; wood and fabric, dark brown and patterned"]},
                   {"stage_m": [5, 4, 3], "spots": {"p7": {"at": [-1, 0]}},
                    "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [5, 4, 3]}]})
assert ww["pieces"][0]["look"] == "Upholstered armchair, wood and fabric, dark brown and patterned; 1883", ww["pieces"][0]
print("ok chairs")
# a plan part of a wall kind up on a wall (the study's "picture_frame") hangs as a piece of that kind
assert PB.kind_word("picture_frame") == "picture" and PB.kind_word("bookshelf_east") == "bookcase"
pf = {"stage_m": [5, 4, 3], "spots": {},
      "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [5, 4, 3]},
                {"kind": "block", "name": "picture_frame", "at": [2.4, 1.0, 1.5], "size_m": [0.05, 0.6, 0.8]}]}
pr2, rest2 = PB.world_props({"period_words": "", "_sheet_shows": ["picture; 1; right; 0.1; wood and canvas, framed"]}, pf,
                            records=[])
pic = next(p for p in pr2 if p["kind"] == "picture")
assert pic["hangs_m"] == 1.5 and pic["at_xy"] == [2.4, 1.0] and "wood and canvas" in pic["look"], pic
assert "picture_frame" not in [p["name"] for p in rest2["parts"]]
# hung where the plan has it, on the nearest wall
lay = {"size_m": [5, 4, 3], "openings": [], "pieces": []}
PB.hang(lay, [dict(pic, id="w1")], {"w1": {"size_m": [0.7, 0.05, 0.55], "asset": "a"}}, None)
hp = lay["pieces"][0]
assert abs(hp["position"][0] - (2.5 - 0.035)) < 1e-3 and abs(hp["position"][1] - 1.0) < 1e-3 and hp["z_m"] == 1.5, hp
print("ok picture")
# a sheet measured for too few of its pieces is not trusted: the plan's room stands
thin = {"room_m": [6.0, 8.5, 3.0], "things": {"spec:p1": {"xy": [0, 0], "facing": [0, -1], "size_m": [1, 1, 1]}}}
tw2 = PB.with_world({"pieces": [{"id": "p1", "kind": "writing_desk", "look": "desk"}], "period_words": ""},
                    {"stage_m": [5, 4, 3], "spots": {"p1": {"at": [0, -0.5]}},
                     "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [5, 4, 3]}]}, depth=thin)
assert tw2["_room_m"][:2] == [5.0, 4.0] and "_sheet_eye" not in tw2, tw2["_room_m"]
print("ok thin")
# a measured twin keeps its own size; a piece cut from the sheet is made in the sheet's colour too
tw3 = PB.with_world({"pieces": [{"id": "p6", "kind": "bookcase", "look": "bookcase", "source": "/x/p6.png"}],
                     "period_words": "", "_sheet_shows": ["bookshelves; 2; left and right; 2.0; wood, dark brown"]},
                    {"stage_m": [5, 4, 3], "spots": {"p6": {"at": [-2, 0]}},
                     "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0], "size_m": [5, 4, 3]},
                               {"kind": "block", "name": "bookshelf_west", "at": [-2.2, 0, 0], "size_m": [0.4, 1.0, 2.0]},
                               {"kind": "block", "name": "bookshelf_east", "at": [1.5, 1.7, 0], "size_m": [1.4, 0.4, 2.4]}]},
                    depth={"room_m": [5, 4, 3], "eye": [0, -2, 1.4], "hfov_deg": 65,
                           "things": {"spec:p6": {"xy": [-2.2, 0], "facing": [1, 0], "size_m": [1.0, 0.4, 2.0]},
                                      "spec:w1": {"xy": [1.5, 1.7], "facing": [0, -1], "size_m": [1.4, 0.4, 2.4]},
                                      "spec:q9": {"xy": [0, 0], "size_m": [1, 1, 1]}}})
bks = {p["id"]: p for p in tw3["pieces"] if p["kind"] == "bookcase"}
assert bks["w1"]["_seen_size_m"] == [1.4, 0.4, 2.4] and bks["p6"]["_seen_size_m"] == [1.0, 0.4, 2.0], bks
assert bks["p6"].get("_sheet_said") and "dark brown" in bks["p6"]["look"], bks["p6"]
print("ok twin size")
# a seat turned as its drawing shows it (asked of its own cut); one against a wall faces the room as before
import concept as _CO
assert _CO.facing_of("Front-left.") == [-0.707, -0.707] and _CO.facing_of("right") == [1.0, 0.0] and _CO.facing_of("?") is None
fp = PB.measured_pieces([{"id": "p7", "kind": "armchair", "at_xy": [0, 0], "facing_xy": [0, -1]},
                         {"id": "p6", "kind": "bookcase", "at_xy": [0, 0]}],
                        {"room_m": [5, 4, 3], "facings": {"p7": [0.707, -0.707], "p6": [1.0, 0.0]},
                         "things": {"spec:p7": {"xy": [-1, 0], "facing": [0, -1], "size_m": [0.8, 0.8, 0.9]},
                                    "spec:p6": {"xy": [1.8, 1], "facing": [0, -1], "size_m": [1, 0.4, 2], "against": "north"}}})
assert fp[0]["facing_xy"] == [0.707, -0.707] and fp[1]["facing_xy"] == [0.0, -1.0], fp
print("ok facing")
# a thing the drawing shows hung on a wall hangs there, as high and as big as the drawing has it
hp = PB.measured_pieces([{"id": "p4", "kind": "locker", "at_xy": [0, 0]}],
                        {"room_m": [4, 7, 2.6], "things": {},
                         "off_floor": {"spec:p4": {"kind": "locker", "hangs_m": 1.25, "wall": "west", "xy": [-1.6, 0.9],
                                                   "size_m": [0.47, 0.15, 0.82]}}})
assert hp[0]["hangs_m"] == 1.25 and hp[0]["at_xy"] == [-1.6, 0.9] and hp[0]["_seen_size_m"] == [0.47, 0.282, 0.82], hp
print("ok hung measured")
# a seat against a wall is turned too, unless the turn faces it into (or along) its wall
fw = PB.measured_pieces([{"id": "p7", "kind": "armchair", "at_xy": [0, 0]}, {"id": "p8", "kind": "chair", "at_xy": [0, 0]}],
                        {"room_m": [5, 4, 3], "facings": {"p7": [0.707, -0.707], "p8": [-1.0, 0.0]},
                         "things": {"spec:p7": {"xy": [-2.2, 0], "facing": [1, 0], "size_m": [0.8, 0.8, 0.9], "against": "west"},
                                    "spec:p8": {"xy": [-2.2, 1], "facing": [1, 0], "size_m": [0.5, 0.5, 0.9], "against": "west"}}})
assert fw[0]["facing_xy"] == [0.707, -0.707] and fw[1]["facing_xy"] == [1.0, 0.0], fw
print("ok seat at wall")
# a thing against a side wall keeps its measured height, its kind's footprint to that height, its back to the wall
sw = PB.measured_pieces([{"id": "w4", "kind": "bookcase", "at_xy": [0, 0]}],
                        {"room_m": [4.3, 6.6, 2.5], "things": {"spec:w4": {"xy": [-2.04, 1.15], "facing": [1, 0],
                                                                         "size_m": [0.41, 0.178, 2.0], "against": "west"}}})
assert sw[0]["_seen_size_m"] == [1.1, 0.35, 2.0] and sw[0]["at_xy"] == [-1.955, 1.15], sw
print("ok side wall footprint")
# a thing the plan hangs that the drawing measures down to the floor stands on it
fh = PB.measured_pieces([{"id": "p3", "kind": "curtain", "at_xy": [0, 0], "hangs_m": 2.0}],
                        {"room_m": [3.6, 7.7, 2.6], "things": {"spec:p3": {"xy": [0.3, 3.7], "facing": [0, -1],
                                                                         "size_m": [1.0, 0.2, 2.5], "against": "north"}}})
assert "hangs_m" not in fh[0], fh
print("ok floor-length")
# a floor thing's hidden foot counts in its height only while it stays near its kind's height
rt = PB.measured_pieces([{"id": "p6", "kind": "table", "at_xy": [0, 0]}, {"id": "b1", "kind": "bookcase", "at_xy": [0, 0]}],
                        {"room_m": [4, 7, 2.6], "things": {
                            "spec:p6": {"xy": [0.8, 0.6], "facing": [0, -1], "size_m": [1.0, 0.6, 0.7], "raised_m": 0.515},
                            "spec:b1": {"xy": [0, 3.2], "facing": [0, -1], "size_m": [1.1, 0.35, 1.3], "raised_m": 0.7}}})
assert rt[0]["_seen_size_m"][2] == 0.7 and rt[1]["_seen_size_m"][2] == 2.0, rt
print("ok raised height")
# an unmeasured piece that follows a measured one onto its spot is slid off it, within the room
fo = PB.measured_pieces([{"id": "p1", "kind": "bed", "at_xy": [-1.0, 0.0]}, {"id": "p2", "kind": "bed", "at_xy": [-1.2, 0.0]}],
                        {"room_m": [3.6, 7.7, 2.6], "things": {"spec:p1": {"xy": [-1.0, 1.45], "facing": [1, 0],
                                                                         "size_m": [1.4, 2.1, 1.2], "against": "west"}}})
f1, f2 = PB._foot(fo[0]), PB._foot(fo[1])
assert min(f1[3], f2[3]) - max(f1[1], f2[1]) <= 0.05 or min(f1[2], f2[2]) - max(f1[0], f2[0]) <= 0.05, (f1, f2)
assert f2[3] <= 7.7 / 2, f2
print("ok clear of")
# a side-wall thing cut by the picture's edge keeps its far end and grows toward the eye
se = PB.measured_pieces([{"id": "w4", "kind": "bookcase", "at_xy": [0, 0]}],
                        {"room_m": [4.3, 6.6, 2.5], "boxes": {"w4": [0.0, 0.04, 0.09, 0.86]},
                         "things": {"spec:w4": {"xy": [-2.04, 1.15], "facing": [1, 0], "size_m": [0.41, 0.178, 2.0],
                                                "against": "west"}}})
assert se[0]["at_xy"] == [-1.955, 0.805], se
print("ok edge grows")

# a bed stands the way round its drawing shows it (12-04: the quarters' second bunk, along the back wall in its
# drawing, was built facing the camera, its length into the room); a bookcase, wider than deep, never turns
import blocks as _BK  # noqa: E402
_dep = {"eye": [0.0, -3.0, 1.5], "hfov_deg": 65.0, "room_m": [4.0, 6.0, 2.6], "camera": {"plain": True}}
_cam = _BK.camera({"eye": _dep["eye"], "hfov_deg": 65.0})
_bed = PB.L.PK["bed"]["size_m"]
_along = _BK.seen_box(_cam, [0.0, 3.0 - _bed[0] / 2 - 0.02], [_bed[0], _bed[1], 0.8], [1.0, 0.0])
_dep["boxes"] = {"b1": _along}
_q = {"id": "b1", "kind": "bed", "at_xy": [0.0, 2.0], "_seen_size_m": [1.1, 1.6, 0.8], "facing_xy": [0.0, -1.0],
      "_measured": True}
_got = PB.turned_to_drawing(_q, _dep, "north", 4.0, 6.0)
assert abs(_got["facing_xy"][0]) == 1.0 and _got.get("_turned"), _got          # (turned: its length along the wall)
_bc = dict(_q, id="b1", kind="bookcase")
assert PB.turned_to_drawing(_bc, _dep, "north", 4.0, 6.0) == _bc               # (a bookcase keeps its back to it)
_into = _BK.seen_box(_cam, [0.0, 3.0 - _bed[1] / 2 - 0.02], [_bed[0], _bed[1], 0.8], [0.0, -1.0])
_dep["boxes"] = {"b1": _into}
assert PB.turned_to_drawing(_q, _dep, "north", 4.0, 6.0) == _q                 # (drawn into the room: kept)
print("ok turned to its drawing")
# a hung thing measured from its drawing keeps its own spot: it never follows a measured thing near it
_dep2 = {"room_m": [4.0, 6.0, 2.6], "things": {"spec:a": {"xy": [-1.5, 0.9], "size_m": [0.5, 0.4, 0.9]}},
         "off_floor": {"spec:l": {"hangs_m": 2.0, "xy": [-1.7, 3.0], "size_m": [0.2, 0.15, 0.3], "wall": "west"}}}
_ps = PB.measured_pieces([{"id": "a", "kind": "locker", "at_xy": [-1.6, 2.6]},
                          {"id": "l", "kind": "lamp", "at_xy": [-1.5, 3.2], "hangs_m": 1.8}], _dep2)
_l = next(q for q in _ps if q["id"] == "l")
assert _l["at_xy"] == [-1.7, 3.0] and _l["hangs_m"] == 2.0, _l
print("ok hung keeps its spot")
# a piece the drawing does not show is left out of the room built from it, unless the story's words name it (the
# forge's plan stood a cabinet before its hearth; its drawing has none)
_sp = {"pieces": [{"id": "w4", "kind": "cabinet"}, {"id": "p7", "kind": "work_piece", "phrases": ["the sword"]},
                  {"id": "p1", "kind": "anvil"}], "relations": []}
_left = PB.left_unseen(_sp, {"unseen": ["w4", "p7"]})
assert [p["id"] for p in _left["pieces"] if not p.get("_unseen")] == ["p7", "p1"] and _left["_unseen_left_out"] == ["w4"]
assert [p["id"] for p in _left["pieces"]] == ["w4", "p7", "p1"]             # (still listed, for the drawing's search)
assert PB.left_unseen(_sp, {"unseen": []}) is _sp
print("ok unseen left out")
# a measured thing raised off the floor, its box inside a lower-reaching one, stands on that thing (the forge's anvil
# on its block, both boxed as one by the drawing)
_dep3 = {"room_m": [6.0, 9.0, 2.6], "boxes": {"a": [0.19, 0.6, 0.37, 0.76], "b": [0.19, 0.6, 0.37, 0.93]},
         "things": {"spec:a": {"xy": [0.08, 0.34], "size_m": [0.79, 0.63, 0.36], "raised_m": 0.38},
                    "spec:b": {"xy": [0.1, 0.2], "size_m": [0.78, 0.62, 0.77]}}}
_ps3 = {q["id"]: q for q in PB.measured_pieces([{"id": "a", "kind": "work_piece"}, {"id": "b", "kind": "work_piece"}], _dep3)}
assert _ps3["a"]["at_z"] == 0.38 and _ps3["a"]["at_xy"] == _ps3["b"]["at_xy"], _ps3["a"]
assert _ps3["a"]["_seen_size_m"][2] == 0.36 and _ps3["b"]["_seen_size_m"][2] == 0.38, (_ps3["a"], _ps3["b"])
print("ok stands on")
# a follower carried past its wall is brought back inside the room
_c = PB.clear_of({"id": "b", "kind": "bench", "at_xy": [3.7, 0.8], "_seen_size_m": [1.4, 0.45, 0.9]}, [], 5.93, 9.8)
assert _c["at_xy"][0] <= 5.93 / 2, _c
print("ok follower inside")
# a floor block a piece stood on in the plan moves with it; a truss overhead does not; a rug moves nothing
_pl = {"parts": [{"kind": "block", "name": "dais", "at": [0.0, 1.0, 0], "size_m": [2.0, 1.0, 0.3]},
                 {"kind": "block", "name": "truss", "at": [0.0, 1.0, 3.0], "size_m": [6.0, 0.2, 0.2]}]}
_mv = PB.blocks_follow(_pl, [{"id": "t", "kind": "chair", "_measured": True, "_plan_xy": [0.2, 1.1], "at_xy": [0.3, 4.0]},
                             {"id": "r", "kind": "rug", "_measured": True, "_plan_xy": [0.0, 1.0], "at_xy": [0.0, -2.0]}])
assert _mv["parts"][0]["at"] == [0.1, 3.9, 0] and _mv["parts"][1]["at"] == [0.0, 1.0, 3.0], _mv["parts"]
print("ok blocks follow")
# a pole's far end scales with its foot (the king's hall's posts leaned through its walls)
_mr = PB.measured_room({"parts": [{"kind": "room", "size_m": [8.0, 4.0, 3.0]},
                                  {"kind": "pole", "at": [-3.8, 1.0, 0], "to": [-3.8, 1.0, 3.0]}], "stage_m": [8, 4, 3]},
                       {"room_m": [6.0, 10.0, 3.0]})
_pole = _mr["parts"][1]
assert _pole["at"][0] == _pole["to"][0] == -2.85 and _pole["at"][1] == _pole["to"][1] == 2.5, _pole
print("ok pole scaled")
# a measure far under its kind, its things' kinds agreeing, is rescaled as a whole: what the drawing's camera sees is
# the same; a room widened that far to hold its kind gets its height raised with it
import blocks as _BK2  # noqa: E402
_d4 = {"room_m": [4.0, 8.0, 2.5], "eye": [0.0, -4.0, 1.5], "hfov_deg": 60.0,
       "things": {"spec:a": {"kind": "spacecraft", "xy": [0.0, 2.0], "size_m": [2.0, 3.0, 1.0]},
                  "spec:b": {"kind": "crate", "xy": [1.0, 1.0], "size_m": [0.3, 0.3, 0.3]}}}
_r4 = PB.depth_at_scale(_d4, (36.0, 24.0))
assert _r4["_rescaled"] > 1.5 and _r4["room_m"][0] > 4.0 * 1.5, _r4["room_m"]
_s1 = _BK2.seen_box(_BK2.camera(_d4), _d4["things"]["spec:a"]["xy"], _d4["things"]["spec:a"]["size_m"])
_s2 = _BK2.seen_box(_BK2.camera(_r4), _r4["things"]["spec:a"]["xy"], _r4["things"]["spec:a"]["size_m"])
assert all(abs(a - b) < 1e-3 for a, b in zip(_s1, _s2)), (_s1, _s2)
assert PB.depth_at_scale({"room_m": [4.5, 6.9, 2.6], "things": {}}, (5.0, 4.0))["room_m"] == [4.5, 6.9, 2.6]
_mr2 = PB.measured_room({"parts": [{"kind": "room", "size_m": [40.0, 28.0, 12.0]}], "stage_m": [40, 28, 12]},
                        {"room_m": [4.4, 8.3, 2.6]}, least=(36.0, 24.0))
assert _mr2["parts"][0]["size_m"][2] == 12.0, _mr2["parts"][0]
print("ok rescaled")
# 12-05: a plan part naming a space (a passage beyond a doorway) is no piece to shape
_sp = {"pieces": [], "period_words": ""}
_pl = {"stage_m": [8, 6, 3], "parts": [
    {"kind": "block", "name": "dark passage beyond north doorway", "at": [-2.5, 2.5, 0], "size_m": [2.0, 1.0, 2.5]},
    {"kind": "block", "name": "quenching trough", "at": [1.0, 1.0, 0], "size_m": [0.8, 0.5, 0.6]}]}
_got = PB.world_props(_sp, _pl, records=[])[0]
_names = " ".join(p["look"] for p in _got)
assert "passage" not in _names and "trough" in _names, _names
print("ok space not thing")
# 12-05: a drawn room's dressing the drawing's words do not name (the stable's garland and torches) is left out
_pl2 = {"parts": [{"kind": "garland", "name": "greenery garland"}, {"kind": "lights", "name": "hanging oil lamps"},
                  {"kind": "lamp", "name": "west wall torch"}, {"kind": "block", "name": "left manger trough"}]}
_sp2 = {"_sheet_shows": ["Hanging oil lamps; 7; middle distance, centre-right; about 0.3 m each; brass with flame.",
                         "The walls are rough stone; green straw on the west side."]}
_kept = [p["name"] for p in PB.drawn_dressing(_pl2, _sp2)["parts"]]
assert _kept == ["hanging oil lamps", "left manger trough"], _kept
assert PB.drawn_dressing(_pl2, {})["parts"] == _pl2["parts"]          # (no words read: as planned)
print("ok drawn dressing")
# 12-05: a piece the story names, not found in its drawing, takes the place of an unnamed measured piece of its name
_sp3 = {"pieces": [{"id": "p1", "kind": "cradle", "look": "manger, a wooden feeding trough", "phrases": ["in the manger"],
                    "at_xy": [-0.8, 3.4]},
                   {"id": "w3", "kind": "work_piece", "look": "right manger trough, wood", "phrases": [],
                    "_measured": True, "at_xy": [0.9, 1.2], "_seen_size_m": [1.2, 0.7, 0.6]},
                   {"id": "w4", "kind": "work_piece", "look": "barrel, of timber", "phrases": [], "_measured": True,
                    "at_xy": [1.0, 1.0]}]}
_o3 = {p["id"]: p for p in PB.named_as_drawn(_sp3, {"unseen": ["p1"]})["pieces"]}
assert _o3["p1"]["at_xy"] == [0.9, 1.2] and _o3["p1"]["_measured"] and _o3["w3"].get("_unseen"), _o3
assert not _o3["w4"].get("_unseen")
assert PB.named_as_drawn(_sp3, {"unseen": []})["pieces"] == _sp3["pieces"]
print("ok named as drawn")
# 12-05: a plan-sized piece is measured no bigger than PLAN_BIG_K times the plan's size (its box held the stall too)
_got4 = PB.measured_pieces([{"id": "w2", "kind": "work_piece", "look": "left manger trough", "at_xy": [0, 0],
                             "_plan_size_m": [1.5, 0.5, 0.4]}],
                           {"things": {"spec:w2": {"xy": [-1.5, 3.4], "size_m": [1.886, 1.132, 1.909]}},
                            "room_m": [4.3, 8.0, 2.5]})[0]
assert _got4["_seen_size_m"] == [1.886, 1.132, 0.8], _got4["_seen_size_m"]
_pl5 = {"stage_m": [8, 6, 3], "parts": [{"kind": "block", "name": "quenching trough", "at": [1.0, 1.0, 0],
                                         "size_m": [0.8, 0.5, 0.6]}]}
assert PB.world_props({"pieces": []}, _pl5, records=[])[0][0]["_plan_size_m"] == [0.8, 0.5, 0.6]
print("ok plan big")
# 12-05: a dais goes under the measured piece the plan had nearest it, that piece on its top
_pl6 = {"parts": [{"kind": "block", "name": "dais step", "at": [0, 0.7, 0], "size_m": [2, 0.3, 0.2]},
                  {"kind": "block", "name": "roof truss", "at": [0, 0, 3.0], "size_m": [8, 0.15, 0.4]}]}
_ps6 = [{"id": "p1", "kind": "chair", "_measured": True, "_plan_xy": [0, 1.5], "at_xy": [0.26, 4.25],
         "_seen_size_m": [1.2, 1.24, 2.0]}]
_pl6b, _ps6b = PB.dais_under(_pl6, _ps6)
_d6 = _pl6b["parts"][0]
assert _d6["at"][:2] == [0.26, 4.25] and _d6["size_m"][:2] == [2.0, 1.74] and _ps6b[0]["at_z"] == 0.2, (_d6, _ps6b)
assert _pl6b["parts"][1] == _pl6["parts"][1]
print("ok dais under")
# 12-05: a measure its things' kinds confirm keeps its scale; its kind's least widens it by 1.5 at most
_dep7 = {"room_m": [4.37, 7.86, 2.57], "things": {
    "spec:p1": {"kind": "spacecraft", "xy": [0, 2], "size_m": [1.96, 2.94, 1.11]},
    "spec:p4": {"kind": "crate", "xy": [-1, 1], "size_m": [0.35, 0.35, 0.48]},
    "spec:w1": {"kind": "door", "xy": [-1, 3.7], "size_m": [1.93, 0.26, 2.17]},
    "spec:w2": {"kind": "window", "xy": [1.4, 2], "size_m": [2.69, 0.45, 2.36]}}}
_s7 = PB.depth_at_scale(_dep7, (36.0, 24.0))
assert _s7.get("_scale_ok") and _s7["room_m"] == _dep7["room_m"], _s7.get("room_m")
_pl7 = {"stage_m": [40, 28, 12], "parts": [{"kind": "room", "name": "hangar", "at": [0, 0, 0], "size_m": [40, 28, 12]}]}
_r7 = [p for p in PB.measured_room(_pl7, _s7, least=(36.0, 24.0))["parts"] if p["kind"] == "room"][0]["size_m"]
assert abs(_r7[0] - 6.555) < 0.01 and abs(_r7[1] - 7.86) < 0.01, _r7
print("ok scale by things")

# (12-07: a piece the sheet was never looked through for is not shown by it either: the stable's plan "barrel" was in
# no list of its sheet's reading and stood before the bench by the plan's guess. The people, the ground, a thing
# taken from the drawing and a measured piece are not asked about; a sheet read before "asked" was kept says only
# its unseen.)
_sp9 = {"pieces": [{"id": "w8", "kind": "work_piece"}, {"id": "w9", "kind": "work_piece"}, {"id": "p3", "kind": "work_piece"},
                   {"id": "x1", "kind": "bystander"}, {"id": "g1", "kind": "terrain"}, {"id": "s4", "kind": "work_piece", "_drawn": True},
                   {"id": "p9", "kind": "bench", "phrases": ["on the bench"]}]}
assert PB.not_shown(_sp9, {"unseen": ["w8"], "asked": ["w8", "p3"]}) == {"w8", "w9", "p9"}
assert PB.not_shown(_sp9, {"unseen": ["w8"]}) == {"w8"} and PB.not_shown(_sp9, None) == set()
_l9 = PB.left_unseen(_sp9, {"unseen": ["w8"], "asked": ["w8", "p3"]})
assert _l9["_unseen_left_out"] == ["w8", "w9"], _l9["_unseen_left_out"]          # (the named bench stays)
print("ok a piece never asked of the sheet is left out")
