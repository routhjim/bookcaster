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

plan = {"stage_m": [8, 6.5, 3.2], "spots": {"p9": {"at": [2.0, -1.0]}},
        "parts": [{"kind": "room", "name": "study", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2],
                   "windows": [{"side": "west", "at_m": 1.0}, {"side": "north", "at_m": 2.0}]},
                  {"kind": "block", "name": "mantelpiece", "at": [0, 3.0, 1.2], "size_m": [1.4, 0.7, 0.1]}]}
depth = {"room_m": [5.0, 4.0, 2.2], "eye": [0.0, -2.4, 1.5], "hfov_deg": 60.0,
         "things": {"spec:p1": {"xy": [0.2, 0.1], "facing": [0, -1], "size_m": [1.6, 0.85, 0.78], "against": None},
                    "spec:w1": {"xy": [0.0, 1.8], "facing": [0, -1], "size_m": [1.9, 0.6, 1.5], "against": "north"}}}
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
