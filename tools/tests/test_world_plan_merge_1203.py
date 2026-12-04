"""12-03: the Baker Street study was built twice over (the spec's pieces at the plan's spots AND the plan's own
parts: two desks, three chairs, the plan's rug a floor of its own), and its curtains hung over its windows.
Run: python tools/tests/test_world_plan_merge_1203.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "", "places", "scenes"):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402

plan = {"stage_m": [8, 6.5, 3.2], "spots": {"p1": {"at": [0, -1.0], "facing": [0, 1]},
                                            "p6": {"at": [-3.0, 2.5]}, "p9": {"at": [1, 1]}},
        "parts": [{"kind": "room", "name": "study_shell", "at": [0, 0, 0], "size_m": [8, 6.5, 3.2],
                   "windows": [{"side": "west", "at_m": 0, "width_m": 1.0}, {"side": "east", "at_m": 0.5, "width_m": 1.0}]},
                  {"kind": "table", "name": "writing_desk", "at": [0.0, -1.8, 0], "yaw_deg": 180},
                  {"kind": "block", "name": "bookshelf_west", "at": [-3.8, 2.5, 0]},
                  {"kind": "block", "name": "bookshelf_east", "at": [3.8, 2.5, 0]},
                  {"kind": "block", "name": "rug", "at": [0, -0.5, 0.01]},
                  {"kind": "block", "name": "clock", "at": [0, 3.0, 1.3]},
                  {"kind": "block", "name": "curtain_west", "at": [-3.9, 0, 0], "size_m": [0.1, 1.2, 2.5]},
                  {"kind": "block", "name": "curtain_east", "at": [3.9, 0.5, 0], "size_m": [0.1, 1.2, 2.5]},
                  {"kind": "block", "name": "fireplace", "at": [0, 3.0, 0]}]}
sp = {"pieces": [{"id": "p1", "kind": "writing_desk"}, {"id": "p6", "kind": "bookcase"},
                 {"id": "p8", "kind": "rug"}, {"id": "p3", "kind": "clock"}, {"id": "p9", "kind": "stool"}]}
m = PB.same_things(sp, plan)
names = [p["name"] for p in m["parts"]]
# each thing once: the desk, the nearer bookcase and the rug are the spec's pieces, standing where the plan's parts do
assert "writing_desk" not in names and "bookshelf_west" not in names and "rug" not in names, names
assert "bookshelf_east" in names and "fireplace" in names
assert "clock" not in names and m["spots"]["p3"] == {"at": [0.0, 3.0], "z": 1.3}  # (a raised part: the piece, at its height, 12-04)
assert m["spots"]["p1"]["at"] == [0.0, -1.8] and m["spots"]["p6"]["at"] == [-3.8, 2.5]
assert m["spots"]["p8"]["at"] == [0.0, -0.5]
assert m["spots"]["p9"] == {"at": [1, 1]}                      # (nothing of its kind in the plan: as it was)
f = m["spots"]["p1"]["facing"]
assert abs(f[0]) < 1e-6 and abs(f[1] - 1.0) < 1e-6, f          # (yaw 180: facing +y)
c = PB.curtains_aside(plan)
cw = next(p for p in c["parts"] if p["name"] == "curtain_west")
ce = next(p for p in c["parts"] if p["name"] == "curtain_east")
assert abs(abs(cw["at"][1]) - 1.1) < 1e-6 and cw["at"][0] == -3.9, cw     # (beside the window, not over it)
assert abs(ce["at"][1] - 1.6) < 1e-6, ce
fp = next(p for p in c["parts"] if p["name"] == "fireplace")
assert fp["at"] == [0, 3.0, 0]
print("ok")
