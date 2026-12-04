"""12-04: the Baker Street study's walls were one texture cut from its stone chimney breast and its floor one cut
from its rug: a room's surfaces were cut from fixed parts of its sheet, whatever stood there, and a wall had one
finish. Now they are cut where the sheet was seen to show them bare, and a wall with panelling under its paper
has a lower band of its own. Run: python tools/tests/test_room_two_finishes_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "", "places", "scenes"):
    sys.path.insert(0, str(A / sub))
import world_parts as WP  # noqa: E402
import world_land as WL  # noqa: E402
import world_plan as WPL  # noqa: E402
import concept as CO  # noqa: E402

# a wall with a lower band: every stretch below 1 m is the band's, above it the wall's; none crosses the line
o = WP._Out()
WP.room(o, {"name": "r", "at": [0, 0, 0], "size_m": [8, 6, 3.2], "wall": "w", "floor": "f", "roof": "none",
            "windows": [{"side": "east", "at_m": 0, "width_m": 1.0, "z_m": 0.8, "height_m": 1.5}],
            "dado": {"material": "low", "height_m": 1.0}})
walls = [b for b in o.structure if "_wall_" in b["name"]]
lows = [b for b in walls if b["material"] == "low"]
highs = [b for b in walls if b["material"] == "w"]
assert lows and highs
assert all(b["base"][2] + b["size_m"][2] <= 1.0 + 1e-6 for b in lows), lows
assert all(b["base"][2] >= 1.0 - 1e-6 for b in highs), highs
# (under the window: the sill's stretch, 0-0.8, is all band)
assert any(abs(b["size_m"][2] - 0.8) < 1e-6 and b["material"] == "low" for b in walls)
# without one: one finish, as before
o2 = WP._Out()
WP.room(o2, {"name": "r", "at": [0, 0, 0], "size_m": [8, 6, 3.2], "wall": "w", "roof": "none"})
assert {b["material"] for b in o2.structure if "_wall_" in b["name"]} == {"w"}

# where the sheet shows them bare: the boxes (x0, y0, x1, y1) become the parts (x0, x1, y0, y1)
p = WL.bare_parts({"wall": [0.05, 0.2, 0.15, 0.4], "low": [0.0, 0.6, 0.1, 0.75], "floor": [0.0, 0.8, 0.2, 0.95],
                   "two": True})
assert p["wall"] == (0.05, 0.15, 0.2, 0.4) and p["low"] == (0.0, 0.1, 0.6, 0.75) and p["floor"] == (0.0, 0.2, 0.8, 0.95)
assert p["roof"] == WL.ROOM_PARTS["roof"]
# no second finish seen: no band; nothing seen: the fixed parts
assert "low" not in WL.bare_parts({"low": [0.0, 0.6, 0.1, 0.75], "two": False})
assert WL.bare_parts(None) == WL.ROOM_PARTS

# the finish takes a band where a lower swatch was cut
plan = {"parts": [{"kind": "room", "name": "r", "at": [0, 0, 0], "size_m": [8, 6, 3.2]}], "ground": []}
f = WL.finish_room(plan, {}, {"wall": "#806040"}, {"wall": {"texture": "w.png", "tile_m": 1.0},
                                                   "low": {"texture": "l.png", "tile_m": 0.8}})
room = f["parts"][0]
assert room["dado"] == {"material": "room_wall_low", "height_m": WL.DADO_M}
assert f["materials"]["room_wall_low"]["texture"] == "l.png"
assert "dado" not in WL.finish_room(plan, {}, {"wall": "#806040"}, {"wall": {"texture": "w.png", "tile_m": 1}})["parts"][0]

# the bare read: its answers as boxes, and whether the walls have two finishes
ans = {"bare": {"wall": "[50, 200, 150, 400]", "low": "none", "floor": "[0, 800, 200, 950]"}, "two": {"two": "Yes."}}
r = CO.read_bare(Path("x.png"), lambda asks: ans)
assert r["wall"] == [0.05, 0.2, 0.15, 0.4] and r["low"] is None and r["two"] is True

# the plan is not asked again for it: the bare boxes are no input of the plan
c = {"shows": ["desk"], "said": "a study"}
assert WPL.inputs_key({}, c, "", "", "") == WPL.inputs_key({}, dict(c, bare={"wall": [0, 0, 1, 1]}), "", "", "")
print("ok")
