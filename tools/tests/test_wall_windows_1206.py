"""12-06: a window its drawing shows is a window in its wall, by its box alone, its pane the drawing's own picture.
Made as a solid from its picture and stood by its outline, the study's window was a slab, then a window, then stood
aslant. Run: python tools/tests/test_wall_windows_1206.py"""
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", ""):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402
import presets as PR  # noqa: E402
import world_parts as WP  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

# a room 4 wide, 6 deep, 2.6 high, the eye 1.4 up at its near end looking straight down it (level, no turn)
depth = {"room_m": [4.0, 6.0, 2.6],
         "camera": {"intr": [0.8, -1.4, 0.5, 0.5], "axes": [[1, 0, 0], [0, 0, 1], [0, 1, 0]], "d": 1.4,
                    "cx": 0.0, "cy": 3.0, "scale": 1.0}}
E_ = PB._Eye(depth)
u, v = E_.seen((1.0, 6.0, 2.0))
h = E_.hit(u, v, "north")
assert abs(h[0] - 1.0) < 1e-6 and abs(h[1] - 6.0) < 1e-6 and abs(h[2] - 2.0) < 1e-6, h


def box_of(pts):
    q = [E_.seen(p) for p in pts]
    return [min(a for a, _ in q), min(b for _, b in q), max(a for a, _ in q), max(b for _, b in q)]


# a window in the back wall, 1.2 wide from 0.9 to 2.1 up, 0.5 right of the middle
r = PB.wall_rect(box_of([(-0.1, 6, 0.9), (1.1, 6, 0.9), (-0.1, 6, 2.1), (1.1, 6, 2.1)]), depth)
assert r["side"] == "north" and abs(r["at_m"] - 0.5) < 0.01 and abs(r["width_m"] - 1.2) < 0.01, r
assert abs(r["z_m"] - 0.9) < 0.01 and abs(r["height_m"] - 1.2) < 0.01
# one in the right wall, from 3 to 4 m down the room (the set's -0.5 .. 0.5 from its middle... y 3.5): read at its near end
r = PB.wall_rect(box_of([(2, 3.0, 1.0), (2, 4.0, 1.0), (2, 3.0, 2.0), (2, 4.0, 2.0)]), depth)
assert r["side"] == "east" and abs(r["at_m"] - 0.5) < 0.02 and abs(r["width_m"] - 1.0) < 0.02, r
assert abs(r["z_m"] - 1.0) < 0.02 and abs(r["height_m"] - 1.0) < 0.02
ul, ll, lr, ur = r["_quad"]
assert ul[0] < ur[0] and ul[1] < ll[1]             # (the far end is on the picture's left on a right wall)
assert PB.wall_rect([0.4, 0.9, 0.6, 0.99], depth) is None      # (the floor before the eye: on no wall)

# its picture, straightened, with what stands before it painted out; a bright one lets its light in
td = Path(tempfile.mkdtemp())
im = Image.new("RGB", (400, 200), (40, 40, 40))
bx = box_of([(-0.1, 6, 0.9), (1.1, 6, 0.9), (-0.1, 6, 2.1), (1.1, 6, 2.1)])
dr = ImageDraw.Draw(im)
dr.rectangle([bx[0] * 400, bx[1] * 200, bx[2] * 400, bx[3] * 200], fill=(240, 240, 250))
ship = [bx[0], (bx[1] + bx[3]) / 2, (bx[0] + bx[2]) / 2, bx[3] + 0.1]
dr.rectangle([ship[0] * 400, ship[1] * 200, ship[2] * 400, ship[3] * 200], fill=(200, 20, 20))
im.save(td / "world_sheet.png")
pieces = [{"id": "s1", "look": "window, white frame", "_drawn": True}, {"id": "p1", "look": "ship"}]
room = {"kind": "room", "name": "room", "size_m": [4.0, 6.0, 2.6]}
wins, gone = PB.drawn_windows(room, pieces, {"s1": bx, "p1": ship, "_window0": bx}, depth, td / "world_sheet.png")
assert gone == {"s1"} and len(wins) == 1 and wins[0]["side"] == "north" and wins[0]["lit"] == 1.0, (wins, gone)
pic = Image.open(wins[0]["picture"])
assert all(c > 200 for c in pic.getpixel((pic.width // 4, pic.height * 3 // 4)))        # (no ship on the pane)
im2 = Image.new("RGB", (400, 200), (20, 20, 30))
im2.save(td / "world_sheet.png")
assert PB.drawn_windows(room, pieces, {"s1": bx}, depth, td / "world_sheet.png")[0][0]["lit"] == 0.0

# the room builds it: a pane of its own picture, laid by where it stands, and its light
plan = {"schema": WP.SCHEMA, "stage_m": [4, 6, 2.6], "parts": [dict(room, at=[0, 0], windows=wins + [dict(wins[0], side="east", at_m=0.5, lit=0.0)])]}
w = WP.build(plan) if hasattr(WP, "build") else None
panes = {k: m for k, m in w["materials"].items() if m.get("preset") == "pane"}
assert len(panes) == 2, list(w["materials"])
north = next(m for k, m in panes.items() if "_north_" in k)
east = next(m for k, m in panes.items() if "_east_" in k)
assert north["u_axis"] == [1.0, 0.0, 0.0] and abs(north["u0"] - (0.5 - 0.6)) < 0.01 and abs(north["top_m"] - 2.1) < 0.02
assert east["u_axis"] == [0.0, -1.0, 0.0] and abs(east["u0"] + (0.5 + 0.6)) < 0.01      # (its left is its far end)
boxes = [e for e in w["structure"] if "_window_" in str(e.get("name")) and e["material"] in panes]
assert len(boxes) == 2 and not any("_bar" in str(e.get("name")) for e in w["structure"])
rects = [l for l in w["lights"] if l["type"] == "rect"]
assert len(rects) == 1 and rects[0]["lumens"] == WP.WINDOW_DAY_LM                         # (the dark one gives none)
r_ = PR.resolve(north)
assert r_["master"] == "pane" and r_["cpd"] == [] and r_["width_m"] == north["width_m"]
print("ok a drawn window is a window in its wall")
