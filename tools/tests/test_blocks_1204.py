"""12-04: a drawn room's things placed by one point each (the floor under their box's bottom): a fireplace whose
foot the desk hid stood in the middle of the room. Each is a block of its size, fitted so the drawing's camera sees
it as its box in the drawing; the better of the fit and the measure is kept, and the set's blocks are scored and
drawn over the drawing. Run: python tools/tests/test_blocks_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "", "places", "scenes"):
    sys.path.insert(0, str(A / sub))
import blocks as BK  # noqa: E402
import place_build as PB  # noqa: E402

cam = BK.camera({"eye": [0.3, -2.8, 1.4], "hfov_deg": 65})
for xy, size, f in (([0.1, 1.4], [1.5, 0.8, 0.76], (0, -1)), ([-1.6, 3.0], [1.2, 0.4, 2.0], (0, -1))):
    b = BK.seen_box(cam, xy, size, f)
    g = BK.fit(cam, b, size, f)
    assert abs(g[0] - xy[0]) < 0.02 and abs(g[1] - xy[1]) < 0.02, (xy, g)
# its foot hidden (the bottom 40% of its box behind a desk): placed by its width, where it stands
fb = BK.seen_box(cam, [0.0, 3.0], [2.1, 0.6, 1.6])
hid = [fb[0], fb[1], fb[2], fb[1] + 0.6 * (fb[3] - fb[1])]
g = BK.fit(cam, hid, [2.1, 0.6, 1.6])
assert abs(g[1] - 3.0) < 0.05, g
# in the build: a piece measured into the middle of the room is moved to where its block is seen as its box
depth = {"eye": [0.3, -2.8, 1.4], "hfov_deg": 65, "boxes": {"w1": hid}}
pc = PB.blocked([{"id": "w1", "kind": "work_piece", "at_xy": [0.0, 0.8], "_seen_size_m": [2.1, 0.6, 1.6]},
                 {"id": "p9", "kind": "rug", "at_xy": [0, 0]}], depth)
assert abs(pc[0]["at_xy"][1] - 3.0) < 0.05 and pc[0]["_block_iou"] >= 0.55, pc[0]   # (its box 40% hidden)
assert pc[1]["at_xy"] == [0, 0]                                   # (no box: as it was)
# the laid set scored against the drawing
rep = PB.blocks_seen({"pieces": [{"id": "w1", "name": "fireplace", "position": [0.0, 3.0], "size_m": [2.1, 0.6, 1.6],
                                  "facing": [0, -1]}]}, {"_sheet_boxes": {"w1": fb}, "_sheet_cam": depth})
assert rep["w1"]["iou"] > 0.99
print("ok")
# a raised thing (a lamp on a desk) is seen from the height it stands at, not from the floor
lo = BK.seen_box(cam, [0.0, 1.0], [0.2, 0.2, 0.5])
hi = BK.seen_box(cam, [0.0, 1.0], [0.2, 0.2, 0.5], z0=0.76)
assert hi[3] < lo[3] and abs((hi[3] - hi[1]) - (lo[3] - lo[1])) < 0.02
print("ok raised")
# the drawing's exact camera (the depth measure's): a picture point to the floor and back lands where it was
import numpy as np  # noqa: E402
sys.path.insert(0, str(A / "img3d"))
import concept_depth as CD  # noqa: E402
n = np.array([0.0, -0.96, -0.28]); n /= np.linalg.norm(n)            # (the floor's up, the camera tilted down)
d = 1.45
axes = CD.frame(n, d)
intr = np.array([[0.78, 0, 0.52], [0, 1.37, 0.47], [0, 0, 1]])
cx_, cy_, k_ = 0.3, 3.1, 0.85
ecam = BK.camera({"eye": [0, 0, 1.4], "camera": {"intr": [0.78, 1.37, 0.52, 0.47], "axes": [list(a) for a in axes],
                                                 "d": d, "cx": cx_, "cy": cy_, "scale": k_}})
for uv in ((0.3, 0.8), (0.7, 0.9), (0.5, 0.6)):
    p = CD.on_floor(CD.ray(intr, *uv), n, d)
    rq = CD.to_room(p[None], axes, d)[0]
    sxy = [(rq[0] - cx_) * k_, (rq[1] - cy_) * k_, rq[2] * k_]
    back = BK.project(ecam, sxy)
    assert abs(back[0] - uv[0]) < 1e-3 and abs(back[1] - uv[1]) < 1e-3, (uv, back)
print("ok exact camera")
for xy, size in (([0.2, 1.2], [1.5, 0.8, 0.76]), ([-1.5, 2.6], [1.2, 0.4, 2.0])):
    b = BK.seen_box(ecam, xy, size)
    g = BK.fit(ecam, b, size)
    assert g and abs(g[0] - xy[0]) < 0.05 and abs(g[1] - xy[1]) < 0.08, (xy, g, b)
print("ok exact fit")
# the set is scored through the drawing's exact camera, not a level one
dep2 = {"room_m": [5, 4, 3], "eye": [0, -2, 1.4], "hfov_deg": 65, "boxes": {"q0": [0.4, 0.4, 0.6, 0.8]},
        "camera": ecam_d if "ecam_d" in dir() else {"intr": [0.78, 1.37, 0.52, 0.47], "axes": [list(a) for a in axes],
                                                     "d": d, "cx": cx_, "cy": cy_, "scale": k_},
        "things": {f"spec:q{i}": {"xy": [0, 0], "size_m": [1, 1, 1]} for i in range(3)}}
ww_ = PB.with_world({"pieces": [], "period_words": ""},
                    {"stage_m": [5, 4, 3], "spots": {}, "parts": [{"kind": "room", "name": "s", "at": [0, 0, 0],
                                                                   "size_m": [5, 4, 3]}]}, depth=dep2)
assert BK.camera(ww_["_sheet_cam"]).get("exact"), ww_["_sheet_cam"]
print("ok scored exact")
# a picture's point back to the room at a height: the exact and the level camera
for cm in (ecam, cam):
    for p in ([0.3, 1.5, 0.76], [-0.8, 2.6, 1.3]):
        uv = BK.project(cm, p)
        back = BK.unproject(cm, uv[0], uv[1], p[2])
        assert abs(back[0] - p[0]) < 1e-2 and abs(back[1] - p[1]) < 1e-2, (p, back)
print("ok unproject")
# a small thing on another stands where the drawing shows its foot, at its height
clk = BK.seen_box(cam, [0.6, 3.0], [0.3, 0.1, 0.3], z0=1.3)
pcs = PB.blocked([{"id": "p3", "kind": "clock", "at_xy": [0.0, 3.0], "at_z": 1.3}],
                 {"eye": [0.3, -2.8, 1.4], "hfov_deg": 65, "boxes": {"p3": clk}})
assert abs(pcs[0]["at_xy"][0] - 0.6) < 0.1 and abs(pcs[0]["at_xy"][1] - 2.95) < 0.15, pcs[0]
print("ok small things")
# a small thing with no height of its own stands on the piece whose box holds its foot (the clock on the fireplace)
fpb = BK.seen_box(cam, [0.0, 3.0], [2.1, 0.6, 1.6])
ckb = BK.seen_box(cam, [0.2, 3.0], [0.3, 0.1, 0.3], z0=1.6)
pcs2 = PB.blocked([{"id": "w1", "kind": "work_piece", "at_xy": [0.0, 3.0], "_seen_size_m": [2.1, 0.6, 1.6]},
                   {"id": "p3", "kind": "clock", "at_xy": [0.0, 0.0]}],
                  {"eye": [0.3, -2.8, 1.4], "hfov_deg": 65, "room_m": [5, 7, 3], "boxes": {"w1": fpb, "p3": ckb}})
ck_ = pcs2[1]
assert abs(ck_["at_z"] - 1.6) < 1e-6 and abs(ck_["at_xy"][1] - 2.95) < 0.2 and abs(ck_["at_xy"][0] - 0.2) < 0.1, ck_
print("ok host top")
# a thing the spec hangs, the drawing showing it on a piece, stands on that piece
pcs3 = PB.blocked([{"id": "w1", "kind": "work_piece", "at_xy": [0.0, 3.0], "_seen_size_m": [2.1, 0.6, 1.6]},
                   {"id": "p3", "kind": "clock", "at_xy": [1.2, 3.2], "hangs_m": 1.2}],
                  {"eye": [0.3, -2.8, 1.4], "hfov_deg": 65, "room_m": [5, 7, 3], "boxes": {"w1": fpb, "p3": ckb}})
assert "hangs_m" not in pcs3[1] and abs(pcs3[1]["at_z"] - 1.6) < 1e-6, pcs3[1]
print("ok hung on host")
# a room's fill light in its drawing's colour: a grey drawing near daylight, a warm one a lamp's
from PIL import Image as _I
import tempfile as _t, os as _o
_d = _t.mkdtemp()
_I.new("RGB", (64, 36), (90, 90, 92)).save(_o.path.join(_d, "g.png")); _I.new("RGB", (64, 36), (120, 80, 40)).save(_o.path.join(_d, "w.png"))
assert PB.sheet_kelvin(_o.path.join(_d, "g.png")) > 6000 and PB.sheet_kelvin(_o.path.join(_d, "w.png")) == 2700 and PB.sheet_kelvin("/no.png") is None
print("ok kelvin")
