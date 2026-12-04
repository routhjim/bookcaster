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
