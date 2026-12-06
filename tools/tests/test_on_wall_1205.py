"""12-05: a thing whose seen face lies flat along a wall is on that wall, whatever its model came out as. A hangar's
window in its back wall was made from its picture as a solid as deep as it was wide; fitted to its outline it stood
12 m into the room, in front of everything. Such a thing is tried square to its wall and pressed as deep as its
face stands off the wall; a thing standing in the room, or seen across its depth, is turned all round as before.
Run: python tools/tests/test_on_wall_1205.py"""
import math
import sys
from pathlib import Path

import numpy as np
A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "img3d"))
import sheet_fit as SF  # noqa: E402

walls = {"left": -3.0, "right": 3.0, "back": 6.0}
rng = np.random.default_rng(1)


def face(x0, x1, y, z0, z1, thick=0.02, n=800):
    return np.stack([rng.uniform(x0, x1, n), y + rng.uniform(-thick, thick, n), rng.uniform(z0, z1, n)], 1)


# a window in the back wall, its model a cube: square to the wall, pressed to a slab
cube = np.array([1.0, 1.0, 0.45])
yaws, at, deep = SF.yaws_for(cube, face(-2, 2, 5.98, 1, 2.8), walls)
assert at == "back" and len(yaws) == 4 and deep is not None and deep <= 0.05, (at, yaws, deep)
for yw in yaws:
    k = SF.pressed(cube, yw, at, deep)
    turned = SF.turned((cube * k)[None], yw)[0]
    assert abs(turned[1]) <= 0.05 + 1e-9 and abs(abs(turned[0]) - 1.0) < 1e-6 and k[2] == 1.0, (yw, k, turned)
# a shallow case against the back wall, its face 0.3 m off it: as deep as that, no thinner
yaws, at, deep = SF.yaws_for(cube, face(-1, 1, 5.7, 0, 2), walls)
assert at == "back" and 0.15 < deep < 0.19, deep                       # (0.3 m off, against its 2 m span)
# a model no deeper than that is left as it came
assert (SF.pressed(np.array([1.0, 0.1, 1.0]), 0.0, "back", deep) == 1.0).all()
# on a side wall: the room's x is the way off it
yaws, at, deep = SF.yaws_for(cube, face(1, 4, 2.99, 0.5, 2.5)[:, [1, 0, 2]], walls)
assert at == "right" and SF.pressed(cube, 0.0, at, deep)[0] < 0.1 and SF.pressed(cube, math.pi / 2, at, deep)[1] < 0.1
# a thing standing out in the room, and one at a wall seen across its depth: all round, as it came
for pts in (face(-1, 1, 2.0, 0, 2), np.concatenate([face(-3, -2.1, 3.0, 0, 2), face(-2.1, -2.08, 4.0, 0, 2, 1.0)])):
    yaws, at, deep = SF.yaws_for(cube, pts, walls)
    assert at is None and deep is None and len(yaws) == SF.YAWS, (at, deep)
# a thin model at a wall: its two faces along it, as before
yaws, at, deep = SF.yaws_for(np.array([1.0, 0.1, 0.8]), face(-1, 1, 5.9, 1, 2), walls)
assert at == "back" and deep is None and len(yaws) == 2
print("ok on a wall")


# who hides whom, told from the drawing's own depth: a model nearer the eye than the drawing's surface inside
# another thing's outline hides that thing; one behind it, or in front of bare wall, hides nothing
class Cam:                                       # (a camera at 0 looking along +y; the picture 0..1 both ways)
    def project(self, q):
        q = np.asarray(q, float)
        return np.stack([0.5 + 0.5 * q[:, 0] / q[:, 1], 0.5 - 0.5 * q[:, 2] / q[:, 1], q[:, 1]], 1)


V, shape = Cam(), (40, 40)
zdraw = np.full(shape, 10.0)                     # (a wall 10 m off ...)
label = np.full(shape, -1)
label[10:30, 4:18] = 0                           # (... a ship before it, left ...)
zdraw[10:30, 4:18] = 6.0
label[22:30, 26:36] = 1                          # (... and a trolley, right and nearer)
zdraw[22:30, 26:36] = 4.0
order = ["ship", "trolley", "window"]


def slab(x0, x1, z0, z1, y, n=20000):
    return np.stack([rng.uniform(x0, x1, n) * y, np.full(n, y), rng.uniform(z0, z1, n) * y], 1)


far = SF.zmap(V, slab(-0.9, 0.9, -0.5, 0.6, 9.9), shape)        # the window on its wall, behind both
near = SF.zmap(V, slab(-0.9, 0.9, -0.5, 0.6, 3.0), shape)       # ... and 3 m from the eye, before both
assert np.isfinite(far).mean() > 0.4 and abs(np.nanmin(far) - 9.9) < 1e-6
assert not SF.hidden(far, zdraw, label).any()
assert SF.hidden(near, zdraw, label).sum() > 200
ship = SF.zmap(V, slab(-0.8, -0.15, -0.45, 0.45, 6.0), shape)   # (the ship's own model on its own outline)
way = SF.in_the_way({"ship": ship, "window": near}, zdraw, label, order)
assert set(way) == {"window"} and way["window"]["ship"] > 0.9 and way["window"]["trolley"] > 0.9, way
assert SF.in_the_way({"ship": ship, "window": far}, zdraw, label, order) == {}
print("ok in the way")

# ... and the set leaves such a thing of the drawing's out (the story's own pieces stay)
sys.path.insert(0, str(A / "sets"))
sys.path.insert(0, str(A / "places"))
sys.path.insert(0, str(A))
sys.path.insert(0, str(A.parent))
import place_build as PB  # noqa: E402
ps = [{"id": "p1", "kind": "ship"}, {"id": "s15", "kind": "work_piece", "_drawn": True, "look": "window"},
      {"id": "s2", "kind": "work_piece", "_drawn": True}]
assert [p["id"] for p in PB.not_in_the_way(ps, {"in_the_way": {"s15": {"p1": 0.9}, "p1": {"s2": 0.6}}})] == ["p1", "s2"]
assert PB.not_in_the_way(ps, None) == ps and PB.fit_scaled({"things": {}, "in_the_way": {"a": {}}}, 0.5)["in_the_way"]
print("ok left out of the set")
