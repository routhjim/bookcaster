"""12-07: a thing lying along a wall has its back to that wall. A study's cabinet on its left wall, a thin slice of
it at the picture's edge, was stood facing the eye, its shelves along the wall and its end out over the armchair
beside it (the user). The turn that faces the room is the first tried at each wall, for a thing whose seen face
lies along the wall and for a flat model thin from front to back.
Run: python tools/tests/test_faces_room_1207.py"""
import math
import sys
from pathlib import Path

import numpy as np
A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "img3d"))
import sheet_fit as SF  # noqa: E402

walls = {"left": -3.0, "right": 3.0, "back": 6.0}
rng = np.random.default_rng(2)
n = 800


def test_the_first_turn_at_each_wall_faces_the_room():
    box = np.array([1.2, 0.6, 1.8])                              # (a bookcase: not flat)
    on = {"back": np.stack([rng.uniform(-1, 1, n), 5.95 + rng.uniform(-.02, .02, n), rng.uniform(0, 2, n)], 1),
          "left": np.stack([-2.95 + rng.uniform(-.02, .02, n), rng.uniform(1, 3, n), rng.uniform(0, 2, n)], 1),
          "right": np.stack([2.95 + rng.uniform(-.02, .02, n), rng.uniform(1, 3, n), rng.uniform(0, 2, n)], 1)}
    for w, pts in on.items():
        yaws, at, deep = SF.yaws_for(box, pts, walls)
        assert at == w and deep is not None and abs(yaws[0] - SF.INTO_ROOM[w]) < 1e-9, (w, yaws)
        f = SF.turned(np.array([[0.0, -1.0, 0.0]]), yaws[0])[0]   # (a model's front is its file's -y)
        want = {"back": (0, -1), "left": (1, 0), "right": (-1, 0)}[w]
        assert abs(f[0] - want[0]) < 1e-6 and abs(f[1] - want[1]) < 1e-6, (w, f)
    flat = np.array([1.0, 0.1, 1.5])                             # (a picture: thin from its front to its back)
    yaws, at, deep = SF.yaws_for(flat, on["left"], walls)
    assert at == "left" and abs(yaws[0] - math.pi / 2) < 1e-9


if __name__ == "__main__":
    test_the_first_turn_at_each_wall_faces_the_room()
    print("ok the first turn at each wall faces the room")
