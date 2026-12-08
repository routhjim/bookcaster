"""A flat thing in a corner lies along the wall its seen face is on (img3d/sheet_fit.py yaws_for)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "img3d"))
import sheet_fit as SF  # noqa: E402

WALLS = {"left": -1.6, "right": 1.6, "back": 3.6}
EXT = np.array([1.0, 0.2, 1.7])                       # a locker: thin from its front to its back


def face(x0, x1, y0, y1, n=400):
    r = np.random.default_rng(1)
    return np.stack([r.uniform(x0, x1, n), r.uniform(y0, y1, n), r.uniform(0.0, 1.9, n)], 1)


def test_a_door_in_the_back_wall_beside_the_corner_is_on_the_back_wall():
    pts = face(-1.5, -0.7, 3.5, 3.58)                 # (its middle 0.5 m from the side wall, 0.06 from the back)
    y, wall, _ = SF.yaws_for(EXT, pts, WALLS)
    assert wall == "back"
    pts = face(-1.58, -1.5, 2.4, 3.55)                # a panel on the side wall, up to the corner
    y, wall, _ = SF.yaws_for(EXT, pts, WALLS)
    assert wall == "left"


def test_in_the_corner_the_wall_is_the_one_the_face_lies_along_not_the_nearer():
    pts = face(-1.55, -0.75, 3.2, 3.3)                # its middle 0.45 from the side wall, 0.35 from the back: both
    y, wall, _ = SF.yaws_for(EXT, pts, WALLS)         # near; it runs along the back wall
    assert wall == "back" and any(abs(math.sin(a)) < 1e-6 for a in y)
    pts = face(-1.3, -1.2, 2.4, 3.3)                  # its middle 0.35 from the side wall, 0.75 from the back
    assert SF.yaws_for(EXT, pts, WALLS)[1] == "left"
    pts = face(-1.25, -1.15, 2.9, 3.5)                # 0.4 from each: it runs along the side wall
    assert SF.yaws_for(EXT, pts, WALLS)[1] == "left"


if __name__ == "__main__":
    test_a_door_in_the_back_wall_beside_the_corner_is_on_the_back_wall()
    test_in_the_corner_the_wall_is_the_one_the_face_lies_along_not_the_nearer()
    print("ok")
