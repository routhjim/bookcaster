"""The drawing's eye: how far it is turned from square to the room is found from the room's own walls."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "img3d"))
import concept_depth as CD  # noqa: E402


def room(turn_deg, seed=1, n=6000):
    """Points at standing height of a room 5 m by 7 seen by an eye turned by turn_deg: its back and side walls and
    the faces of a bookcase and a desk, as x right / y forward of the eye."""
    r = np.random.default_rng(seed)
    segs = [((-2.5, 7.0), (2.5, 7.0)), ((-2.5, 1.0), (-2.5, 7.0)), ((2.5, 2.0), (2.5, 7.0)),
            ((-1.5, 6.6), (0.0, 6.6)), ((0.5, 3.0), (2.0, 3.0)), ((0.5, 3.0), (0.5, 3.8))]
    out = []
    for (x0, y0), (x1, y1) in segs:
        t = r.uniform(0, 1, n // len(segs))
        out.append(np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t], 1) + r.normal(0, 0.02, (len(t), 2)))
    p = np.concatenate(out)
    a = math.radians(turn_deg)                       # the room's own frame turned by a, as the eye sees it
    return np.stack([p[:, 0] * math.cos(a) - p[:, 1] * math.sin(a), p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)], 1)


def test_the_eyes_turn_is_found_from_the_rooms_own_walls():
    for turn in (-25.0, -11.0, 8.0, 30.0):
        assert abs(CD.room_yaw(room(turn)) - turn) <= 1.0, turn
    assert CD.room_yaw(room(0.0)) == 0.0 and CD.room_yaw(room(1.0)) == 0.0           # (square on: no turn)
    blob = np.random.default_rng(3).normal(0, 1.5, (5000, 2))
    assert CD.room_yaw(blob) == 0.0 and CD.room_yaw(room(11.0)[:100]) == 0.0         # (no walls to tell by; too few)


def test_the_frame_turned_by_it_has_the_walls_along_its_axes():
    turn = -11.0
    r, f, u = CD.yawed((np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])), turn)
    p = room(turn)
    q = np.stack([p[:, 0] * r[0] + p[:, 1] * r[1], p[:, 0] * f[0] + p[:, 1] * f[1]], 1)
    back = q[(q[:, 1] > 6.8) & (np.abs(q[:, 0]) < 2.3)]
    assert len(back) > 500 and float(np.ptp(back[:, 1])) < 0.2          # (the back wall: one distance from the eye)
    assert abs(CD.wall_yaw(np.concatenate([q, np.ones((len(q), 1))], 1))) < 1.5      # (and no turn is left over)
    assert abs(float(r @ f)) < 1e-9 and abs(float(np.linalg.norm(r)) - 1) < 1e-9 and (u == np.array([0, 0, 1.0])).all()


if __name__ == "__main__":
    test_the_eyes_turn_is_found_from_the_rooms_own_walls()
    test_the_frame_turned_by_it_has_the_walls_along_its_axes()
    print("ok")
