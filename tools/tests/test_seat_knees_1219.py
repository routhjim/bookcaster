"""12-19: a sitter's shins through their own seat. On a ship's bench 0.44 m deep a man turned 30 degrees toward whom
he faced (seating.turn_for) had one knee 4 cm short of the bench's front edge: the shin under it hung down through
the bench in 13 of the place's 57 shots, and the seat check, which looked at the hips alone, called him seated. The
check now sees a knee that is not past the front edge and brings the hips forward by what it lacks."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A / "scenes"), str(A)]

import seating  # noqa: E402

FIT = {"hip_half_m": 0.2, "hip_back_m": 0.16}


def _bench(depth=0.442, half_x=0.749):
    """an open bench, its front toward -y of its own frame, standing square at the origin"""
    return {"name": "bench", "pos": [0.0, 0.0], "rot": 0.0, "front": [0.0, -1.0],
            "box": {"front_y_m": round(0.136 - depth, 3), "back_y_m": 0.136, "seat_z_m": 0.5,
                    "inner_x_m": [-half_x, half_x], "places": [-0.374, 0.374]}}


def _sitter(hip_y, knee_y, hip_x=-0.374, feet=0.0):
    """the joints the engine measures (set frame = seat frame here): hips, then each knee [x, y]"""
    return {"joints": {"thigh_l": [hip_x - 0.09, hip_y, 0.576], "thigh_r": [hip_x + 0.09, hip_y, 0.576],
                       "calf_l": [hip_x + knee_y[0][0], knee_y[0][1], 0.531],
                       "calf_r": [hip_x + knee_y[1][0], knee_y[1][1], 0.531]},
            "feet_above_floor_m": feet}


def test_the_measured_case_is_no_longer_called_seated():
    # the deck's man as the engine measured him: hips -0.039, knees at -0.266 and -0.364, the front edge -0.306
    got = seating.check(_sitter(-0.039, [(0.257, -0.266), (0.088, -0.364)]), _bench(), FIT, -0.374)
    assert not got["ok"] and any("knee" in w and "front edge" in w for w in got["why"]), got
    # the hips come forward (-y) by what the knee lacks to stand KNEE_CLEAR_M past the edge: 0.10 m
    assert abs(got["error_m"][1] - (-0.306 - seating.KNEE_CLEAR_M - -0.266)) < 0.002, got
    assert got["error_m"][1] < -0.09


def test_moved_by_the_error_the_sitter_is_seated_and_is_not_pulled_back():
    b = _bench()
    got = seating.check(_sitter(-0.039, [(0.257, -0.266), (0.088, -0.364)]), b, FIT, -0.374)
    dy = got["error_m"][1]
    after = seating.check(_sitter(-0.039 + dy, [(0.257, -0.266 + dy), (0.088, -0.364 + dy)]), b, FIT, -0.374)
    assert after["ok"], after
    # (a later nudge for another fault adds error_m again: it must not carry the hips back against the back)
    assert after["error_m"][1] <= 0.001, after


def test_knees_well_past_the_edge_change_nothing():
    # square on a shallow chair seat: hips against the back, both knees 0.15 m past the front edge
    b = _bench(depth=0.40)
    hy = seating.hip_y(b["box"], FIT)
    got = seating.check(_sitter(hy, [(-0.1, b["box"]["front_y_m"] - 0.15), (0.1, b["box"]["front_y_m"] - 0.15)],
                                hip_x=0.0), b, FIT, 0.0)
    assert got["ok"] and abs(got["error_m"][1]) < 0.002, got


def test_a_knee_beside_the_seat_is_not_over_it():
    # a stool narrower than the knees' spread: a knee outside its width hangs beside it, whatever its depth
    b = _bench(depth=0.278, half_x=0.136)
    hy = seating.hip_y(b["box"], FIT)
    got = seating.check(_sitter(hy, [(-0.30, 0.0), (0.30, 0.0)], hip_x=0.0), b, {"hip_half_m": 0.1, "hip_back_m": 0.16}, 0.0)
    assert not any("knee" in w for w in got["why"]), got


def test_the_hips_never_leave_the_seat_for_a_knee():
    # the knee lacks 0.14 m, the hips have 0.10 m of seat before its front edge: forward to their own limit only,
    # and the fault is still said
    b = _bench(depth=0.40)                      # front edge -0.264; the hips may come to -0.144
    got = seating.check(_sitter(-0.039, [(0.1, -0.18), (0.2, -0.38)]), b, FIT, -0.374)
    lim = b["box"]["front_y_m"] + seating.HIP_FRONT_M
    assert not got["ok"] and got["error_m"][1] < -0.05, got
    assert -0.039 + got["error_m"][1] >= lim - 0.001, (got, lim)


def test_a_seat_far_deeper_than_a_thigh_moves_nobody():
    # the cabin's bench, its seat box 1.3 m "deep" (measured along its length): a knee 0.7 m short of the "front"
    # edge is said, and the sitter is not marched down the bench for it
    b = {"name": "bench", "pos": [0.0, 0.0], "rot": 0.0, "front": [0.0, -1.0],
         "box": {"front_y_m": -0.649, "back_y_m": 0.649, "seat_z_m": 0.607, "inner_x_m": [-0.207, 0.103]}}
    m = {"joints": {"thigh_l": [-0.05, 0.539, 0.707], "thigh_r": [0.12, 0.539, 0.707],
                    "calf_l": [0.284, 0.186, 0.647], "calf_r": [0.047, 0.049, 0.647]}, "feet_above_floor_m": 0.0}
    got = seating.check(m, b, FIT, 0.036)
    assert any("knee" in w for w in got["why"]), got
    assert got["error_m"][1] > -0.06, got       # (toward the hips' own place only, as before this check)
