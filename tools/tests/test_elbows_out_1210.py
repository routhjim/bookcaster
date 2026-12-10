"""Elbows held at least as far apart as the figure's outer shoulders (the user, 12-10)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "scenes"))
import scene as S  # noqa: E402

HOLMES = {"outer_half_m": 0.222, "joint_half_m": 0.154, "upperarm_m": 0.289}


def test_the_angle_puts_the_elbow_past_the_shoulder_line():
    import math
    d = S.elbows_out_deg(HOLMES)
    assert 0.154 + 0.289 * math.sin(math.radians(d)) >= 0.222 + S.ELBOW_PAST_M - 1e-6


def test_a_wider_shoulder_asks_more_and_no_measure_asks_nothing():
    assert S.elbows_out_deg(dict(HOLMES, outer_half_m=0.26)) > S.elbows_out_deg(HOLMES)
    assert S.elbows_out_deg(None) == 0.0 and S.elbows_out_deg({}) == 0.0


def test_the_steps_take_the_larger_of_the_floor_and_the_elbows():
    wide = dict(HOLMES, outer_half_m=0.30)
    out = S.relaxed_steps([["rot", "upperarm_l", [0, 1, 0], -4], ["rot", "upperarm_r", [0, 1, 0], 4]], wide)
    assert abs(out[1][3]) == max(S.ARM_OUT_LEAST_DEG, S.elbows_out_deg(wide)) and out[0][3] < 0
