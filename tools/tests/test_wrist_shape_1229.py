"""The wrist by the arm's own shape (statue_hands.wrist_by_shape): cloth the colour of skin is no hand (Peter's brown
wool sleeve, 12-29: the wrist was found 10 cm short in the sleeve and the arm stretched a quarter longer)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "img3d"))
import statue_hands as SH  # noqa: E402


def arm(cuff_end=0.52, tip=0.70, n=40000, seed=0):
    """A spread arm along +x from the shoulder at the origin: a wide sleeve to `cuff_end`, a narrow wrist, a palm."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.13, tip, n)
    r = np.where(x < cuff_end, 0.085, np.where(x < cuff_end + 0.03, 0.03, 0.05))
    r = np.where(x > tip - 0.05, 0.03, r)                       # (the fingers taper)
    a = rng.uniform(0, 2 * np.pi, n)
    return np.c_[x, r * np.cos(a), r * np.sin(a)]


def test_wrist_is_the_narrow_section_past_the_cuff():
    got = SH.wrist_by_shape(arm(), np.zeros(3), 0.19)
    assert got["by"] == "narrowest section"
    assert 0.51 <= got["wrist_m"] <= 0.56, got["wrist_m"]
    assert abs(got["tip_m"] - 0.70) < 0.02


def test_a_wrist_in_the_sleeve_is_not_believed_and_a_right_one_is():
    P, S = arm(), np.zeros(3)
    got = SH.wrist_by_shape(P, S, 0.19)
    assert got["read"]
    assert not SH.wrist_believed(np.array([0.40, 0.0, 0.0]), got, S, 0.19)      # 30 cm of 'hand': the sleeve
    assert not SH.wrist_believed(np.array([0.45, 0.0, 0.0]), got, S, 0.19)      # 8 cm off the wrist the shape shows
    assert SH.wrist_believed(np.array([0.53, 0.0, 0.0]), got, S, 0.19)
    w, by = SH.wrist_of(np.array([0.40, 0.0, 0.0]), got, S, 0.19)
    assert by == "shape" and 0.51 <= w[0] <= 0.56
    w, by = SH.wrist_of(np.array([0.53, 0.0, 0.0]), got, S, 0.19)
    assert by == "colour" and w[0] == 0.53


def test_an_arm_that_only_tapers_shows_no_wrist():
    """A bare arm narrowing all the way to the hand: narrowest at the window's end is no wrist read; a colour wrist
    with a hand's length beyond it stands, one far short of that gives way to one hand short of the tip."""
    rng = np.random.default_rng(2)
    x = rng.uniform(0.13, 0.70, 40000)
    r = 0.06 - 0.05 * (x - 0.13) / 0.57
    a = rng.uniform(0, 2 * np.pi, 40000)
    P, S = np.c_[x, r * np.cos(a), r * np.sin(a)], np.zeros(3)
    got = SH.wrist_by_shape(P, S, 0.19)
    assert not got["read"]
    assert SH.wrist_of(np.array([0.50, 0, 0]), got, S, 0.19)[1] == "colour"
    w, by = SH.wrist_of(np.array([0.36, 0, 0]), got, S, 0.19)
    assert by == "one hand short of the tip" and abs(w[0] - (got["tip_m"] - 0.19)) < 1e-6


def test_the_arm_may_hang_at_any_angle():
    c, s_ = np.cos(np.radians(40)), np.sin(np.radians(40))
    P = arm() @ np.array([[c, 0, -s_], [0, 1, 0], [s_, 0, c]])                  # 40 degrees below level
    got = SH.wrist_by_shape(P, np.zeros(3), 0.19)
    assert 0.51 <= got["wrist_m"] <= 0.56, got["wrist_m"]


def test_no_arm_no_answer_and_then_the_other_wrist_stands():
    assert SH.wrist_by_shape(np.zeros((5, 3)), np.zeros(3), 0.19) is None
    assert SH.wrist_believed(np.array([0.4, 0, 0]), None, np.zeros(3), 0.19)


def test_a_sleeve_with_no_narrow_place_is_one_hand_short_of_the_tip():
    rng = np.random.default_rng(1)
    P = np.c_[rng.uniform(0.13, 0.70, 30), np.zeros(30), np.zeros(30)]          # too few points per section
    got = SH.wrist_by_shape(P, np.zeros(3), 0.19)
    assert got["by"] == "one hand short of the tip" and not got["read"]
