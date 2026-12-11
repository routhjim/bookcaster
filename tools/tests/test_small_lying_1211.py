"""A small body lying (the manger's newborn) is framed by its own length from well above, whatever holds it (12-11:
a close stood the lens at the manger's edge, half the baby hidden by its side, and the key drew an empty trough)."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import framing  # noqa: E402


def lying(L):
    return {"feet_z": 0.77 - L, "head_top_z": 0.77, "eye_z": 0.74, "chin_z": 0.77 - 0.13 * L, "waist_z": 0.55,
            "eye_xy": [-0.67, 2.35], "chest_xy": [-0.46, 2.35], "pelvis_xy": [-0.46, 2.35], "facing": [0.0, -1.0],
            "head_fwd_xy": [0.0, -1.0], "height_m": L, "lying": {"axis": [-1.0, 0.0], "length_m": L}}


def el_of(c):
    d = [c["position"][i] - c["target"][i] for i in range(3)]
    return math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))


def test_a_newborns_medium_is_from_above_and_as_long_as_it():
    c = framing.shot(lying(0.55), "medium", 50)
    assert el_of(c) >= framing.LIE_CLOSE_EL_DEG - 0.5
    assert c["frame_h_m"] <= framing.SMALL_LYING_FRAME_K * 0.55 + 1e-6
    assert c["position"][2] - c["target"][2] <= framing.LIE_CLOSE_UP_M + 1e-3     # (under a room's ceiling)


def test_a_grown_body_lying_is_framed_as_before():
    c = framing.shot(lying(1.75), "medium", 50)
    assert abs(el_of(c) - framing.LIE_EL_DEG) < 0.5 and c["frame_h_m"] == framing.LIE_FRAME_H_M["medium"]
