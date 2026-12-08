"""12-08: five people of three stories had no figure though their drawings were sound: a knight in plate armour was
answered "unclothed", loose sleeves and a child's low armpit failed the drawing gate's row of pixels, three meshes with
free arms missed the armpit height by a hundredth, and a mesh with one foot stopped the fitting."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets"))
sys.path.insert(0, str(ROOT / "tools" / "assets" / "img3d"))
import cast_char as CC  # noqa: E402
import clothed as CL  # noqa: E402
import mesh_gate as MG  # noqa: E402


def side(free, gap, ok=False):
    return {"free": free, "gap_at_elbow": gap, "pass": ok}


def test_a_mesh_with_free_arms_and_an_armpit_a_little_low_is_a_near_miss():
    sena = {"left_of_picture": side(0.688, 0.076), "right_of_picture": side(0.70, 0.104, True), "pass": False}
    assert CC.near_miss(sena, 0.70)
    web = {"left_of_picture": side(0.692, 0.0), "right_of_picture": side(0.70, 0.076, True), "pass": False}
    low = {"left_of_picture": side(0.592, 0.064), "right_of_picture": side(0.54, 0.044), "pass": False}
    assert not CC.near_miss(web, 0.70) and not CC.near_miss(low, 0.634)
    assert not CC.near_miss(dict(sena, **{"pass": True}), 0.70)          # (a pass is not a miss)
    assert not CC.near_miss(dict(sena, feet=False), 0.70)
    assert not CC.near_miss({"file": "x.glb", "error": "no mesh"}, 0.70)


def test_the_best_drawing_of_a_round_with_no_pass():
    d = lambda f, ap, ang, air: {"file": f, "pass": False,                                    # noqa: E731
                                 "left_of_picture": {"armpit": ap, "angle_deg": ang, "air": air},
                                 "right_of_picture": {"armpit": ap, "angle_deg": ang, "air": air}}
    r = [d("a.png", 0.69, 50, 0.01), d("b.png", 0.68, 50, 0.03), d("c.png", 0.72, 20, 0.2), d("d.png", None, None, None)]
    assert CC.best_miss(r)["file"] == "b.png"                 # (the most air; arms not out, or not found: never)
    assert CC.best_miss(r[2:]) is None and CC.best_miss([{"file": "e.png"}]) is None


def figure(left_foot=True):
    rng = np.random.default_rng(0)
    pts = [np.c_[rng.uniform(-0.15, 0.15, 4000), rng.uniform(0.45, 1.0, 4000)]]        # the trunk and head
    for sg in (-1, 1):
        t = rng.uniform(0, 1, 3000)                                                    # an arm out at 45 degrees
        pts.append(np.c_[sg * (0.17 + 0.3 * t) + rng.normal(0, 0.012, 3000), 0.80 - 0.3 * t + rng.normal(0, 0.012, 3000)])
        if sg > 0 or left_foot:
            pts.append(np.c_[sg * rng.uniform(0.03, 0.13, 2000), rng.uniform(0.0, 0.45, 2000)])   # a leg to the floor
        else:
            pts.append(np.c_[sg * rng.uniform(0.03, 0.13, 2000), rng.uniform(0.12, 0.45, 2000)])  # ... ending at a hem
    return np.vstack(pts)


def test_a_mesh_without_a_foot_does_not_pass():
    whole, one = MG.gate(figure(), 0.70, 0.05, 0.68), MG.gate(figure(False), 0.70, 0.05, 0.68)
    assert whole["feet"] and not one["feet"] and not one["pass"]
    assert whole["pass"]


def test_armour_is_clothing():
    assert "armour" in CL.QUESTION and CL.VERSION == 2


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
