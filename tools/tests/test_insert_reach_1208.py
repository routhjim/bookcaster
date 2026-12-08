"""12-08: three empty shots of a forge stood 2.6 and 4 m from the middle of a building ten metres long: each key was
its wall. An empty shot's camera stands clear of the side of the thing it is on, far enough to hold most of it."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
import from_plan as FP  # noqa: E402


def test_a_small_thing_keeps_its_framing_distance():
    stool = {"name": "stool", "kind": "fixture", "center": [0, 0, 0.3], "half": [0.2, 0.2, 0.3]}
    for kind, d in FP.INSERT_DIST.items():
        assert FP.insert_reach(stool, [0.0, -1.0], d, d, kind) == d
    assert FP.insert_reach(None, [0.0, -1.0], 2.6, 2.6, "medium") == 2.6


def test_a_great_thing_is_seen_from_clear_of_its_side():
    forge = {"name": "landmark", "kind": "fixture", "center": [-1.0, 7.7, 1.8], "half": [5.0, 3.0, 1.8]}
    r = FP.insert_reach(forge, [0.0, -1.0], 2.6, 2.6, "medium")
    assert r >= 3.0 + 0.6 * 5.0 / (18 / 50) - 1e-6                    # (its side, and most of its breadth in view)
    assert FP.insert_reach(forge, [0.0, -1.0], 2.6 * 0.75, 2.6, "medium") < r      # (a nearer try is nearer)
    cam = FP.insert_camera({"kind": "quiet", "framing": "full", "action": "the forge at dusk"}, [forge],
                           {"the forge": "landmark"}, [30.0, 30.0, 6.0], "s1", "q", walls=False)
    p = cam["position"]
    assert not (abs(p[0] + 1.0) < 5.0 + FP.INSERT_CLEAR_M and abs(p[1] - 7.7) < 3.0 + FP.INSERT_CLEAR_M)
    assert math.hypot(p[0] + 1.0, p[1] - 7.7) > 4.0


def test_a_person_seated_on_a_stool_does_not_stand_inside_it():
    import preflight as PF
    stool = [{"name": "stool", "kind": "fixture", "center": [1.0, 1.0, 0.3], "half": [0.2, 0.2, 0.3]}]
    spec = lambda pose: {"id": "g1", "characters": {"e": {"position": [1.0, 1.0, 0.0], "body_pose": {"pose": pose}}}}  # noqa: E731
    assert not PF.spec_why(spec("seated"), stool, set()) and not PF.spec_why(spec("sitting"), stool, set())
    assert PF.spec_why(spec("stand_relaxed"), stool, set()) == ["g1: e stands inside stool"]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
