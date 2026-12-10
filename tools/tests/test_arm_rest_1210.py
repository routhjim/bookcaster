"""Arms at rest as people stand: upper arm down and out, forearm back in, the elbow past the shoulder line (the
user, 12-10); a woman in a long skirt with her hands joined in front."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "scenes" / "ue"))
import pose as P  # noqa: E402


def _skel():
    pos, par = {"pelvis": [0, 0, 95], "spine_05": [0, 0, 140]}, {"pelvis": None, "spine_05": "pelvis"}
    for side, sx in (("l", 1), ("r", -1)):
        pos.update({f"upperarm_{side}": [sx * 15.4, 0, 143.5], f"lowerarm_{side}": [sx * 15.4, 0, 114.6],
                    f"hand_{side}": [sx * 15.4, 0, 87.6], f"middle_01_{side}": [sx * 15.4, 0, 80.0]})
        par.update({f"upperarm_{side}": "spine_05", f"lowerarm_{side}": f"upperarm_{side}",
                    f"hand_{side}": f"lowerarm_{side}", f"middle_01_{side}": f"hand_{side}"})
    return P.Skel.from_joints(pos, par)


def test_the_elbow_stands_out_past_the_shoulder_and_the_forearm_comes_back_in():
    s = _skel()
    for side, sx in (("l", 1), ("r", -1)):
        P._arm_rest(s, side, 10.0)
        sh, el, hd = s.pos[f"upperarm_{side}"], s.pos[f"lowerarm_{side}"], s.pos[f"hand_{side}"]
        assert sx * (el[0] - sh[0]) >= 9.0                        # elbow out past the shoulder joint
        assert sx * (hd[0] - el[0]) < -3.0                        # forearm back in
        assert el[2] < sh[2] and hd[2] < el[2]                    # both down
        assert hd[1] > sh[1]                                      # hand a little forward


def test_hands_joined_in_front_with_the_elbows_out():
    s = _skel()
    P._hands_front(s, 8.0)
    hl, hr = s.pos["hand_l"], s.pos["hand_r"]
    assert abs(hl[0]) < 8 and abs(hr[0]) < 8 and hl[1] > 8 and hr[1] > 8
    for side, sx in (("l", 1), ("r", -1)):
        assert sx * (s.pos[f"lowerarm_{side}"][0] - s.pos[f"upperarm_{side}"][0]) > 0   # elbows out, not in
