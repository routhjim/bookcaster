"""Postures on the bare ground (12-29).

The plan had a man lame from birth lying at the temple gate in every shot until he was raised. The stager could seat
people on seats and lay them in beds only: with neither there he was stood up, silently, and the healing had
nothing to show. Someone the plan has sitting, lying, kneeling or crouching where there is no seat or bed now takes
that posture on the ground (ue/pose.py GROUND_POSES, scenes/from_plan.py ground_pose).
"""
import math
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
sys.path[:0] = [str(T), str(T.parent / "assets" / "scenes" / "ue"), str(T.parent / "assets" / "scenes")]
import pose as PO  # noqa: E402
import from_plan as FP  # noqa: E402
import speakers as SP  # noqa: E402
from test_work_pose_1117 import humanoid  # noqa: E402


def posed(name, **params):
    P, par = humanoid()
    s = PO.Skel.from_joints(P, par)
    PO.pose_skel(s, name, params)
    return s, P


def hip(s):
    return (s.pos["thigh_l"][2] + s.pos["thigh_r"][2]) / 2


def test_every_ground_pose_is_a_pose_and_keeps_its_bones_over_the_ground():
    for name in PO.GROUND_POSES:
        assert name in PO.POSES
        s, P = posed(name)
        low = min((v[2], b) for b, v in s.pos.items() if b != "root")
        assert low[0] >= 2.0, (name, low)
        for a, b in (("thigh_l", "calf_l"), ("calf_l", "foot_l"), ("upperarm_r", "lowerarm_r"), ("spine_01", "spine_05")):
            assert abs(math.dist(s.pos[a], s.pos[b]) - math.dist(P[a], P[b])) < 0.2, (name, a)     # no bone stretched


def test_sitting_on_the_ground():
    s, P = posed("sit_ground")
    assert abs(hip(s) - PO.GROUND_HIP_CM) < 0.5
    for side in ("l", "r"):
        assert s.pos[f"foot_{side}"][1] > s.pos[f"thigh_{side}"][1] + 45          # the legs out ahead
        assert s.pos[f"foot_{side}"][2] < 12 and s.pos[f"calf_{side}"][2] > hip(s) + 5    # heels down, knees up
        assert math.dist(s.pos[f"hand_{side}"], s.pos[f"calf_{side}"]) < 30       # the hands on the legs
    assert s.pos["calf_l"][2] > s.pos["calf_r"][2] + 5                            # one knee higher than the other
    assert 60 < s.pos["head"][2] < 90 and abs(s.pos["head"][1]) < 15              # the trunk upright over the hips


def test_lying_on_the_ground():
    s, P = posed("lie_ground")
    assert abs(hip(s) - PO.GROUND_HIP_CM) < 0.5
    assert s.pos["head"][2] < 25 and s.pos["foot_l"][2] < 25                      # flat
    assert s.pos["head"][1] < -50 and s.pos["foot_l"][1] > 70                     # head behind, feet ahead
    up, _ = posed("lie_ground", lie="propped")
    assert up.pos["head"][2] > s.pos["head"][2] + 15                              # propped: the chest raised


def test_kneeling():
    s, P = posed("kneel")
    for side in ("l", "r"):
        assert abs(s.pos[f"calf_{side}"][2] - PO.GROUND_KNEE_CM) < 1.0            # the knees on the ground
        assert s.pos[f"foot_{side}"][1] < s.pos[f"calf_{side}"][1] - 30           # the shins back along it
        assert s.pos[f"foot_{side}"][2] < 12
    assert 40 < hip(s) < 60 and s.pos["head"][2] > 100                           # upright on the knees


def test_crouching_keeps_the_feet_and_the_balance():
    s, P = posed("crouch")
    for side in ("l", "r"):
        assert math.dist(s.pos[f"foot_{side}"], P[f"foot_{side}"]) < 0.5          # the feet where they stood
        assert s.pos[f"calf_{side}"][1] > 15                                      # the knees forward
    assert hip(s) < 45 and s.pos["head"][2] < 110
    assert PO.balance_margin(s.pos)[0] > 0                                        # the weight over the feet


def test_who_takes_a_ground_posture():
    g = FP.ground_pose
    assert g({"pose": "lying"}) == "lie_ground" and g({"pose": "kneeling"}) == "kneel"
    assert g({"pose": "crouching"}) == "crouch"
    assert g({"pose": "lying", "bed": "bed"}) is None                             # in a bed: the bed's stance
    assert g({"pose": "sitting", "seat": "chair"}) is None                        # on a seat: the seat's stance
    assert g({"pose": "sitting", "seat": None}) is None                           # (no seat indoors: stood, as before)
    assert g({"pose": "sitting", "seat": None, "ground": True}) == "sit_ground"
    assert g({"pose": "standing"}) is None and g({}) is None


def test_the_lie_record_of_someone_on_the_ground():
    r = FP.lie_on_ground([2.0, 1.0], [0.0, 2.0], 1.8)
    assert r["bed"] is None and r["top_z_m"] == 0.0
    assert r["head_xy"][0] == 2.0 and r["head_xy"][1] < 1.0 < r["foot_xy"][1]     # feet toward the facing
    assert 1.5 < math.dist(r["head_xy"], r["foot_xy"]) < 1.8                      # about the figure's length


def test_a_lying_body_lies_across_and_clear_of_those_standing_by():
    ax = FP.lie_axis([0.0, 0.0], [0.0, -1.0], [[0.0, -1.2]])
    assert abs(ax[1]) < 1e-3 and abs(abs(ax[0]) - 1.0) < 1e-3                     # across before the one they face
    # two men a step off, either side of the middle: the way across that keeps the body's line off both
    oth = [[1.0, -0.55], [-0.9, -0.55]]
    ax = FP.lie_axis([0.0, 0.0], [0.0, -1.0], oth)
    r = FP.lie_on_ground([0.0, 0.0], ax)
    a, b = r["head_xy"], r["foot_xy"]
    for o in oth:
        u = max(0.0, min(1.0, ((o[0] - a[0]) * (b[0] - a[0]) + (o[1] - a[1]) * (b[1] - a[1])) / math.dist(a, b) ** 2))
        assert math.dist(o, [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]) >= 0.5, (ax, o)


def test_those_by_someone_on_the_ground_look_down_at_them():
    eye = lambda pose: SP.eye_guess_m({"body_pose": {"pose": pose}})      # noqa: E731
    assert eye("lie_ground") < eye("sit_ground") < eye("crouch") < eye("seated") < eye("kneel") < eye("stand_relaxed")
    spec = {"characters": {"a": {"position": [0, 0], "facing": [0, 1], "body_pose": {"pose": "stand_relaxed", "params": {}}},
                           "c": {"position": [0, 1.2], "facing": [1, 0], "look": False,
                                 "body_pose": {"pose": "lie_ground", "params": {}}}}}
    SP.look_at(spec, "c")
    a = spec["characters"]["a"]
    assert a["_look"]["pitch"] < -30                                              # down at the one on the ground
    assert "_look" not in spec["characters"]["c"]                                 # (and the lying head is left be)


def test_lying_yet_turned_to_someone_is_propped_up():
    names = {"Peter": "a", "John": "b", "Lame Man": "c"}
    assert FP.faces_someone({"facing_words": "Peter and John"}, names, "c")
    assert FP.faces_someone({"facing_to": "a"}, names, "c")
    assert not FP.faces_someone({"facing_words": "the ceiling"}, names, "c")
    assert not FP.faces_someone({"facing_words": "Lame Man"}, names, "c")        # (their own name is no one else)


def test_a_close_on_someone_on_the_ground_is_low_and_a_bed_s_stays_high():
    import framing as FR
    sub = {"eye_xy": [0.0, 0.0], "chest_xy": [0.0, 0.3], "pelvis_xy": [0.0, 0.7], "waist_z": 0.2, "eye_z": 0.22,
           "head_top_z": 0.3, "chin_z": 0.1, "feet_z": 0.1, "facing": [0, 1], "head_fwd_xy": [0, 1]}
    lie = {"head_xy": [0.0, -0.1], "foot_xy": [0.0, 1.5], "top_z_m": 0.0}
    g = FR.lay(sub, dict(lie, bed=None), [2.0, 0.5])
    b = FR.lay(sub, dict(lie, bed="bed"), [2.0, 0.5])
    assert g["lying"].get("ground") and not b["lying"].get("ground")
    cg, cb = FR.shot(g, "close", 50), FR.shot(b, "close", 50)
    assert cg["position"][2] < 0.9 < cb["position"][2]                            # low by the ground; high over a bed
    assert cg["position"][0] > 0.5                                                # from the side those with them are on


def test_someone_on_the_ground_hidden_in_a_shot_that_lists_them_fails_the_framing():
    assert SP.GROUND_SEEN_AREA > 0
    src = (T.parent / "assets" / "scenes" / "speakers.py").read_text()
    assert "(on the ground) is hidden" in src


def test_someone_on_the_ground_starts_no_standing_action():
    why = FP.action_misfit("gesture_point", "a", {"pose": "kneeling", "position": [0, 0]}, {}, None, [])
    assert why and "sitting" in why


if __name__ == "__main__":
    fails = []
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                f()
            except Exception as e:                       # noqa: BLE001
                fails.append((n, repr(e)[:200]))
    print({"fails": fails})
    sys.exit(1 if fails else 0)
