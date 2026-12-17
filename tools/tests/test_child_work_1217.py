"""A child at work is posed in their own frame and then scaled (12-17).

The pose is solved on the body at its own size; scene_job then scales the posed figure about its floor point.
The world's measures (a table's top, how far off the work lies) were handed to the solver as they were, so a girl
of 0.72 put her hands at 54 cm under a 75 cm table top and bowed her head down to it: no face in the frame, no
key. The skeleton now knows its scale: world lengths and points are taken into the body's frame, the pose's report
goes back out in the world's, the person stands nearer by their size and the work camera stands at their height.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "assets", "scenes"))
sys.path.insert(0, HERE)
import from_plan as FP                                  # noqa: E402
from test_work_pose_1117 import PO, humanoid            # noqa: E402

K = 0.722


def _posed(k, top=75.0, fwd=58.0):
    P, par = humanoid()
    s = PO.Skel.from_joints(P, par)
    s.k = k
    params = dict(action="hands_at_work", work_top_cm=top, work_fwd_cm=fwd, work_near_cm=38.0 * k)
    PO.POSES["stand"](s, params)
    PO.ACTIONS["hands_at_work"](s, dict(params, _posture="stand"))
    return s


def test_a_childs_hands_are_on_the_table_top_in_the_world():
    for k in (1.0, K):
        s = _posed(k, fwd=58.0 * k)
        floor = min(s.ref_pos["foot_l"][2], s.ref_pos["foot_r"][2]) - 8.0
        for side in "lr":
            z = (s.pos[f"hand_{side}"][2] - floor) * k          # the hand's height in the world
            assert 70.0 < z < 95.0, (k, side, z)                # at the 75 cm top, not under it
    # (as it was: the body's frame taken for the world's, the hand 0.72 of the way up)
    s = _posed(1.0)
    floor = min(s.ref_pos["foot_l"][2], s.ref_pos["foot_r"][2]) - 8.0
    assert (s.pos["hand_r"][2] - floor) * K < 70.0


def test_a_child_does_not_bow_to_the_table():
    grown, child = _posed(1.0), _posed(K, fwd=58.0 * K)
    # the child's head, in the world, stands clear above the table's top
    floor = min(child.ref_pos["foot_l"][2], child.ref_pos["foot_r"][2]) - 8.0
    assert (child.pos["head"][2] - floor) * K > 75.0 + 15.0
    assert grown.pos["head"][2] > 75.0 + 40.0


def test_world_and_local_are_inverse_with_a_scale():
    P, par = humanoid()
    s = PO.Skel.from_joints(P, par)
    s.k, s.org = K, [100.0, 50.0, 10.0]
    w = s.world([10.0, 20.0, 100.0])
    assert [round(v, 3) for v in w] == [107.22, 64.44, 82.2]
    assert [round(v, 3) for v in s.local_pt(w)] == [10.0, 20.0, 100.0]
    assert s.world([0.0, 1.0, 0.0], False) == [0.0, 1.0, 0.0]   # a direction keeps its length
    assert PO.Skel.from_joints(P, par).world([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]


def test_a_child_stands_nearer_and_the_camera_at_their_height():
    table = {"name": "table", "kind": "fixture", "center": [0.0, 0.0, 0.375], "half": [0.35, 0.8, 0.375]}
    room = [8.0, 8.0]
    wg = FP.work_place(table, [-2.0, 0.0], [], [table], room)
    wc = FP.work_place(table, [-2.0, 0.0], [], [table], room, K)
    assert wg["near_cm"] == 38.0 and abs(wc["near_cm"] - 38.0 * K) < 0.1
    assert wc["fwd_cm"] < wg["fwd_cm"]
    cg = FP.work_camera(wg["position"], table, "medium", [], [table], room)
    cc = FP.work_camera(wc["position"], table, "medium", [], [table], room, size=K)
    assert cg["position"][2] == FP.WORK_CAM_Z_M
    assert cc["position"][2] < 1.25 and cc["position"][2] >= 0.75 + 0.3
    assert cc["target"][2] < cg["target"][2]
