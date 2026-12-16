"""A thing with no handle is held by its body, standing as it was modelled (scenes/ue/pose.py body_grip).

12-16: a tin mug was gripped as a tool: its longest side (body and ear, 12 cm) stood up as "the handle" and the palm
was put in the middle of its body, so it lay on its side with the hand through it; the check measured the palm
against that same point and passed at 0 cm. Now: (1) a compact thing with no part a hand closes round is gripped
about its own upright, round its narrower side; (2) placed, it stands upright with the palm on its surface and its
ear away from the wrist; (3) the fingers open to its width; (4) a tipped one is said in words; (5) a tool with a
handle, a long thing and a thing too wide for a hand are read as before.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_work_pose_1117 as W  # noqa: E402
import test_held_props_1118 as HP  # noqa: E402

PO = W.PO


def mug(r=0.045, h=0.10, ear=0.03):
    """A mug standing on its foot: a round wall and floor, an ear out on +x. Mesh axes, metres."""
    pts = []
    for a in range(48):
        c, s = math.cos(a * math.pi / 24), math.sin(a * math.pi / 24)
        pts += [[r * c, r * s, h * q / 12] for q in range(13)]
        pts += [[r * c * q / 4, r * s * q / 4, 0.0] for q in range(4)]
    for a in range(13):                                   # the ear: a half ring in the x-z plane
        t = -math.pi / 2 + a * math.pi / 12
        pts += [[r + ear * math.cos(t), y, h / 2 + 0.03 * math.sin(t)] for y in (-0.006, 0.006)]
    return pts


def test_a_mug_is_gripped_by_its_body_about_its_own_upright():
    g = PO.grip_from_points(mug())
    assert g["body"] and g["axis"] == 2 and g["sign"] == 1.0
    assert g["face_axis"] == 0 and g["face_sign"] == 1.0          # the ear's side lies along the hand
    assert abs(g["round_m"] - 0.09) < 0.005                       # round its narrower side
    assert abs(g["grip_m"][0]) < 0.01 and abs(g["grip_m"][1]) < 0.005 and 0.03 < g["grip_m"][2] < 0.07


def test_a_held_mug_stands_upright_with_the_palm_on_its_side():
    g = PO.grip_from_points(mug())
    for pose, params in (("stand", {}), ("stand", {"gesture": "hand_raised"})):
        s = PO.pose_skel(HP.skel(), pose, dict(params, held=[HP.held("mug", g["size_m"], grip=g)]))
        rep = s.info["held"]["mug"]
        put = PO.prop_in_hand(None, rep["palm_cm"], rep["dir"], rep["face"], grip=rep["grip"], off=rep["off"])
        palm = PO.palm_point(s, rep["hand"])
        c = PO.held_contact(put, palm, name="tin mug")
        assert c["tilt_deg"] <= 40.0 and c["grip_cm"] <= 0.5 and c["why"] == [], c
        mid = PO.mesh_point(put, g["grip_m"])                     # the body's middle line at the grip
        assert abs(math.dist(mid, palm) - (4.5 - 1.5)) < 0.6, math.dist(mid, palm)
        hd, md = s.pos[f"hand_{rep['hand']}"], s.pos[f"middle_01_{rep['hand']}"]
        inner = PO.add(hd, PO.scale(PO.sub(md, hd), 0.6))         # a point of the palm's own skin side
        assert math.dist(mid, inner) > math.dist(palm, inner)     # the body lies off the palm, not through the hand
        ear = PO.mesh_point(put, [0.075, 0.0, 0.05])
        assert PO.dot(PO.sub(ear, mid), PO.sub(md, hd)) > 0       # the ear away from the wrist
        assert rep["curl_deg"] < 45.0                             # the fingers open to its width


def test_a_tipped_body_is_said_in_words():
    g = PO.grip_from_points(mug())
    put = PO.prop_in_hand(None, [0.0, 0.0, 100.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], grip=g, off=[0.0, 0.0, 1.0])
    c = PO.held_contact(put, [0.0, 0.0, 100.0], name="the tin mug")
    assert c["tilt_deg"] > 80 and any("tipped" in w and "tin mug" in w for w in c["why"]), c


def test_things_with_a_handle_long_things_and_wide_things_are_read_as_before():
    rod = [[0.01 * math.cos(a), 0.01 * math.sin(a), 0.5 * q / 60] for q in range(61) for a in range(8)]
    g = PO.grip_from_points(rod)
    assert not g.get("body") and g["axis"] == 2
    hat = [[0.15 * math.cos(a) * q / 6, 0.14 * math.sin(a) * q / 6, 0.12 * (1 - q / 6)] for q in range(7)
           for a in [n * math.pi / 24 for n in range(48)]]
    assert not PO.grip_from_points(hat).get("body")
    plank = [[0.75 * q / 60 - 0.375, y, z] for q in range(61) for y in (-0.045, 0.0, 0.045) for z in (0.0, 0.02)]
    assert not PO.grip_from_points(plank).get("body")
