"""In a place built from one picture, the standing people its shots are about are turned open to the picture's
viewer (speakers.open_bodies). Run: python tools/tests/test_open_to_viewer_1226.py"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import speakers as SP  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print("PASS" if cond else "FAIL", name)


def off(f, to):
    return SP.plan_angle(f, [0.0, 0.0], to)


def spec(facing, cam, pose="stand_relaxed", **ch):
    return {"characters": {"a": dict({"position": [0.0, 0.0], "facing": list(facing), "body_pose": {"pose": pose}}, **ch),
                           "b": {"position": [2.0, 0.0], "facing": [0.0, 1.0], "body_pose": {"pose": "stand_relaxed"}}},
            "cameras": [dict({"name": "s1", "kind": "medium", "subject": "a"}, **cam)]}


VIEWER = [-1.0, 0.0]                         # the picture looks along +x: its viewer is at -x
talk = {"speaker": "a", "shot_kind": "talk"}
quiet = {"speaker": None, "line_subject": "a", "shot_kind": "quiet"}

SP.PICTURE_SIDE.clear()
s = spec([1.0, 0.0], talk)
check("a room (no picture's side): nobody is turned", SP.open_bodies(s) == [] and s["characters"]["a"]["facing"] == [1.0, 0.0])

SP.PICTURE_SIDE.update({"dir": [1.0, 0.0]})
try:
    s = spec([1.0, 0.0], talk)               # the singer faces into the picture, his back to the viewer
    got = SP.open_bodies(s)
    f = s["characters"]["a"]["facing"]
    check("a speaker with his back to the viewer is turned", got == ["a"])
    check("to within 45 degrees of the viewer", abs(off(f, VIEWER) - SP.OPEN_TALK_DEG) < 0.5)
    s = spec([0.0, 1.0], talk)               # in profile
    SP.open_bodies(s)
    f = s["characters"]["a"]["facing"]
    check("a speaker in profile is turned the short way", abs(off(f, VIEWER) - 45.0) < 0.5 and f[1] > 0)
    s = spec([-0.94, 0.34], talk)            # 20 degrees off the viewer already
    check("a speaker already open is left", SP.open_bodies(s) == [] and s["characters"]["a"]["facing"] == [-0.94, 0.34])
    s = spec([1.0, 0.1], quiet)
    SP.open_bodies(s)
    f = s["characters"]["a"]["facing"]
    check("whom a quiet shot is about stands at most in profile", abs(off(f, VIEWER) - SP.OPEN_DEG) < 0.5 and f[1] > 0)
    s = spec([0.0, -1.0], quiet)
    check("in profile already: left", SP.open_bodies(s) == [])
    s = spec([1.0, 0.0], talk, pose="sit_chair")
    check("someone seated is not turned", SP.open_bodies(s) == [])
    s = spec([1.0, 0.0], dict(quiet, shot_kind="action", kind="wide"))
    check("an action wide may show a back", SP.open_bodies(s) == [])
    s = spec([1.0, 0.0], dict(quiet, at_thing="anvil"))
    check("someone at work on a thing of the set is not turned", SP.open_bodies(s) == [])
    s = spec([1.0, 0.0], dict(quiet, listed=["a", "b"]), facing_to="b")
    check("someone facing another the shot shows is not turned", SP.open_bodies(s) == [])
    s = spec([1.0, 0.0], talk, facing_to="b")
    got = SP.open_bodies(s)
    check("a speaker is, whoever they face, and is not turned back", got == ["a"] and "facing_to" not in s["characters"]["a"]
          and SP.aim_bodies(s) == [])
    s = spec([1.0, 0.0], dict(talk, ots="b"))
    check("an over-the-shoulder shot is left", SP.open_bodies(s) == [])
    s = spec([1.0, 0.0], dict(quiet, mover="a"))
    check("a walker is left", SP.open_bodies(s) == [])
    check("the other person is never touched", s["characters"]["b"]["facing"] == [0.0, 1.0])
    # the first camera then stands within the picture's side without being swung off the face
    s = spec([1.0, 0.0], talk)
    SP.open_bodies(s)
    c = s["cameras"][0]
    SP.side_first(c, s["characters"], None)
    check("the speaker's first camera stays on the face", abs(float(c.get("az") or 0.0)) < 1.0)
finally:
    SP.PICTURE_SIDE.clear()

sys.exit(0 if ok else 1)
