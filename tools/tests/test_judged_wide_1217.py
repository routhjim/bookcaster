"""The last resort wide is held to the framing rules (12-17).

fallback_camera took the first clear standpoint. The last resort of a shot of four stood with a mast down its
middle, one man cut by the frame's edge and one behind another; that of a shot of two had a third man hidden behind
one of them. Neither shot got a key. With a judge the standpoint is the first that misses nothing, else the one
that misses least of those looked at.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import speakers as S  # noqa: E402

ROOM = [12.0, 12.0, 3.0]


def _m(x, y, fwd):
    return {"eye_xy": [x, y], "eye_z": 1.6, "head_fwd_xy": list(fwd)}


def _clear():
    S.OPEN_GROUND[:] = []
    S.SOLIDS[:] = []


def test_without_a_judge_the_first_clear_standpoint_as_before():
    _clear()
    ms = [_m(0.0, 0.0, (0.0, 1.0)), _m(1.0, 0.3, (0.0, 1.0))]
    q = S.fallback_camera(ms, ROOM)
    assert q and set(q) == {"position", "target", "focal_mm"}


def test_the_first_standpoint_that_misses_nothing_is_taken():
    _clear()
    ms = [_m(0.0, 0.0, (0.0, 1.0)), _m(1.0, 0.3, (0.0, 1.0))]
    first = S.fallback_camera(ms, ROOM)
    asked = []

    def judge(q):                        # the first two standpoints miss, the third passes
        asked.append(q["position"])
        return (0, 0) if len(asked) == 3 else (1, 2)
    q = S.fallback_camera(ms, ROOM, judge=judge)
    assert len(asked) == 3 and q["position"] == asked[2] and q["position"] != first["position"]
    assert asked[0] == first["position"]                  # the same search, in the same order
    assert "_miss" not in q


def test_with_none_passing_the_least_bad_of_those_looked_at():
    _clear()
    ms = [_m(0.0, 0.0, (0.0, 1.0)), _m(1.0, 0.3, (0.0, 1.0))]
    asked = []

    def judge(q):
        asked.append(q["position"])
        return (0, 1) if len(asked) == 5 else (1, 3)
    q = S.fallback_camera(ms, ROOM, judge=judge)
    assert q["position"] == asked[4]
    assert len(asked) <= S.FALLBACK_JUDGED


def test_a_number_judges_as_well_as_a_tuple():
    _clear()
    n = []
    q = S.fallback_camera([_m(0.0, 0.0, (0.0, 1.0))], ROOM, judge=lambda q_: n.append(1) or (0 if len(n) == 2 else 4))
    assert q and len(n) == 2
