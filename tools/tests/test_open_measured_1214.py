"""A place in the open stands its things where its drawing measures them, as big (tools/assets/sets/place_build.py
measured_in_the_open; story_keys measures outdoor drawings too). Placed by its plan's spots alone, a ship deck's
things stood all at its middle: a 4 m barrel where the drawing has the mast, the mast 9 m off (12-14)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "sets"))
sys.path.insert(0, str(HERE.parent / "assets"))
import place_build as PB  # noqa: E402

DEPTH = {"room_m": [8, 10, 6], "eye": [0, -6, 1.6],
         "things": {"spec:p6": {"xy": [1.2, 3.0], "size_m": [0.7, 0.7, 1.0], "facing": [0, -1]},
                    "spec:p8": {"xy": [-0.5, 2.0], "size_m": [0.3, 0.3, 0.6], "raised_m": 2.4},
                    "spec:p9": {"xy": [30.0, -2.0], "size_m": [0.5, 0.5, 10]},
                    "w3": {"xy": [0, 0], "size_m": [1, 1, 1]}}}


def test_each_measured_thing_stands_where_drawn_on_the_stage_at_its_size():
    m = PB.measured_in_the_open(DEPTH, {"stage_m": [14, 14, 12]})
    assert set(m) == {"p6", "p8", "p9"}
    # (from the eye at [0, -6]: 1.2 m right and 9 m ahead; the eye OPEN_EYE_BACK_M behind the stage's middle)
    assert m["p6"]["at_xy"] == [1.2, 9.0 - PB.OPEN_EYE_BACK_M]
    assert m["p6"]["_seen_size_m"] == [0.7, 0.7, 1.0] and m["p6"]["_fitted"]
    assert m["p8"]["at_z"] == 2.4 and "at_z" not in m["p6"]
    assert m["p9"]["at_xy"][0] == 7 - PB.OPEN_EDGE_IN_M         # (measured off the stage: at its edge)


def test_the_measures_own_room_frame_is_set_aside_for_the_eyes():
    # (a "room" 34 m wide whose middle is 15 m off the eye, looking 10 degrees right of +y: the 12-14 deck)
    d = {"eye": [-15.0, -4.5, 1.4], "eye_yaw_deg": 10.0,
         "things": {"spec:p1": {"xy": [-15.0, -0.1], "size_m": [0.5, 0.5, 2.2]}}}
    x, y = PB.measured_in_the_open(d, {"stage_m": [14, 14, 12]})["p1"]["at_xy"]
    assert -1.0 < x < -0.5 and 1.0 < y < 1.6           # (straight ahead in the room frame: a little left in the eye's)


def test_story_keys_measures_a_place_in_the_open_and_does_not_fit_it():
    src = (HERE.parent / "assets" / "story_keys.py").read_text()
    assert 'if not str(s.get("kind") or "") or not Path(boxes).exists():' in src
    assert '== "outdoors":\n            return False' in src
