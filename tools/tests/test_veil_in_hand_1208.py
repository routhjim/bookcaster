"""A garment of the face that is "held" is not put in the hand as an object; a long thing is not held up at the chest."""
import re
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", "places", ""):
    sys.path.insert(0, str(A / sub))
import from_plan as FP  # noqa: E402


def test_a_veil_held_is_in_nobodys_hand_in_the_shots_that_follow():
    things = {"s1": {"Helen": [{"what": "thick black veil", "on": "held", "goes_on": "face", "size_cm": 100.0},
                               {"what": "lamp", "on": "held", "goes_on": None, "size_cm": 30.0}]},
              "s2": {"Helen": [{"what": "helmet", "on": "held", "goes_on": "head", "size_cm": 30.0}]}}
    made = {"thick black veil": "hand_thing_veil", "lamp": "hand_thing_lamp", "helmet": "hand_thing_helmet"}
    later = FP.named_later(things, ["s0", "s1", "s2"], {"Helen": "a"}, made)
    assert later[0] == {"a": {"hand_thing_lamp", "hand_thing_helmet"}}       # (a helmet in the hand is a thing to hold)
    assert later[1] == {"a": {"hand_thing_helmet"}} and later[2] == {}


def test_the_rules_are_where_the_shots_carried_things_are_made():
    src = (A / "scenes" / "from_plan.py").read_text()
    assert re.search(r'if t_\["on"\] == "held" and t_\.get\("goes_on"\) == "face":\n\s+continue', src)
    assert 'float(r_.get("size_cm") or 0.0) <= HOLD_UP_MOST_CM' in src and FP.HOLD_UP_MOST_CM == 50.0
    assert '"size_cm": t_.get("size_cm")' in src


if __name__ == "__main__":
    test_a_veil_held_is_in_nobodys_hand_in_the_shots_that_follow()
    test_the_rules_are_where_the_shots_carried_things_are_made()
    print("ok")


def test_a_veil_is_no_object_to_make():
    src = (A / "story_keys.py").read_text()
    assert 'and not (t["on"] == "held" and t.get("goes_on") == "face"):' in src
