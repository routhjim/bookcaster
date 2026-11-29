"""A thing held for one shot is put down after it, unless a later shot names it again (11-29)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import from_plan as FP  # noqa: E402

NAMES = {"Orla": "a", "Tam": "b"}
MADE = {"mug": "m1", "oar": "o1", "cap": "c1"}
THINGS = {"s1": {"Orla": [{"what": "oar", "on": "held"}], "Tam": [{"what": "mug", "on": "held"}]},
          "s2": {},
          "s3": {"Tam": [{"what": "mug", "on": "held"}, {"what": "cap", "on": "head"}]},
          "s4": {}}
IDS = ["s1", "s2", "s3", "s4"]


def hand(asset):
    return {"asset": asset, "at": "hand", "hand": "r", "name": asset}


def test_what_a_later_shot_names_is_listed_for_each_shot():
    assert FP.named_later(THINGS, IDS, NAMES, MADE) == [{"b": {"m1"}}, {"b": {"m1"}}, {}, {}]


def test_a_thing_of_one_shot_is_put_down_and_one_named_again_is_kept_between():
    later = FP.named_later(THINGS, IDS, NAMES, MADE)
    mem = {}
    out = FP.held_on(mem, {"a": [hand("o1")], "b": [hand("m1")]}, {"a", "b"}, {"a", "b"}, later[0])
    assert out == {"a": [hand("o1")], "b": [hand("m1")]}
    out = FP.held_on(mem, {}, set(), {"a", "b"}, later[1])          # a shot that says nothing of either
    assert out == {"b": [hand("m1")]}                               # the mug comes again: kept; the oar does not
    assert mem["a"] == []                                           # ... and stays put down
    FP.held_on(mem, {"b": [hand("m1")]}, {"b"}, {"a", "b"}, later[2])
    assert FP.held_on(mem, {}, set(), {"a", "b"}, later[3]) == {}   # after its last shot the mug is put down too


def test_without_the_list_it_is_as_before():
    mem = {}
    FP.held_on(mem, {"a": [hand("o1")]}, {"a"}, {"a"})
    assert FP.held_on(mem, {}, set(), {"a"}) == {"a": [hand("o1")]}
