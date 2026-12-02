"""12-02: the stable's keys looked through door frames stood in the middle of the room, and the fields' closes of a
dog were a blur of its fur (sets/place_layout.py take_structure, scenes/from_plan.py statue_framing,
scenes/speakers.py subject_missing)."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "scenes"), str(A / "sets")]

import from_plan  # noqa: E402
import place_layout as L  # noqa: E402
import speakers  # noqa: E402


def _spec():
    return {"pieces": [
        {"id": "p1", "kind": "cradle", "look": "manger, a wooden feeding trough", "at_xy": [0.0, 2.2]},
        {"id": "p4", "kind": "work_piece", "look": "Doorframe: a structural wooden frame surrounding an opening",
         "at_xy": [0.0, 2.2]},
        {"id": "w9", "kind": "work_piece", "look": "wooden door frame, of timber; Roman Judea, c. 4 BC"},
        {"id": "w5", "kind": "work_piece", "look": "wooden barrel, of timber"},
        {"id": "w7", "kind": "work_piece", "look": "wall hanging, of wool"}],
        "relations": [{"a": "w5", "rel": "behind", "b": "p4"}],
        "named_places": {"by the wooden doorframe": "p4", "in the manger": "p1"}}


def test_a_doorframe_is_no_loose_piece():
    out, gone = L.take_structure(_spec())
    assert gone == ["p4", "w9"]
    assert [p["id"] for p in out["pieces"]] == ["p1", "w5", "w7"]
    assert out["relations"] == []
    assert out["named_places"] == {"by the wooden doorframe": "floor", "in the manger": "p1"}


def test_a_doorframe_phrase_names_the_door_where_there_is_one():
    sp = dict(_spec(), openings=[{"id": "o1", "kind": "door", "wall": "north"}])
    out, _ = L.take_structure(sp)
    assert out["named_places"]["by the wooden doorframe"] == "o1"


def test_a_spec_with_no_structure_comes_back_as_it_was():
    sp = {"pieces": [{"id": "p1", "kind": "cradle", "look": "manger"}]}
    assert L.take_structure(sp) == (sp, [])


def test_a_close_on_a_standing_statue_is_a_medium():
    cast = {"Old Eli's Dog": {"key": "d", "statue": "standing"}, "Baby Jesus": {"key": "a", "statue": "lying"},
            "Mary": {"key": "b"}}
    assert from_plan.statue_framing("close", "d", cast) == "medium"
    assert from_plan.statue_framing("full", "d", cast) == "full"
    assert from_plan.statue_framing("close", "a", cast) == "close"
    assert from_plan.statue_framing("close", "b", cast) == "close"


def test_a_try_without_the_shots_subject_is_no_key():
    c = {"subject": "a", "speaker": None}
    assert speakers.subject_missing(c, ["a (named for the shot) is not in the picture"])
    assert not speakers.subject_missing(c, ["b (named for the shot) is not in the picture"])
    assert not speakers.subject_missing({"subject": None, "speaker": None}, ["a (named for the shot) is not in the picture"])


def test_a_try_that_cuts_off_the_shots_subject_is_no_key():
    assert speakers.subject_missing({"subject": "c"}, ["c (the shot is about c) is cut by the frame's edge"])
    assert not speakers.subject_missing({"subject": "c"}, ["a (the shot is about a) is cut by the frame's edge"])
