"""A place's piece keeps the look it was first given when its spec is asked again for a new plan (11-28)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import story_keys as SK


def test_a_piece_named_by_the_same_phrase_keeps_its_look_and_size():
    old = {"pieces": [{"id": "p1", "kind": "landmark", "look": "A tall iron pump, green.", "longest_m": 1.6,
                       "phrases": ["by the pump", "at the pump on the jetty"]},
                      {"id": "p2", "kind": "landmark", "look": "A tarred mooring post.", "longest_m": 1.1,
                       "phrases": ["by the mooring post"]}]}
    new = {"pieces": [{"id": "p1", "kind": "landmark", "look": "A mooring post, dark.", "longest_m": 0.9,
                       "phrases": ["By the mooring post", "near the post"]},
                      {"id": "p2", "kind": "landmark", "look": "Pump, iron, old.", "longest_m": 2.0,
                       "phrases": ["by the pump"]},
                      {"id": "p3", "kind": "landmark", "look": "A coil of rope.", "longest_m": 0.5,
                       "phrases": ["by the rope"]}]}
    assert SK.keep_looks(old, new) == 2
    assert [p["look"] for p in new["pieces"]] == ["A tarred mooring post.", "A tall iron pump, green.", "A coil of rope."]
    assert [p["longest_m"] for p in new["pieces"]] == [1.1, 1.6, 0.5]


def test_the_only_piece_of_its_kind_is_the_same_piece_and_two_of_a_kind_are_not_guessed():
    old = {"pieces": [{"id": "p1", "kind": "table", "look": "A scrubbed deal table.", "phrases": ["at the table"]},
                      {"id": "p2", "kind": "bench", "look": "A plank bench.", "phrases": ["on the bench"]}]}
    new = {"pieces": [{"id": "p1", "kind": "table", "look": "Table, wooden.", "phrases": ["behind the long table"]},
                      {"id": "p2", "kind": "bench", "look": "Bench one.", "phrases": ["on the near seat"]},
                      {"id": "p3", "kind": "bench", "look": "Bench two.", "phrases": ["on the far seat"]}]}
    assert SK.keep_looks(old, new) == 1
    assert [p["look"] for p in new["pieces"]] == ["A scrubbed deal table.", "Bench one.", "Bench two."]


def test_no_earlier_spec_changes_nothing():
    new = {"pieces": [{"id": "p1", "kind": "table", "look": "Table, wooden.", "phrases": ["at the table"]}]}
    assert SK.keep_looks({}, new) == 0 and new["pieces"][0]["look"] == "Table, wooden."


def test_a_look_given_for_another_age_is_not_kept():
    old = {"period_words": "an age of iron", "pieces": [{"id": "p1", "kind": "table", "look": "Table, of riveted iron.", "phrases": ["at the table"]}]}
    new = {"period_words": "an age of stone", "pieces": [{"id": "p1", "kind": "table", "look": "Table, a slab on two stones.", "phrases": ["at the table"]}]}
    assert SK.keep_looks(old, new) == 0 and new["pieces"][0]["look"] == "Table, a slab on two stones."
