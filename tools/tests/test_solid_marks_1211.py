"""A piece the solid world already builds by the stage is a place on the ground there, not a piece to make (12-11: a
ship deck's "tall wooden mast" was drawn as a whole 12 m boat on a ship with three masts and the set failed)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "sets"))
sys.path.insert(0, str(HERE.parent / "assets"))
import place_build as PB  # noqa: E402

PLAN = {"schema": "world/1", "stage_m": [14, 7.4, 20], "ground": [], "spots": {"p2": {"at": [4.5, -2.6]}},
        "parts": [{"kind": "ship", "name": "ship", "at": [1.5, 0, 0], "length_m": 34, "masts": 3},
                  {"kind": "lantern", "name": "mast_lantern", "at": [7.95, 0.0, 2.3]}]}
PIECES = [{"id": "p1", "kind": "landmark", "look": "A tall wooden mast rising from the deck, with rigging to the rails"},
          {"id": "p2", "kind": "landmark", "look": "ship's lantern, hung on the rail"},
          {"id": "p3", "kind": "work_piece", "look": "a crate of provisions by the mast"},
          {"id": "p4", "kind": "landmark", "look": "a stone lighthouse on the far headland"}]


def spec(**kw):
    return dict({"pieces": PIECES, "_open_top": True, "_solid_world": PLAN}, **kw)


def test_the_worlds_own_mast_is_a_mark_by_it_on_the_stage():
    m = PB.solid_marks(spec())
    assert set(m) == {"p1"}, m              # (the lantern has its spot; a crate by the mast is a crate; no lighthouse)
    x, y = m["p1"]["at"]
    assert abs(x) <= 7 - PB.WORLD_HAS_INSET_M + 1e-6 and abs(y) <= 3.7 - PB.WORLD_HAS_INSET_M + 1e-6
    assert m["p1"]["toward"] is not None and m["p1"]["toward"][0] > 0.9      # (the mast stands past the +x edge)


def test_no_world_or_a_room_inside_marks_nothing():
    assert PB.solid_marks({"pieces": PIECES}) == {}
    assert PB.solid_marks(spec(_solid_world=dict(PLAN, inside=True))) == {}


def test_look_head_stops_at_the_first_preposition():
    assert "deck" not in PB.look_head("a tall wooden mast rising from the deck")
    assert "mast" in PB.look_head("a tall wooden mast rising from the deck")


def test_a_big_piece_with_a_spot_of_its_own_is_still_the_worlds_and_a_small_one_keeps_its_model():
    pieces = [{"id": "p1", "kind": "landmark", "look": "A tall wooden mast rising from the deck", "longest_m": 20},
              {"id": "p2", "kind": "landmark", "look": "ship's lantern, hung on the rail", "longest_m": 0.4}]
    plan = dict(PLAN, spots={"p1": {"at": [2, 2]}, "p2": {"at": [4.5, -2.6]}})
    m = PB.solid_marks({"pieces": pieces, "_open_top": True, "_solid_world": plan})
    assert set(m) == {"p1"}                 # (12-14: a deck's spotted "mast" was made as a model of a whole ship)


def test_a_built_bit_much_smaller_than_the_piece_does_not_claim_it():
    plan = dict(PLAN, parts=PLAN["parts"] + [{"kind": "block", "name": "rail bar", "at": [3, 3, 0],
                                             "size_m": [0.8, 0.05, 0.05]}])
    pieces = [{"id": "p5", "kind": "work_piece", "look": "A capstan bar, a long heavy lever", "longest_m": 3}]
    assert PB.solid_marks({"pieces": pieces, "_open_top": True, "_solid_world": plan}) == {}
