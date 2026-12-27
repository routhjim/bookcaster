"""A single tree by the stage is made a piece like the place's other things; a wood far off stays the plan's, and a
plan's own tree gives way to the drawing's things like its other stand-ins (assets/sets/place_build.py)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402

PLAN = {"stage_m": [14, 14, 10], "parts": [
    {"kind": "tree", "name": "old pear tree by the gate", "at": [8, 5, 0], "height_m": 4.0, "form": "broad"},
    {"kind": "tree", "name": "lone pine on the ridge", "at": [40, 60, 0], "height_m": 9.0, "form": "tall"},
    {"kind": "trees", "name": "birch wood", "at": [-30, 40, 0], "area": [[-40, 30], [-20, 50]], "count": 12,
     "height_m": [5, 8]}]}


def test_the_near_tree_is_asked_for_and_the_far_ones_stay():
    found, rest = PB.world_props({"period_words": ""}, PLAN, records=[])
    assert [f["look"] for f in found] == ["old pear tree by the gate"] and found[0]["kind"] == "work_piece"
    assert found[0]["longest_m"] == 4.0
    assert len(rest["parts"]) == 3                       # (its stand-in stays until its piece is laid)
    assert [p.get("_piece") for p in rest["parts"]] == [found[0]["id"], None, None]


def test_a_plans_tree_gives_way_to_the_drawings_things():
    depth = {"drawn": [{"id": f"s{i}", "of": "x"} for i in range(PB.DRAWN_LEAST)]}
    less = PB.plan_less_drawn(PLAN, depth, {})
    assert [p["name"] for p in less["parts"]] == ["lone pine on the ridge", "birch wood"]


if __name__ == "__main__":
    test_the_near_tree_is_asked_for_and_the_far_ones_stay()
    test_a_plans_tree_gives_way_to_the_drawings_things()
    print("PASS")
