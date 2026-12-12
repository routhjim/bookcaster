"""A thing whose box covers the whole stage is the land round it, not a thing to keep clear of (scenes/from_plan.py
covers_stage, clear_of_fixtures; scenes/preflight.py): a far hill-top village's box reached over Savior's field, no
floor point was free, and every shepherd in 28 shots stood on one spot (12-11)."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS / "assets" / "scenes"), str(TOOLS / "assets")]
import from_plan as FP  # noqa: E402
import preflight as PF  # noqa: E402

ROOM = [14.0, 14.0, 39.5]
LAND = {"name": "landmark", "kind": "fixture", "center": [32.44, 33.01, 19.6], "half": [39.43, 40.0, 19.6]}
CART = {"name": "cart", "kind": "fixture", "center": [-5.0, -4.0, 0.5], "half": [0.5, 0.5, 0.5]}


def test_a_box_over_the_whole_stage_is_land_and_a_cart_is_not():
    assert FP.covers_stage(LAND, ROOM) and PF.covers_stage(LAND, ROOM)
    assert not FP.covers_stage(CART, ROOM) and not PF.covers_stage(CART, ROOM)


def test_people_find_free_spots_beside_the_land():
    things = [dict(LAND), dict(CART)]
    for t in things:
        if FP.covers_stage(t, ROOM):
            t["_land"] = True
    p = FP.free_mark([0.0, 0.0], [[0.2, 0.1]], things, ROOM)
    assert p != [0.0, 0.0] and FP.clear_of_fixtures(p, things)
    assert not FP.clear_of_fixtures([-5.0, -4.0], things)        # (the cart is still kept clear of)
