"""A place on a ship's open deck has that deck, inside its rails, for its stage, and no floor of its own round it
(tools/assets/sets/place_build.py aboard; world_parts.ship_deck). On a 14 m stage round a 7.5 m deck, with a plank
ground the stage's size, the deck's crowd stood on its rails and out over the sea (12-14)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402
import world_parts as WP  # noqa: E402


def plan(ship_at=(0, 0, 0), yaw=90):
    return {"schema": "world/1", "stage_m": [14, 14, 12],
            "ground": [{"name": "ship deck", "material": "planks", "z_m": 0, "extent_m": 14.0, "center": [0.0, 0.0]},
                       {"name": "sea", "material": "water", "z_m": -5}],
            "parts": [{"kind": "ship", "name": "trawler", "at": list(ship_at), "yaw_deg": yaw, "length_m": 30,
                       "beam_m": 7.5, "masts": 2, "cabin": True}]}


def test_the_stage_of_a_place_aboard_is_the_ships_open_deck():
    p = plan()
    r = PB.aboard(p)
    assert r and r["ship"] == "trawler"
    w, d = p["stage_m"][:2]
    assert w <= 7.5 - 0.3 + 1e-6 and d == 14.0                       # (inside the rails, as long as the stage)
    assert [g["name"] for g in p["ground"]] == ["sea"]               # (no plank floor out over the sea)
    deck = WP.ship_deck(p["parts"][0])
    assert abs(deck["size_m"][1] - 7.2) < 1e-6


def test_a_ship_alongside_or_askew_leaves_the_stage():
    assert PB.aboard(plan(ship_at=(12, 0, -1))) is None
    p = plan(yaw=30)
    assert PB.aboard(p) is None and p["stage_m"] == [14, 14, 12]


def test_a_ship_along_x_narrows_the_other_way():
    p = plan(yaw=0)
    PB.aboard(p)
    assert p["stage_m"][1] <= 7.2 + 1e-6 and p["stage_m"][0] == 14.0
