"""A garland a plan puts near a deck's rail hangs along that rail; one across the deck is not hung; one far from any
rail stays (tools/assets/sets/world_parts.py on_rail, build). A plan hung a ship's four garlands in a 13 m square
round a deck 7.5 m wide: two on posts out over the sea, two across the deck, 12-14."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import world_parts as WP  # noqa: E402

SHIP = {"kind": "ship", "name": "trawler", "at": [0, 0, 0], "yaw_deg": 90, "length_m": 30, "beam_m": 7.5, "masts": 2,
        "cabin": True, "sails": None}


def plan(*garlands):
    return {"schema": "world/1", "stage_m": [14, 14, 12], "posts": True,
            "ground": [{"name": "deck", "material": "planks", "z_m": 0, "extent_m": 14, "center": [0, 0]},
                       {"name": "sea", "material": "water", "z_m": -5}],
            "parts": [SHIP] + [dict(kind="garland", name=n, **{"from": a, "to": b}) for n, a, b in garlands]}


def sprigs(w, name):
    return [s for s in w["structure"] if s["name"] == name]


def test_a_garland_off_the_side_hangs_along_the_rail():
    w = WP.build(plan(("port", [-6.5, -6, 1.1], [-6.5, 6, 1.1])))
    xs = [s["center"][0] for s in sprigs(w, "port")]
    assert xs and all(abs(x + 3.75) < 0.3 for x in xs)                      # (on the rail, not over the sea)
    ys = [s["center"][1] for s in sprigs(w, "port")]
    assert max(ys) - min(ys) > 8                                             # (as long as it was, about)
    assert not any(s["name"] == "post" for s in w["structure"]
                   if s["kind"] == "pole" and abs(s["from"][0] + 6.5) < 0.1)  # (no posts out in the sea)


def test_a_garland_across_the_deck_is_not_hung():
    w = WP.build(plan(("across", [-3.0, 2.0, 1.1], [3.0, 2.0, 1.1])))
    assert sprigs(w, "across") == []


def test_a_garland_already_on_the_rail_or_far_from_any_stays():
    on = WP.build(plan(("on", [-3.75, -4, 1.0], [-3.75, 4, 1.0])))
    xs = [s["center"][0] for s in sprigs(on, "on")]
    assert all(abs(x + 3.75) < 0.3 for x in xs)
    far = WP.build(plan(("far", [40, 40, 2.0], [44, 40, 2.0])))
    assert all(abs(s["center"][1] - 40) < 0.3 for s in sprigs(far, "far"))


def test_a_world_with_no_rails_hangs_garlands_as_put():
    p = plan(("shop", [1, 1, 2.0], [4, 1, 2.0]))
    p["parts"] = p["parts"][1:]
    w = WP.build(p)
    assert all(abs(s["center"][1] - 1) < 0.3 for s in sprigs(w, "shop"))


def test_a_garland_strung_between_pilings_beside_a_ship_stays():
    p = plan(("piling garland", [5, 5, 1.2], [7, 5, 1.2]))
    p["parts"][0] = dict(SHIP, at=[9.6, 7.0, -1.0], yaw_deg=90, length_m=12, beam_m=3.5)
    p["parts"][1:1] = [{"kind": "pole", "name": "piling", "at": [x, 5, 0], "to": [x, 5, 1.5]} for x in (5, 7)]
    w = WP.build(p)
    ys = [s["center"][1] for s in sprigs(w, "piling garland")]
    assert ys and all(abs(y - 5) < 0.3 for y in ys)
