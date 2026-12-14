"""A drawn harbour keeps its water (tools/assets/scenes/world_land.py water_side, lay).

Every ground of a world plan reaches the horizon unless it says otherwise, so a quay's cobbles at the stage's level
lay over the harbour's water out to the horizon and the harbour was built as a dry stony plain; the trees seen past
the water stood on it as bushes, and the cobbles were laid as a field of loose grey-white stones (12-13).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import world_land as WL  # noqa: E402

GROUND = [{"name": "cobblestone quay", "material": "stone", "z_m": 0},
          {"name": "harbour water", "material": "water", "z_m": -2.5}]


def cells(wet_right=True, ground_words="Stone (cobblestone), grey"):
    land = []
    for row in ("near", "middle", "far"):
        for col in ("left", "centre", "right"):
            water = wet_right and col == "right"
            land.append({"row": row, "col": col, "cover": "water" if water else "stones", "thick": "thick",
                         "lies": "level", "also": "trees" if water else "stones"})
    return {"land": land, "ground": ground_words, "horizon": 0.48}


def plan():
    return {"schema": "world/1", "stage_m": [14, 14, 12], "ground": [dict(g) for g in GROUND], "parts": []}


def test_land_stops_at_the_stages_edge_on_the_waters_side():
    out = WL.lay(plan(), cells(), cols={})
    quay = next(g for g in out["ground"] if g["name"] == "cobblestone quay")
    water = next(g for g in out["ground"] if g["name"] == "harbour water")
    assert "center" not in water and "extent_m" not in water
    # (water on the right of the picture: +x; the land's square ends at x = +7, the stage's edge)
    assert abs(quay["center"][0] + quay["extent_m"] / 2 - 7.0) < 1e-6 and quay["center"][1] == 0


def test_nothing_stands_scattered_on_water_and_paving_is_not_loose_stones():
    out = WL.lay(plan(), cells(), cols={})
    covers = [p for p in out["parts"] if p.get("_land") and p["kind"] == "cover"]
    assert not any("right" in p["name"] for p in covers)
    assert not any(p.get("form") == "stones" for p in covers)


def test_a_rough_ground_keeps_its_stones_and_land_without_water_reaches_the_horizon():
    out = WL.lay(plan(), cells(wet_right=False, ground_words="rough rocky ground"), cols={})
    assert any(p.get("form") == "stones" for p in out["parts"] if p.get("_land"))
    assert all("center" not in g for g in out["ground"])


def test_a_ship_written_onto_the_quay_lies_alongside_it_afloat_and_one_out_on_the_water_sits_at_its_waterline():
    p = plan()
    p["parts"] = [{"kind": "ship", "name": "moored", "at": [-4, 3, 1.2], "length_m": 9, "beam_m": 3, "depth_m": 1.5},
                  {"kind": "ship", "name": "out", "at": [20, -5, 1.5], "length_m": 9, "beam_m": 3, "depth_m": 1.5}]
    ships = {s["name"]: s for s in WL.lay(p, cells(), cols={})["parts"] if s["kind"] == "ship"}
    # (water on +x: alongside the stage's +x edge, half its beam and a clearance out, its length along y)
    assert ships["moored"]["at"][0] == round(7 + 1.5 + WL.SHIP_CLEAR_M, 2) and ships["moored"]["at"][1] == 3
    assert ships["moored"]["yaw_deg"] == 90.0
    assert ships["moored"]["at"][2] == ships["out"]["at"][2] == round(-2.5 + 1.5 / 3, 2)
    assert ships["out"]["at"][:2] == [20, -5]


def test_the_ship_whose_deck_is_the_stage_stays_where_it_is():
    p = plan()
    p["parts"] = [{"kind": "ship", "name": "trawler", "at": [0.5, 0, 0], "length_m": 30, "beam_m": 7.5}]
    ship = next(s for s in WL.lay(p, cells(), cols={})["parts"] if s["kind"] == "ship")
    assert ship["at"] == [0.5, 0, 0] and "yaw_deg" not in ship


def test_a_ship_whose_drawing_shows_no_sail_is_built_with_bare_masts():
    import world_parts as WP
    p = plan()
    p["parts"] = [{"kind": "ship", "name": "trawler", "at": [0, 0, 0], "length_m": 20, "beam_m": 5, "sails": "set"}]
    bare = WL.lay(p, dict(cells(), shows=["Mast; 1; middle; centre; about 10 m", "Barrel; 1; near"]), cols={})
    rigged = WL.lay(p, dict(cells(), shows=["Mast with furled sails; 1; middle"]), cols={})
    sails = lambda q: [s for s in WP.build(q)["structure"] if str(s.get("name")).endswith("_sail")]  # noqa: E731
    assert sails(rigged) and not sails(bare)


def test_a_deck_written_as_a_ground_is_the_stages_floor_not_land_to_the_horizon():
    p = plan()
    p["ground"] = [{"name": "ship deck", "material": "tarred_timber", "z_m": 0},
                   {"name": "sea", "material": "water", "z_m": -5}]
    deck = next(g for g in WL.lay(p, cells(), cols={})["ground"] if g["name"] == "ship deck")
    assert deck["extent_m"] == 14 and deck["center"] == [0.0, 0.0]
