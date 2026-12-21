"""A ship's sides and masts are built as they are made (12-21: the deck's rail was one slab 20 m long, the hull a
smooth black box, each mast one pole of one thickness: "the ship siding looks really fake ... the masts look fake as
well")."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "sets"))
import world_parts as WP                                    # noqa: E402


def _ship(**kw):
    o = WP._Out()
    WP.ship(o, {"kind": "ship", "name": "ship", "at": [0, 0, 0], "length_m": 34, "beam_m": 8.0, **kw})
    return o


def test_a_decks_rail_is_planks_on_posts_under_a_cap():
    o = _ship()
    rail = [e for e in o.structure if e["name"] == "ship_deck_rail_north"]
    long_ = max(e["size_m"][0] for e in rail)
    planks = [e for e in rail if e["size_m"][0] == long_ and e["size_m"][2] > 0.1]
    posts = [e for e in rail if e["size_m"][0] < 0.2]
    cap = [e for e in rail if e["size_m"][0] == long_ and e["size_m"][2] < 0.1]
    assert len(planks) >= 4 and len(posts) >= 10 and len(cap) == 1
    assert len({e["size_m"][1] for e in planks}) == 2          # (every other plank stands out: a seam to be seen)
    top = max(e["base"][2] + e["size_m"][2] for e in rail)
    assert abs(top - 1.0) < 1e-6                               # (as high as the slab was)
    assert all(e["whole_m"][2] == 1.0 for e in rail)


def test_the_rail_is_one_solid_and_one_name_in_the_words():
    o = _ship()
    walls = [s for s in o.solids if abs(s[5] - s[4] - 1.0) < 1e-6 and s[3] < 0.1 and s[2] > 5]
    assert len(walls) == 2                                     # (the main deck's two sides, each once)
    w = WP.surfaces_words(o.structure, [14, 7.4, 20])
    assert "the ship deck rail" in w and w.count("ship deck rail") == 1


def test_a_hulls_planking_stands_out_of_its_side_and_its_bow_narrows_smoothly():
    o = _ship()
    mid = [e for e in o.structure if e["name"] == "ship_hull"]
    body = max(mid, key=lambda e: e["size_m"][2])
    strakes = [e for e in mid if e is not body]
    assert len(strakes) >= 4 and all(e["size_m"][1] > body["size_m"][1] for e in strakes)
    bow = [e for e in o.structure if e["name"] == "ship_hull_bow" and e["size_m"][2] > 1.0]
    wide = [e["size_m"][1] for e in bow]
    assert len(bow) == WP.HULL_BOW_SLICES and wide == sorted(wide, reverse=True)
    assert max(a - b for a, b in zip(wide, wide[1:])) < 0.25 * body["size_m"][1]


def test_a_mast_thins_upward_and_carries_its_rigging():
    o = _ship()
    poles = [e for e in o.structure if e["name"] == "ship_mast_1" and e["kind"] == "pole" and e["to"][2] > 1]
    poles.sort(key=lambda e: e["from"][2])
    assert len(poles) == 3 and [e["diameter_m"] for e in poles] == sorted((e["diameter_m"] for e in poles), reverse=True)
    assert poles[1]["from"][2] < poles[0]["to"][2]             # (each stepped beside the head under it)
    assert abs(poles[-1]["to"][2] - 34 * 0.75) < 0.01          # (as high as it was)
    names = {e["name"] for e in o.structure}
    assert {"ship_mast_1_top", "ship_mast_1_hoop", "ship_mast_1_shroud", "ship_mast_1_ratline"} <= names
    sh = [e for e in o.structure if e["name"] == "ship_mast_1_shroud"]
    assert len(sh) == 2 * WP.SHROUDS and {round(abs(e["from"][1]), 2) for e in sh} == {4.0}
    assert all(abs(e["from"][2] - 1.0) < 1e-6 for e in sh)     # (their feet on the rail's top)
    yards = [e for e in o.structure if e["name"] == "ship_mast_1_yard"]
    assert len({e["diameter_m"] for e in yards}) == 2          # (a yard's arms thinner than its middle)


def test_a_small_boats_mast_has_no_top_and_no_shrouds():
    o = WP._Out()
    WP.ship(o, {"kind": "ship", "name": "boat", "at": [0, 0, 0], "length_m": 9})
    names = {e["name"] for e in o.structure}
    assert "boat_mast_1" in names and "boat_mast_1_shroud" not in names and "boat_mast_1_top" not in names


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
