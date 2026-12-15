"""A garland is built as a leafy swag (a rope under overlapping sprigs drawn out along it, small berries, bows at its
ends) and a "tall" tree as a fir of stacked cones (tools/assets/sets/world_parts.py garland, _tree). Both ships'
rails had rows of green balls with red ones among them, and a shore's firs stood as stacks of balls, 12-14."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import world_parts as WP  # noqa: E402


def plan(*parts):
    return {"schema": "world/1", "stage_m": [10, 10, 8], "ground": [{"name": "g", "material": "earth", "z_m": 0}],
            "parts": list(parts)}


def test_a_garland_is_a_rope_of_leant_sprigs_not_a_row_of_balls():
    w = WP.build(plan({"kind": "garland", "name": "rail", "from": [-3, 0, 1.1], "to": [3, 0, 1.1],
                       "sag_m": 0.15, "thick_m": 0.2}))
    mine = [s for s in w["structure"] if s["name"].startswith("rail")]
    rope = [s for s in mine if s["name"] == "rail_rope"]
    sprigs = [s for s in mine if s["name"] == "rail"]
    berries = [s for s in mine if s["name"] == "rail_berry"]
    assert rope and all(s["kind"] == "pole" for s in rope)
    assert len(sprigs) >= 6 / 0.1 and all("up" in s and s["size_m"][2] > s["size_m"][0] for s in sprigs)
    assert berries and max(s["diameter_m"] for s in berries) <= 0.05          # (no red baubles)
    assert any(s["name"] == "rail_bow" for s in mine)
    # the sprigs touch: no gap along the swag wider than a sprig is long
    xs = sorted(s["center"][0] for s in sprigs)
    assert max(b - a for a, b in zip(xs, xs[1:])) < min(s["size_m"][2] for s in sprigs)


def test_a_garland_can_go_without_berries_or_bows():
    w = WP.build(plan({"kind": "garland", "name": "g", "from": [0, 0, 1], "to": [2, 0, 1], "berries": False,
                       "bows": False}))
    names = {s["name"] for s in w["structure"]}
    assert "g_berry" not in names and "g_bow" not in names


def test_a_tall_tree_is_a_fir_of_cones():
    w = WP.build(plan({"kind": "tree", "name": "fir", "at": [6, 6, 0], "height_m": 10, "form": "tall"}))
    crown = [s for s in w["structure"] if s["name"] == "fir_crown"]
    assert len(crown) >= 4 and all(s["kind"] == "cone" for s in crown)
    ws = [s["diameter_m"] for s in sorted(crown, key=lambda s: s["base"][2])]
    assert ws[0] > ws[-1]                                                         # narrower going up
    top = max(s["base"][2] + s["height_m"] for s in crown)
    assert math.isclose(top, 10, abs_tol=0.5)
