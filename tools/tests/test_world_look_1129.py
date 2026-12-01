"""A solid world's place is drawn from the world's own surfaces (11-29)."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "sets"))
import world_parts as WP  # noqa: E402


def box(name, mat, base, size):
    return {"kind": "box", "name": name, "material": mat, "base": base, "size_m": size}


ST = [box("jetty", "planks", [0, 0, -0.3], [12, 4, 0.3]), box("jetty_rail_north", "timber", [0, 2, 0], [12, 0.1, 1]),
      box("jetty_rail_south", "timber", [0, -2, 0], [12, 0.1, 1]), box("pump_house", "stone", [5, 0, 0], [2, 2, 3]),
      box("far_shed", "brick", [60, 40, 0], [5, 5, 3]), box("lamp_glass", "glow_lamp", [0, 0, 2], [0.2, 0.2, 0.2]),
      {"kind": "ball", "name": "bead", "material": "timber", "base": [0, 0, 1], "size_m": [0.1, 0.1, 0.1]}]


def test_the_words_name_what_is_built_on_the_stage_with_its_material_and_colour():
    w = WP.surfaces_words(ST, [12, 4, 6])
    assert "the jetty is of bare wooden planks, warm mid-brown" in w
    assert "the jetty rail is of dark brown timber" in w and w.count("jetty rail") == 1   # (its sides are one thing)
    assert "the pump house is of grey stone" in w
    assert "far shed" not in w and "lamp glass" not in w and "bead" not in w
    assert w.index("the jetty is") < w.index("the pump house")                            # the largest first


def test_things_of_one_material_are_said_together_and_a_changed_colour_is_not_named():
    w = WP.surfaces_words(ST + [box("pump_steps", "stone", [4, 1, 0], [1, 1, 0.5])], [12, 4, 6], {"stone"})
    assert "the pump house and the pump steps are of stone;" in w + ";" or "are of stone." in w
    assert "grey stone" not in w
    assert WP.surfaces_words([], [12, 4, 6]) == ""


def test_a_solid_worlds_keys_are_held_to_the_engine_frame_and_the_places_picture():
    src = (A / "story_keys.py").read_text()
    assert 'elif (ss.get("world") or {}).get("solid"):' in src and 'run["strength_bg"] = (SHEET_BG_INSIDE if' in src and "else ROOM_BG" in src
    assert 'out["surfaces_words"] = WP.surfaces_words(' in (A / "sets" / "place_build.py").read_text()
