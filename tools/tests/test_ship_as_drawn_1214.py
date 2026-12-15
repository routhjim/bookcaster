"""The ship a place is aboard is turned and masted as its drawing has it (tools/assets/sets/place_build.py
ship_as_drawn; world_parts.ship "masts_x"). A deck's drawing looks forward to a cabin with the mast 4 m off; built
with its cabin behind the eye and its mast 9 m off, nothing was where its drawing has it (12-14)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402
import world_parts as WP  # noqa: E402


def plan():
    return {"schema": "world/1", "stage_m": [7.2, 14, 12], "ground": [{"name": "sea", "material": "water", "z_m": -5}],
            "parts": [{"kind": "ship", "name": "t", "at": [0, 0, 0], "yaw_deg": 90, "length_m": 30, "beam_m": 7.5,
                       "masts": 2, "cabin": True}]}


def named(w, name):
    return next(s for s in w["structure"] if s["name"] == name)


def test_the_ship_turns_to_put_its_cabin_where_drawn_and_its_mast_where_measured():
    p = plan()
    before = named(WP.build(p), "t_cabin")["base"][1]
    m = {"p1": {"at_xy": [-0.7, 1.3]}, "p4": {"at_xy": [-1.9, 3.3]}}
    r = PB.ship_as_drawn(p, m, {"p1": "a tall wooden mast", "p4": "a small green cabin on deck"})
    assert r == {"turned": True, "mast_x": -1.3}
    w = WP.build(p)
    assert before < 0 < named(w, "t_cabin")["base"][1]                          # (the cabin now ahead, as drawn)
    assert abs(named(w, "t_mast_1")["from"][1] - 1.3) < 0.01                    # (the mast where measured)


def test_a_cabin_drawn_on_the_ships_own_side_leaves_it_unturned():
    p = plan()
    r = PB.ship_as_drawn(p, {"p4": {"at_xy": [0, -3.0]}}, {"p4": "deckhouse"})
    assert r is None and p["parts"][0]["yaw_deg"] == 90


def test_no_ship_under_the_stage_no_change():
    p = plan()
    p["parts"][0]["at"] = [20, 0, -1]
    assert PB.ship_as_drawn(p, {"p1": {"at_xy": [0, 1]}}, {"p1": "mast"}) is None


def test_the_ships_cabin_takes_its_drawn_colour(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (200, 100), (120, 100, 80))
    im.paste(Image.new("RGB", (60, 40), (38, 51, 38)), (20, 20))           # the green cabin
    im.paste(Image.new("RGB", (10, 100), (90, 60, 40)), (50, 0))            # a mast in front of it
    f = tmp_path / "d.png"
    im.save(f)
    col = PB.drawn_colour(f, [0.1, 0.2, 0.4, 0.6], [[0.25, 0.0, 0.3, 1.0]])
    assert col == "#263326"
    p = plan()
    PB.ship_as_drawn(p, {"p4": {"at_xy": [-1.9, 3.3]}}, {"p4": "a small cabin"}, {"p4": col})
    w = WP.build(p)
    cab = named(w, "t_cabin")
    assert w["materials"][cab["material"]]["color"] == "#263326"
