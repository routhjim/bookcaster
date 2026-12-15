"""A world in the open whose land was cut back to the stage's edge on its water's side has that edge moved in to where
its drawing shows it, just past the outermost thing standing on the ground that way, and the vessels alongside move
with it (tools/assets/sets/place_build.py shore_as_drawn). A harbour's pilings, drawn at the water, stood 6 m inland on
a plain of cobbles at the stage's edge cut, 12-14."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402

L = 6000.0


def plan():
    return {"stage_m": [14, 14, 10],
            "ground": [{"name": "quay", "material": "stone", "z_m": 0, "extent_m": L, "center": [-(L / 2 - 7), 0.0]},
                       {"name": "water", "material": "water", "z_m": -1.5}],
            "parts": [{"kind": "ship", "name": "brig", "at": [9.6, 7.0, -1.0], "length_m": 12},
                      {"kind": "barrel", "name": "b", "at": [-3, 1, 0]}]}


def measured(*xs, raised=()):
    m = {f"p{i}": {"at_xy": [x, 2.0]} for i, x in enumerate(xs)}
    m.update({f"h{i}": {"at_xy": [x, 2.0], "at_z": 2.0} for i, x in enumerate(raised)})
    return m


def test_the_shore_moves_in_to_the_drawn_posts_and_the_ship_with_it():
    p = plan()
    r = PB.shore_as_drawn(p, measured(-4.0, 0.5, 1.9, raised=(5.0,)))       # (a hung lantern far out: not ground)
    assert r["way"] == "x" and abs(r["edge_m"] - 2.5) < 1e-6 and r["ships"] == ["brig"]
    q = p["ground"][0]
    assert abs(q["center"][0] + q["extent_m"] / 2 - 2.5) < 0.01                  # (the land ends at the shore)
    assert abs(p["parts"][0]["at"][0] - (9.6 - (7 - 2.5))) < 0.01                 # (as far off the quay as before)
    assert p["parts"][1]["at"] == [-3, 1, 0]


def test_too_few_things_or_none_nearer_leave_the_stage_edge():
    p = plan()
    assert PB.shore_as_drawn(p, measured(1.0)) is None
    assert PB.shore_as_drawn(p, measured(6.8, 6.9)) is None
    assert p["ground"][0]["center"] == [-(L / 2 - 7), 0.0]


def test_the_shore_leaves_land_behind_the_people():
    p = plan()
    r = PB.shore_as_drawn(p, measured(-3.0, -2.5))
    assert r["edge_m"] == PB.SHORE_KEEP_M


def test_a_world_with_no_water_or_no_cut_is_left():
    p = plan()
    p["ground"] = [p["ground"][0]]
    assert PB.shore_as_drawn(p, measured(0, 1)) is None
    p = plan()
    p["ground"][0].pop("center")
    assert PB.shore_as_drawn(p, measured(0, 1)) is None


def test_a_ships_deck_as_wide_as_the_stage_is_not_a_shore():
    p = plan()
    p["ground"][0].update(extent_m=14.0, center=[0.0, 0.0])
    assert PB.shore_as_drawn(p, measured(0.5, 1.0)) is None and p["ground"][0]["extent_m"] == 14.0


def test_a_ship_alongside_lies_where_the_drawing_has_its_ship_and_the_others_beyond():
    p = plan()
    p["parts"].insert(1, {"kind": "ship", "name": "sloop", "at": [8.0, 14.0, -1.0], "length_m": 10})
    m = measured(0.5, 1.9)
    m["ship"] = {"at_xy": [-2.0, 6.7], "_drawn_xy": [-2.0, 11.0], "_vessel": True}
    PB.shore_as_drawn(p, m)
    brig, sloop = p["parts"][0]["at"], p["parts"][1]["at"]
    assert abs(brig[1] - (11.0 + 12 / 2 * PB.SHIP_DRAWN_END)) < 0.01             # (the nearer, where drawn)
    assert sloop[1] - 5 >= brig[1] + 6 + PB.SHIP_APART_M - 0.01                 # (the other moored beyond it)



def test_a_ground_slab_of_the_plan_is_cut_back_to_the_drawn_shore():
    p = plan()
    p["parts"].append({"kind": "block", "name": "cobblestone quay", "at": [0, 0, -0.5], "size_m": [20, 10, 0.5]})
    p["parts"].append({"kind": "block", "name": "crate stack", "at": [0, 0, 0], "size_m": [20, 1, 1]})
    r = PB.shore_as_drawn(p, measured(0.5, 1.9))
    quay, crates = p["parts"][-2], p["parts"][-1]
    assert r["slabs"] == ["cobblestone quay"]
    assert abs(quay["at"][0] + quay["size_m"][0] / 2 - r["edge_m"]) < 0.01 and abs(quay["at"][0] - quay["size_m"][0] / 2 + 10) < 0.01
    assert crates["size_m"][0] == 20


def test_a_ship_the_drawing_measures_no_place_for_lies_before_the_eye():
    # (12-15: moored where the plan wrote it, a harbour's only ship lay beside and behind its drawing's eye)
    p = plan()
    p["parts"][0]["at"] = [9.6, -7.0, -1.0]
    PB.shore_as_drawn(p, measured(-4.0, 0.5, 1.9))
    at = p["parts"][0]["at"]
    assert abs(at[1] - 6 - (PB.SHIP_AHEAD_M - PB.OPEN_EYE_BACK_M)) < 0.01      # (its near end 2 m before the eye)
    p = plan()                                                                 # (one already ahead stays)
    PB.shore_as_drawn(p, measured(-4.0, 0.5, 1.9))
    assert p["parts"][0]["at"][1] == 7.0
