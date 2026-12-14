"""12-13 a set's pieces as big as their place allows: a ship near the people is moved, not left out; a thing the
world already builds is the world's even when the drawing has its picture; a landmark with no size is as big as
its drawing shows it; a piece larger than its place is the place itself, not a thing in it."""
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1] / "assets"
for p in ("sets", "scenes", ""):
    sys.path.insert(0, str(T / p))
import place_build as PB
import world_parts as WP
import world_plan as W


def test_a_ship_in_the_peoples_middle_is_moved_out():
    ship = {"kind": "ship", "name": "moored sailing vessel", "length_m": 8, "beam_m": 3, "masts": 1, "cabin": True,
            "sails": "furled", "at": [-4, 3, 1.2], "yaw_deg": 0}
    plan = {"schema": WP.SCHEMA, "stage_m": [14, 14, 12], "parts": [ship]}
    did = W.settle(plan)
    assert any("moored sailing vessel" in d for d in did)
    sol = WP.build({"schema": WP.SCHEMA, "parts": plan["parts"]})["solids"]
    assert not any(W._in_solid([0.0, 0.0], s, W.clear_r(plan)) for s in sol)


def test_a_drawn_landmark_is_as_big_as_its_drawing_says():
    spec = {"_sheet_shows": ["Central mast with rope lashings; 1; near, centre; ~12 m tall; wood, brown.",
                             "Coiled heaving rope; 1; near, left deck; ~1 m; fibre, tan.",
                             "Hanging rigging ropes and lines; many; near; ~5-8 m each; fibre, tan."],
            "pieces": [{"id": "p6", "kind": "landmark", "look": "A thick hemp rope coiled in a flake on the deck"},
                       {"id": "p1", "kind": "landmark", "look": "A tall wooden mast rising through the deck"},
                       {"id": "p9", "kind": "landmark", "look": "A well", "longest_m": 2.0},
                       {"id": "p2", "kind": "barrel", "look": "a rope barrel"}]}
    got = {p["id"]: p for p in PB.said_sizes(spec)["pieces"]}
    assert got["p6"]["longest_m"] == 1.0 and got["p1"]["longest_m"] == 12.0
    assert got["p9"]["longest_m"] == 2.0 and "longest_m" not in got["p2"]


def test_a_piece_larger_than_its_place_is_the_place_itself():
    spec = {"kind": "cockpit", "_room_m": [4.98, 8.64, 3.0],
            "pieces": [{"id": "p1", "kind": "spacecraft"}, {"id": "p3", "kind": "pilot_seat"}],
            "named_places": {"in the cockpit of the craft": "p1", "in the seat": "p3"}}
    rec = {"p1": {"size_m": [8.0, 12.0, 3.5]}, "p3": {"size_m": [1.3, 1.3, 1.6]}}
    sp, big = PB.larger_than_the_place(spec, rec)
    assert big == ["p1"] and [p["id"] for p in sp["pieces"]] == ["p3"]
    assert sp["named_places"] == {"in the cockpit of the craft": "floor", "in the seat": "p3"}
    rec["p1"]["size_m"] = [3.0, 12.0, 3.5]                  # (long, but it fits turned: a thing in it)
    assert PB.larger_than_the_place(spec, rec)[1] == []
    assert PB.larger_than_the_place(dict(spec, kind="outdoors"), {"p1": {"size_m": [30, 30, 3]}})[1] == []


def test_what_the_world_builds_is_the_worlds_even_with_a_drawn_picture():
    plan = {"schema": WP.SCHEMA, "stage_m": [12, 10, 14],
            "parts": [{"kind": "ship", "name": "sailing trawler", "length_m": 22, "beam_m": 6, "masts": 1,
                       "at": [0, 0, 0]}]}
    spec = {"_solid_world": plan, "pieces": [
        {"id": "p1", "kind": "landmark", "look": "A tall wooden mast rising through the deck", "source": "/x.png"}]}
    assert "p1" in PB.solid_marks(spec)
