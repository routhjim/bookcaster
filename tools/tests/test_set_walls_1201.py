"""12-01: a pen's walls are the pen's own (its model has them), and no wall is made as a prop. Made-up plans only."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", ""):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402

SPEC = {"pieces": [{"id": "p1", "kind": "landmark", "look": "Animal pen, low rectangular enclosure of stone"}]}
PLAN = {"stage_m": [8, 8, 3], "parts": [
    {"kind": "block", "name": "animal_pen_west_wall", "at": [-2, 0, 0], "size_m": [0.5, 6, 1], "material": "stone"},
    {"kind": "block", "name": "shelter_boulder", "at": [-3, 2, 0], "size_m": [2.5, 2, 1.8], "material": "stone"},
    {"kind": "block", "name": "dry_stone_wall", "at": [3, 0, 0], "size_m": [0.5, 5, 1], "material": "stone"},
    {"kind": "block", "name": "low_bank", "at": [3, 2, 0], "size_m": [0.4, 3.0, 0.6], "material": "earth"},
    {"kind": "barrel", "name": "water_barrel", "at": [1, 1, 0]}]}


def test_a_pieces_own_parts_are_left_to_its_model():
    names = [p["name"] for p in PB.own_parts(SPEC, PLAN)["parts"]]
    assert "animal_pen_west_wall" not in names and "shelter_boulder" in names and "water_barrel" in names


def test_no_wall_is_made_as_a_prop():
    pieces, _ = PB.world_props({}, PB.own_parts(SPEC, PLAN), records=[])
    looks = " ".join(p["look"] for p in pieces)
    assert "wall" not in looks and "low_bank" not in looks
    assert "shelter_boulder" in looks and "water_barrel" in looks
