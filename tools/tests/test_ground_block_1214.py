"""A plan's solid named for the place's own ground (a quay, a pier, a deck) is no prop to make: it stays the plan's
plain slab (tools/assets/sets/place_build.py world_props). A 20 x 10 m block named "cobblestone quay" was made a 20 m
model, a grey shape filling the harbour's view, 12-14."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402


def test_a_ground_named_block_is_not_made_a_prop():
    plan = {"stage_m": [14, 14, 10], "parts": [
        {"kind": "block", "name": "cobblestone quay", "at": [0, 0, -0.5], "size_m": [20, 10, 0.5], "material": "stone"},
        {"kind": "block", "name": "stone pier", "at": [8, 0, -0.5], "size_m": [4, 12, 0.5]},
        {"kind": "barrel", "name": "wooden barrel", "at": [-5, 3, 0], "height_m": 0.8, "diameter_m": 0.6}]}
    found, _ = PB.world_props({"period_words": ""}, plan, records=[])
    looks = [f.get("look", "") for f in found]
    assert not any("quay" in w or "pier" in w for w in looks)
    assert any("barrel" in w for w in looks)
