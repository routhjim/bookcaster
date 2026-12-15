"""A bird of the plan is built as a bird: a body along its heading, a tail, a head with a beak, two legs
(tools/assets/sets/world_parts.py _bird). Built as the four-legged animal, a quay's gulls stood on their pilings as
pairs of pale balls on four pegs, 12-15."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import world_parts as WP  # noqa: E402


def built(part):
    p = {"schema": WP.SCHEMA, "stage_m": [14, 14, 10], "ground": [{"name": "g", "material": "stone", "z_m": 0}],
         "parts": [part]}
    return [s for s in WP.build(p)["structure"] if str(s.get("name", "")).startswith(part["name"])]


def test_a_gull_is_a_bird_and_a_dog_a_beast():
    g = built({"kind": "beast", "name": "gull", "at": [2, 2, 1.5], "yaw_deg": 45, "height_m": 0.4})
    assert [s["name"] for s in g] == ["gull", "gull_tail", "gull_head", "gull_beak", "gull_leg", "gull_leg"]
    d = built({"kind": "beast", "name": "dog", "at": [-2, 2, 0], "height_m": 0.6})
    assert len([s for s in d if s["name"] == "dog_leg"]) == 4
    big = built({"kind": "beast", "name": "great bird", "at": [0, 3, 0], "height_m": 3.0})     # (no bird's size)
    assert len([s for s in big if s["name"].endswith("_leg")]) == 4
