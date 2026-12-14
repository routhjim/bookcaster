"""A world plan's part given a size in another form is built, and one that cannot be built is named in the fault
(tools/assets/sets/world_parts.py build, _one_size). A rock's size given as [w, d, h] failed the build with a bare
TypeError three asks running, and a ship's deck was built without its world (a whole ship stood on it, 12-14)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import world_parts as WP  # noqa: E402


def plan(size):
    return {"schema": "world/1", "stage_m": [10, 10, 8], "ground": [{"name": "g", "material": "earth", "z_m": 0}],
            "parts": [{"kind": "rock", "name": "boulder", "at": [8, 0, 0], "size_m": size}]}


def test_a_rock_sized_as_a_list_is_built_at_its_largest():
    a = WP.build(plan([1.2, 0.8, 0.6]))
    b = WP.build(plan(1.2))
    ball = lambda w: next(s for s in w["structure"] if s.get("name") == "boulder")  # noqa: E731
    assert ball(a)["diameter_m"] == ball(b)["diameter_m"] == 1.2


def test_a_part_that_cannot_be_built_is_named_with_what_it_was_given():
    with pytest.raises(ValueError) as e:
        WP.build(plan("big"))
    assert 'part "boulder" (rock)' in str(e.value) and '"size_m": "big"' in str(e.value)


def test_a_rock_sized_every_way_is_that_shape_not_a_ball_of_its_largest():
    w = WP.build(plan([150, 25, 4]))
    rock = next(s for s in w["structure"] if s.get("name") == "boulder")
    assert rock["size_m"] == [150, 25, 4]
