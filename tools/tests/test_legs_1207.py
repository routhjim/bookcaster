"""12-07: a made thing on legs has no leg that stops short of the floor, and no more than four its words did not
ask for (the study's desk, made with a fifth and sixth leg hanging under its middle; the user)."""
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "characters"))
import legs as LG  # noqa: E402

rng = np.random.default_rng(3)


def box(x0, x1, y0, y1, z0, z1, n=4000):
    return np.stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.uniform(z0, z1, n)], 1)


def table(extra=()):
    parts = [box(0, 1.2, 0, 0.7, 0.7, 0.78, 20000)]
    for x in (0.02, 1.1):
        for y in (0.02, 0.6):
            parts.append(box(x, x + 0.08, y, y + 0.08, 0, 0.7))
    return np.concatenate(parts + list(extra))


def test_a_table_on_four_legs_is_right():
    assert LG.legs(table()) == {"legs": 4, "hanging": 0, "feet": 4} and LG.fault(table()) == ""


def test_a_leg_that_stops_short_of_the_floor_is_a_fault():
    t = table([box(0.55, 0.63, 0.3, 0.38, 0.15, 0.7)])
    assert LG.legs(t)["hanging"] == 1 and "short of the floor" in LG.fault(t)


def test_more_than_four_legs_is_a_fault_unless_its_words_say_so():
    t = table([box(0.55, 0.63, 0.3, 0.38, 0, 0.7), box(0.55, 0.63, 0.02, 0.1, 0, 0.7)])
    assert LG.legs(t)["legs"] == 6 and "6 legs" in LG.fault(t) and LG.fault(t, "a long six-legged table") == ""


def test_a_thing_with_no_legs_is_not_judged():
    case = np.concatenate([box(0, 1, 0, 0.4, 0, 2, 30000)])
    assert LG.fault(case) == "" and LG.legs(case)["legs"] == 0
    light = np.concatenate([box(0, 1, 0, 0.4, 0.3, 0.5, 20000), box(0.1, 0.15, 0.1, 0.15, 0, 0.3),
                            box(0.5, 0.56, 0.2, 0.26, 0.12, 0.3)])
    assert LG.fault(light) == ""
