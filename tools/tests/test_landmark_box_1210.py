"""A standing thing of the open that no picture measured is asked for taller than wide: the layout stands it by that
box before it is made (a 12 m mast asked 12 x 7.2 m of a 14 x 7.4 m deck, and the deck's set failed, 12-10)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "places"))
sys.path.insert(0, str(HERE.parent / "assets"))
import pieces as P  # noqa: E402


def test_unmeasured_landmark_stands_taller_than_wide():
    r = P.generation_request({"kind": "landmark", "look": "A tall wooden mast rising from the deck", "longest_m": 12})
    w, d, h = r["want_m"]
    assert h == 12 and w == 6 and d < 7.4 / 2


def test_measured_landmark_keeps_its_picture_width():
    r = P.generation_request({"kind": "landmark", "look": "A stone warehouse", "longest_m": 12,
                              "_seen_size_m": [10.0, 6.0, 8.0]})
    assert r["want_m"][0] == 10.0 and r["want_m"][2] == 8.0
