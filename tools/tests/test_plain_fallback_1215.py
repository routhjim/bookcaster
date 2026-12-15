"""A piece the set check finds unlike its drawing after its remake stands as a plain solid of its drawn size."""
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T / "assets"), str(T / "assets" / "sets")]
import story_keys as SK
import place_build as PB


def test_only_a_piece_already_remade_goes_plain():
    have = {"p3": "a flat ramp", "_picture": "x", "_kinds": {"p3": "landmark"}}
    bad = {"p3": {"name": "ramp"}, "s5": {"name": "coil"}}
    assert SK.plain_next(have, bad) == ["p3"]            # s5 gets its remake first
    assert SK.plain_next(dict(have, _plain=["p3"]), bad) == []


def test_the_solid_is_the_measured_shape():
    box = SK.plain_parts([0.9, 2.4, 0.08], "#7e715f")
    assert box[0]["shape"] == "box" and box[0]["size_m"] == [0.9, 2.4, 0.08] and box[0]["color"] == "#7e715f"
    pole = SK.plain_parts([0.3, 0.34, 1.5])
    assert pole[0]["shape"] == "pole" and pole[0]["to"][2] == 1.5 and "color" not in pole[0]
    assert SK.plain_parts([0.5, 0.5, 0.6])[0]["shape"] == "box"


def test_the_builder_marks_it_and_leaves_the_rest():
    ps = [{"id": "p3", "look": "a ramp; period"}, {"id": "p2", "look": "a post"}]
    out = PB.with_looks(ps, {"p3": "a flat ramp", "_plain": ["p3"]})
    assert out[0].get("_plain") and out[0]["look"] == "a ramp; period" and "_plain" not in out[1]
