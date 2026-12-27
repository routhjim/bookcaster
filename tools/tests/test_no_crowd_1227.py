"""A place the story has nobody in but the people it names stands no crowd and words none: its set sheet's crowd line
is then the scene's own people said again (assets/sets/place_build.py crowd_line, with_crowd)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in ("scenes", "sets", "places", "redraw", ""):
    sys.path.insert(0, str(HERE.parent / "assets" / d))
import place_build as PB  # noqa: E402

BASE = {"kind": "hall", "size": "large", "period": "georgian", "crowd": "two herdsmen in wool, two robed elders",
        "pieces": [], "_room_m": [8.0, 12.0, 4.0]}


def test_nobody_else_there_means_no_crowd_line_and_no_figures():
    none = dict(BASE, _crowd_size="none")
    assert PB.crowd_line(none) == ""
    assert not [p for p in PB.with_crowd(none)["pieces"] if p["kind"] == "bystander"]


def test_a_place_not_asked_or_with_a_few_keeps_its_crowd():
    for sp in (BASE, dict(BASE, _crowd_size="few"), dict(BASE, _crowd_size="many")):
        assert PB.crowd_line(sp) and [p for p in PB.with_crowd(sp)["pieces"] if p["kind"] == "bystander"]


if __name__ == "__main__":
    test_nobody_else_there_means_no_crowd_line_and_no_figures()
    test_a_place_not_asked_or_with_a_few_keeps_its_crowd()
    print("PASS")
