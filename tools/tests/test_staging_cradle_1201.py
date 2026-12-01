"""12-01: nobody sits in what a baby is laid in, and a place's unnamed people are not guessed. Made-up things."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "scenes"))
import place_spec as PS  # noqa: E402
import seating as SE  # noqa: E402


def test_what_a_baby_is_laid_in_is_never_a_seat():
    assert SE.not_a_seat({"piece_kind": "cradle", "seat": {}})
    small = {"seat": {}, "supports": [{"posture": "lying", "box": {"x_m": [-0.3, 0.3], "y_m": [-0.2, 0.2]}}]}
    bed = {"seat": {}, "supports": [{"posture": "lying", "box": {"x_m": [-0.7, 0.7], "y_m": [-1.0, 1.0]}}]}
    assert SE.not_a_seat(small) and not SE.not_a_seat(bed) and not SE.not_a_seat({"seat": {}})


def test_a_handful_of_others_is_not_guessed_where_nothing_says_they_are_there(monkeypatch, tmp_path):
    monkeypatch.setattr(PS, "ask", lambda url, text, cache: "few: some other herdsmen in wool")
    assert PS.crowd_size("Byre", {"crowd": "", "_director_crowd": ""}, "A byre.", "", tmp_path) == ("none", "")
    assert PS.crowd_size("Byre", {"crowd": "drovers", "_director_crowd": ""}, "A byre.", "", tmp_path)[0] == "few"
    monkeypatch.setattr(PS, "ask", lambda url, text, cache: "many: a market crowd")
    assert PS.crowd_size("Square", {"crowd": ""}, "A square.", "", tmp_path)[0] == "many"
