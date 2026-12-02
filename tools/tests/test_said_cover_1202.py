"""12-02: the fields' "dry barley and wheat stalks covering the ground" were drawn as a bare yard, read as bare
earth, and built bare (scenes/world_land.py said_cover, lay(said=...))."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "scenes")]

import world_land as WL  # noqa: E402


def test_the_words_name_a_cover():
    assert WL.said_cover("an open field with dry barley and wheat stalks covering the ground") == "dry grass"
    assert WL.said_cover("a meadow by the river") == "short grass"
    assert WL.said_cover("stubble after the harvest") == "dry grass"
    assert WL.said_cover("a rocky desert") is None


def _read():
    return {"land": [{"row": r, "col": c, "cover": "bare earth" if r != "middle" or c != "left" else "stones",
                      "thick": "thin", "lies": "level", "also": "nothing"}
                     for r in WL.ROWS for c in WL.COLS], "horizon": 0.35}


def test_bare_parts_near_and_middle_take_the_said_cover():
    plan = {"name": "fields", "stage_m": [14, 14], "parts": [], "ground": [{"name": "earth", "material": "earth"}]}
    out = WL.lay(plan, _read(), cols={}, said="dry barley fields")
    covers = {p["name"]: p for p in out["parts"] if p.get("kind") == "cover"}
    assert covers["cover_near_centre"]["form"] == "grass" and covers["cover_near_centre"]["thick"] == "thick"
    assert "cover_middle_left" not in covers or covers["cover_middle_left"]["form"] == "stones"
    assert not any(n.startswith("cover_far") and p["form"] == "grass" for n, p in covers.items())


def test_no_words_no_change():
    plan = {"name": "fields", "stage_m": [14, 14], "parts": [], "ground": [{"name": "earth", "material": "earth"}]}
    out = WL.lay(plan, _read(), cols={})
    assert not any(p.get("form") == "grass" for p in out["parts"])
