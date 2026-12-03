"""12-02: a place's animals (its spec's "beasts": those its passage puts there and those such a place keeps) are
asked of the world plan by name and count, and asked again when left out, never failing the world. Made-up place."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", "sets", ""):
    sys.path.insert(0, str(A / sub))
import place_spec as PS  # noqa: E402
import world_plan as W  # noqa: E402

SPEC = {"place": "Byre (inside)", "kind": "cottage_room", "size": "small", "beasts": ["donkey", "goat", "goat"],
        "pieces": []}


def test_the_plan_is_told_the_animals_and_what_it_left_out():
    assert W.beasts_of(SPEC) == {"donkey": 1, "goat": 2}
    assert "1 donkey, 2 goat" in W.prompt(SPEC, None, "night")
    plan = {"parts": [{"kind": "beast", "name": "a grey donkey"}, {"kind": "beast", "name": "goats"}]}
    assert W.beasts_missing(plan, SPEC) == [("goat", 1)]
    assert W.beasts_missing({"parts": []}, dict(SPEC, beasts=[])) == []


def test_a_plan_without_its_animals_is_asked_again_and_then_built():
    good = {"schema": "world/1", "stage_m": [6, 5, 3], "ground": [{"name": "floor", "material": "earth", "z_m": 0,
                                                                   "extent_m": 3000}],
            "parts": [{"kind": "room", "name": "byre", "at": [0, 0, 0], "size_m": [6, 5, 3], "wall": "stone"},
                      {"kind": "lantern", "name": "lamp", "at": [-2, 2, 1.8]}], "spots": {}}
    asked = []

    def ask_(url, said, cache):
        asked.append(said)
        import json
        return json.dumps(good)
    plan, fl, n = W.write(SPEC, None, "night", "", None, log=lambda *a: None, ask_=ask_)
    assert plan is not None and fl == [] and n == W.MAX_ASKS
    assert any('more goat than the plan builds' in s for s in asked[1:])


def test_the_spec_lists_animals_plainly():
    assert any("beasts" in f for f in PS.validate(dict(SPEC, beasts="a donkey"), []))
    assert not any("beasts" in f for f in PS.validate(SPEC, []))
