"""place_spec.settle_beasts: a cast creature named in the place's shots is not counted again as a place animal, and a
stable keeps its donkey. (12-03: the stable spec gave sheep x3 + "dog" beside Old Eli's Dog, and no donkey.)
Run: python tools/tests/test_settle_beasts_1203.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
from scenes.place_spec import settle_beasts

shots = [{"setting": "Old Eli's Dog lies curled beside the barrel", "people": []},
         {"people": [{"name": "Mary"}], "action": "Mary rocks the baby"}]
names = {"Mary", "Old Eli's Dog", "The Shepherd"}
b = settle_beasts(["sheep", "sheep", "sheep", "dog"], "Stable (inside)", shots, names)
assert sorted(b) == ["donkey", "sheep", "sheep", "sheep"], b
# the cast creature not in this place: the place's own dog stays
assert "dog" in settle_beasts(["dog"], "Stable (inside)", [{"people": []}], names)
# a donkey already there is not doubled; plurals match
assert settle_beasts(["donkeys", "ox"], "The Old Barn", [], names).count("donkey") == 0
assert settle_beasts([], "Stable yard", [], names) == []
assert settle_beasts([], "The Byre", [], names) == ["cow"]
assert settle_beasts(None, "Kitchen", [], names) == []
assert len(settle_beasts(["sheep"] * 9, "Stable", [], names)) == 8
print("ok")
