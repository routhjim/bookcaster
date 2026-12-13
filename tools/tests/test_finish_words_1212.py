import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import world_plan as WP

SAID = ("Overhead, rough-hewn wooden beams span the ceiling. A clay amphora stands against the right wall. "
        "A small clay manger, rectangular and low, filled with straw, stands in the middle distance near the right wall. "
        "The walls are rough stone in grey and tan, the floor is packed earth covered in straw.")


def test_inside_finish_names_no_thing_of_its_own():
    f = WP.finish_words(SAID, True)
    assert "manger" not in f and "amphora" not in f
    assert "rough stone" in f and "beams" in f


def test_outside_keeps_last_sentence():
    assert WP.finish_words("A cart stands. The land is dry grass.", False) == "The land is dry grass."


def test_bed_named_by_its_look_twice_is_one_bed():
    spec = {"_lying_phrases": ["in the manger"], "pieces": [
        {"id": "p1", "kind": "cradle", "look": "manger, a rectangular wooden feeding trough for livestock, low",
         "phrases": ["in the manger"]}]}
    assert {"cradle", "manger", "trough"} <= WP.bed_nouns(spec)
    plan = {"parts": [{"name": "wooden trough"}, {"name": "stall partition"}]}
    assert WP.not_twice(plan, spec) == ["wooden trough"] and plan["parts"] == [{"name": "stall partition"}]


def test_drawn_beds_are_the_storys_one_bed():
    spec = {"_lying_phrases": ["in the manger"], "pieces": [
        {"id": "p1", "kind": "cradle", "look": "manger, a rectangular wooden feeding trough for livestock",
         "phrases": ["in the manger"]}]}
    drawn = [{"id": "s1", "name": "wooden bench", "of": "w9", "box": [0, 0, .1, .1]},
             {"id": "s6", "name": "wooden trough", "box": [.2, .5, .4, .7]},
             {"id": "s7", "name": "wooden trough", "box": [.6, .5, .8, .7]}]
    boxes = {}
    assert WP.bed_drawn_once(drawn, spec, boxes) == ["wooden trough"]
    assert [t["id"] for t in drawn] == ["s1", "s6"] and drawn[1]["of"] == "p1" and boxes["p1"] == [.2, .5, .4, .7]
