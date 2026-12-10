"""A place phrase the plan sent to the rug or the floor goes to the drawn thing it names (12-10: "by the window" was
the sitting room's rug, and Helen, risen from the window seat, stood mid-room by the camera)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "sets"))
sys.path.insert(0, str(HERE.parent / "assets"))
import place_build as PB  # noqa: E402

SP = {"pieces": [{"id": "p1", "kind": "sofa", "look": "sofa"}, {"id": "p5", "kind": "rug", "look": "dark rug"},
                 {"id": "w2", "kind": "work_piece", "look": "window seat, of timber"},
                 {"id": "s1", "kind": "work_piece", "look": "Ornate fireplace with burning fire"}],
      "named_places": {"by the window": "p5", "by the mantelpiece": "p5", "in the left doorway": "p5",
                       "on the sofa by the window": "p1", "toward the centre of the picture": "floor",
                       "on the rug": "p5"}}


def test_phrases_on_the_rug_go_to_the_drawn_thing_they_name():
    n = PB.named_to_drawn(SP)["named_places"]
    assert n["by the window"] == "w2" and n["by the mantelpiece"] == "s1"


def test_what_names_no_drawn_thing_or_the_rug_itself_stays():
    n = PB.named_to_drawn(SP)["named_places"]
    assert n["in the left doorway"] == "p5" and n["on the rug"] == "p5"
    assert n["toward the centre of the picture"] == "floor" and n["on the sofa by the window"] == "p1"
