"""A drawn thing that is the bigger thing a piece is part of is not the piece (12-10: the sitting room's fender took
the fireplace's box and the fireplace was built nowhere)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import concept as C  # noqa: E402

KINDS = json.loads((HERE.parent / "assets" / "places" / "piece_kinds.json").read_text())["kinds"]


def test_a_fender_is_not_the_fireplace_it_stands_in():
    p = {"id": "w5", "kind": "fender", "look": "fender, of iron; Victorian England"}
    assert C.part_of_bigger(p, {"name": "Ornate fireplace with burning fire"}, KINDS) == "fireplace"


def test_a_thing_of_the_pieces_own_name_is_the_piece():
    p = {"id": "p2", "kind": "armchair", "look": "Dark-upholstered Victorian armchair with carved arms"}
    assert C.part_of_bigger(p, {"name": "Upholstered wingback armchair"}, KINDS) is None
    f = {"id": "w5", "kind": "fender", "look": "fender, of iron"}
    assert C.part_of_bigger(f, {"name": "Brass fender"}, KINDS) is None


def test_a_thing_of_a_like_size_is_left_to_the_judge():
    p = {"id": "s9", "kind": "chair", "look": "chair, black leather and wood"}
    assert C.part_of_bigger(p, {"name": "Small round side table"}, KINDS) is None


def test_papers_are_not_the_desk_they_lie_on():
    p = {"id": "p6", "kind": "papers", "look": "papers, loose sheets"}
    if C._kind_volume("papers") > 0:
        assert C.part_of_bigger(p, {"name": "Wooden writing desk with papers"}, KINDS) in ("writing_desk", "desk")
