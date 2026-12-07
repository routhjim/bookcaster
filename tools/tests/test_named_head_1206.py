"""A story's piece the drawing does not show takes a drawn one's place only when that one is the same sort of thing
(its head noun in the drawn one's own first clause): the hall's bench "of plain oak" took the oak table's place and
the table was left out of the room (12-06)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets" / "sets"))
sys.path.insert(0, str(ROOT / "tools" / "assets"))
import place_build as PB  # noqa: E402


def swaps(pieces, unseen, named=None):
    sp = {"pieces": pieces, "named_places": named or {}}
    out = PB.named_as_drawn(sp, {"unseen": unseen})
    return {p["id"]: p["_drawn_as"] for p in out["pieces"] if p.get("_drawn_as")}


def main():
    assert PB._head("A long wooden bench of plain oak, no back, rough-hewn") == "bench"
    assert PB._head("manger, a rectangular wooden feeding trough for livestock") == "manger"
    assert PB._head("A dark blue sword of folded star-iron, a long double-edged blade") == "sword"
    assert PB._head("round table") == "table"
    hall = [{"id": "p2", "kind": "table", "_measured": True,
             "look": "A long plank table of rough oak, sturdy trestle legs, worn surface from use"},
            {"id": "p3", "kind": "bench", "phrases": ["on the bench"],
             "look": "A long wooden bench of plain oak, no back, rough-hewn, standing alongside the table"}]
    assert swaps(hall, ["p3"]) == {}, swaps(hall, ["p3"])
    stable = [{"id": "p1", "kind": "cradle", "phrases": ["in the manger"],
               "look": "manger, a rectangular wooden feeding trough for livestock, low to the ground"},
              {"id": "w2", "kind": "work_piece", "_measured": True, "look": "left manger trough, wood, brown."}]
    assert swaps(stable, ["p1"]) == {"p1": "w2"}, swaps(stable, ["p1"])
    forge = [{"id": "p7", "kind": "work_piece", "phrases": ["the sword"],
              "look": "A dark blue sword of folded star-iron, a long double-edged blade"},
             {"id": "p8", "kind": "work_piece", "_measured": True,
              "look": "A pair of old sword blades of dark iron, long and narrow, mounted on the wall"}]
    assert swaps(forge, ["p7"]) == {"p7": "p8"}, swaps(forge, ["p7"])
    print("ok")


if __name__ == "__main__":
    main()
