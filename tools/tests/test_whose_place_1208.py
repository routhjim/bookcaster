"""The art director is told that a set shows whose place it is, and how large an indoor place is."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import world_sheet as WS  # noqa: E402


def test_the_set_shows_whose_place_it_is_and_its_size():
    p = WS.prompt({"place": "The King's Hall", "kind": "hall", "size": "large", "room": "A long timber hall."},
                  period="early medieval Northern Europe")
    assert "WHOSE place it is" in p and "Its size: large." in p and "seat of a king" in p
    q = WS.prompt({"place": "The Barley Fields", "kind": "outdoors", "size": "large", "room": "Fields."})
    assert "WHOSE place it is" in q and "Its size" not in q          # (the open has no walls to be large)


if __name__ == "__main__":
    test_the_set_shows_whose_place_it_is_and_its_size()
    print("ok")
