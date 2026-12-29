"""12-29: whom a shot of the plan shows (a talk shot has no staging rows, only its "who"): what decides whether a
cut elsewhere was the people going there, and who is present on a visit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import from_plan as FP


def test_shown_in():
    assert FP.shown_in({"people": [{"name": "Peter"}, {"name": ""}, "x"], "who": ["John", 3]}) == {"Peter", "John"}
    assert FP.shown_in({"kind": "talk", "who": ["Peter"]}) == {"Peter"}
    assert FP.shown_in({"kind": "quiet", "people": [], "who": []}) == set()


if __name__ == "__main__":
    test_shown_in()
    print("ok")
