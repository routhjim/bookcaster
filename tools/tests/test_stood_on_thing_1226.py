"""An animal staged as a plain mesh stands on top of the thing of the set the staging pass says it is up on
(12-26: a bird "on the bust above the door" stood on the floor boards)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import from_plan as FP
import staging_pass as SP


def test_over_the_things_middle_at_its_top():
    t = {"name": "shelf", "kind": "fixture", "center": [1.0, 2.0, 1.5], "half": [0.3, 0.2, 0.25]}
    assert FP.on_top_of(t) == {"position": [1.0, 2.0], "z_m": 1.75}


def test_not_on_the_floor_or_a_mark():
    assert FP.on_top_of(None) is None
    assert FP.on_top_of({"name": "floor", "kind": "floor", "center": [0, 0], "half": [0, 0]}) is None
    assert FP.on_top_of({"name": "ford", "kind": "mark", "center": [0, 0, 0], "half": [0, 0, 0]}) is None


def test_the_pass_has_two_plain_answers():
    assert len(SP.ON_OPTS) == 2 and SP.ON_OPTS[0] != SP.ON_OPTS[1]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
