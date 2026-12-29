"""A key's words for the size of its shot follow what the frame shows: a person the frame cuts off below is not "full
length, feet on the ground" (tools/assets/redraw/redraw.py kind_of). So told of a man shown from the thighs up, the
drawing stood a second, whole man beside him: two of the one singer in a harbour's keys, 12-15."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import redraw as RD  # noqa: E402


def shot(*boxes, kind="full"):
    return {"kind": kind, "people": {k: {"box": b} for k, b in zip("abcd", boxes)}}


def test_a_person_cut_off_below_is_a_medium_shot():
    assert RD.kind_of("s01_quiet", shot([0.35, 0.378, 0.6, 1.0])) == "medium"
    assert RD.kind_of("s01_quiet", shot([0.35, 0.378, 0.6, 1.0], [0.7, 0.5, 0.75, 0.7])) == "medium"


def test_a_whole_small_person_is_wide_and_a_sliver_at_the_edge_does_not_count():
    assert RD.kind_of("s01_quiet", shot([0.4, 0.35, 0.5, 0.9])) == "wide"
    assert RD.kind_of("s01_quiet", shot([0.4, 0.35, 0.5, 0.9], [0.0, 0.8, 0.1, 1.0])) == "wide"
    assert RD.kind_of("s01_quiet", shot()) == "wide"
    assert RD.kind_of("close_a", shot([0.35, 0.378, 0.6, 1.0])) == "close"


def test_a_whole_person_whose_feet_touch_the_lower_edge_is_not_cut():
    # (a temple court, 12-28: the box 0.44-1.0, the head 0.43-0.50: eight heads tall, a whole standing man)
    whole = {"kind": "full", "people": {"a": {"box": [0.486, 0.44, 0.646, 1.0],
                                              "joints2d": {"head_top": [0.536, 0.43, False], "chin": [0.536, 0.5, True]}}}}
    assert RD.kind_of("s01_action", whole) == "wide"
    cut = {"kind": "full", "people": {"a": {"box": [0.35, 0.378, 0.6, 1.0],
                                            "joints2d": {"head_top": [0.47, 0.38, True], "chin": [0.47, 0.55, True]}}}}
    assert RD.kind_of("s01_action", cut) == "medium"


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
    print("all passed")
