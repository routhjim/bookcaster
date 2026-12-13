"""A key is the engine's frame and the people's LoRAs: its words say who is in it, nothing of the place (12-13)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import redraw as R

PPL = [("a", [0.3, 0.2, 0.7, 1.0], 5.0, "standing", 5.0, "left")]
CAST = {"a": {"noun": "man", "trigger": "chr_x", "wear": "a wool tunic"}}


def test_plain_says_who_and_not_the_place():
    p = R.plain_prompt("medium", PPL, CAST, None, None, False, "warm watercolor")
    assert "chr_x" in p and "wool tunic" in p and "watercolor" in p
    for w in ("The room:", "standing there", "In this shot", "What is built here"):
        assert w not in p


def test_plain_is_the_default():
    assert R.PLAIN
