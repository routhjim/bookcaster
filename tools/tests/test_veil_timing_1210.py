"""A shot's look: the first-described clothes a moment before, the look before a change in the shot it happens in
(the user, 12-10: Helen should start veiled and raise her veil, not put one on)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "scenes"))
import wardrobe as WD  # noqa: E402

ROWS = [{"t": 152.0, "id": "veiled"}, {"t": 187.1, "id": "unveiled"}]


def test_she_is_veiled_before_the_line_that_names_the_veil():
    assert WD.at_shot(ROWS, 130.4)["id"] == "veiled"
    assert WD.at_shot(ROWS, 60.0) is None


def test_the_shot_she_raises_it_in_opens_veiled_and_the_next_is_unveiled():
    assert WD.at_shot(ROWS, 187.1)["id"] == "veiled"
    assert WD.at_shot(ROWS, 191.4)["id"] == "unveiled"


def test_a_first_row_has_nothing_before_it_to_open_in():
    assert WD.at_shot(ROWS[:1], 152.5)["id"] == "veiled"
