"""A close shot with none of the room's pieces in its frame is not told the room's list of what stands there: told
"standing there: a cradle (manger ...)" while looking away from it, the drawing put an empty manger behind the
speaker (12-13)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import redraw as R

ROOM = ("Indoors at night, a rustic stone stable interior, stone walls; standing there: a cradle (manger, a wooden "
        "feeding trough filled with straw); a bucket (a wooden bucket)")
PPL = [("a", [0.3, 0.2, 0.7, 1.0], 5.0, "standing", 5.0, "left")]


def test_no_pieces_in_frame_no_list():
    p = R.image_prompt("medium", PPL, "a tunic", ROOM, "chr_x")
    assert "manger" not in p and "bucket" not in p and "standing there" not in p
    assert "The room: Indoors at night, a rustic stone stable interior, stone walls." in p


def test_pieces_in_frame_named_from_the_frame():
    p = R.image_prompt("medium", PPL, "a tunic", ROOM, "chr_x", things="In the frame: the bucket on the left.")
    assert "manger" not in p and "standing there" not in p and "the bucket on the left" in p


def test_room_without_list_cut_at_colon_as_before():
    assert R.room_bare("A hall: a table; a chair", ":") == "A hall"
    assert R.room_bare("A hall: a table") == "A hall: a table"
