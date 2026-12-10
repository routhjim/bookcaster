"""An outfit that covers the face is drawn covered on its sheet (12-10: Helen's veiled sheet showed her face bare)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tts_reader import video as V  # noqa: E402

VEILED = {"id": "mourning dress veiled", "dress": "Black mourning dress, face covered by a thick black veil"}
BARE = {"id": "mourning dress unveiled", "dress": "Black mourning dress, face uncovered"}


def test_a_covered_face_is_drawn_covered_and_a_bare_one_as_before():
    pv = V.outfit_prompt("Helen", "a woman of about 30", VEILED, "photo")
    pb = V.outfit_prompt("Helen", "a woman of about 30", BARE, "photo")
    assert "over the whole face" in pv and "face filling the frame" not in pv
    assert "face filling the frame" in pb and "over the whole face" not in pb
