"""`bookcaster dress`: what the film's maker asks of a place reaches its art director and redraws its drawing."""
import sys
import tempfile
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "scenes"))
import dress as DR  # noqa: E402
import world_sheet as WS  # noqa: E402


def test_what_is_asked_of_a_place_is_kept_by_its_names_words():
    with tempfile.TemporaryDirectory() as td:
        b = Path(td)
        assert DR.read(b) == [] and DR.for_place(b, "Baker Street Sitting Room") == ""
        DR.write(b, [{"place": "Sitting Room", "words": "the desk on the right side of the room"},
                     {"place": "Bedroom", "words": "a wash stand by the window."}])
        assert DR.for_place(b, "Baker Street Sitting Room") == "the desk on the right side of the room."
        assert DR.for_place(b, "Baker Street Bedroom") == "a wash stand by the window." and DR.for_place(b, "Study") == ""
        DR.write(b, [])
        assert not (b / "dress.json").exists()


def test_the_art_director_is_told_what_the_maker_asks():
    spec = {"place": "Baker Street Sitting Room", "kind": "sitting_room", "room": "A sitting room with a desk by the fire."}
    p = WS.prompt(spec, asked="the desk on the right side of the room, an armchair drawn up by the fire.")
    assert "What the film's maker asks of this place" in p and "an armchair drawn up by the fire." in p
    assert "maker asks" not in WS.prompt(spec)


def test_a_new_direction_draws_the_place_again():
    src = (A / "story_keys.py").read_text()
    assert "if asked == asked_was and sheet_kept(png, js," in src and '(["--asked", asked] if asked else [])' in src


if __name__ == "__main__":
    for n_, f_ in list(globals().items()):
        if n_.startswith("test_"):
            f_()
    print("ok")
