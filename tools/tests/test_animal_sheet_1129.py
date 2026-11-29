"""An animal of the cast has an animal's sheet and is built as a creature, whatever kind it is."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts_reader import video as V  # noqa: E402
import remake_chapter as R  # noqa: E402

GOAT = "a goat of about 3, shaggy grey coat, short horns, wearing a red cord at the neck"
ORLA = "a woman of about 40, long black hair, tall, wearing a green wool dress"


def test_person_or_not():
    assert V.is_person(ORLA) and V.is_person("a tall, slim young man, wearing a goat-hair coat")
    assert not V.is_person(GOAT) and not V.is_person("a huge grey heron with a broken wing")
    assert V.look_noun(GOAT) == "goat" and V.look_noun("a huge grey heron with a broken wing") == "heron"


def test_sheet_words():
    a, p = V.sheet_prompt(GOAT, "ink"), V.sheet_prompt(ORLA, "ink")
    assert "one goat" in a and "no person" in a and "one person" not in a and GOAT.rstrip(".") in a
    assert p.startswith("Character sheet of one person") and "animal" not in p


def test_creature_rule():
    assert R.is_creature(GOAT) and not R.is_creature(ORLA) and not R.is_creature("")
