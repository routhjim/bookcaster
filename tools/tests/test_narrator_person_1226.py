"""A person of the book's own look list is that person whatever they are called (12-26: a poem's lead, listed as
"The Narrator" with no voice-cast entry, was nobody, got no LoRA and no figure)."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import registry as RG


def book(chars, cast=None):
    d = Path(tempfile.mkdtemp())
    (d / "work" / "video").mkdir(parents=True)
    (d / "work" / "video" / "look.json").write_text(json.dumps({"characters": chars}))
    if cast is not None:
        (d / "book.cast.json").write_text(json.dumps({"characters": cast}))
    return RG.Book(d)


def test_a_person_called_the_narrator_is_themselves():
    R = book({"The Narrator": "a man of 35", "The Bird": "a black bird"})
    assert R.person("The Narrator") == "The Narrator"
    assert R.same("The Narrator", "The Narrator")
    assert R.person("Narrator") == "The Narrator"         # (the plan's shorter spelling)
    assert R.person("narrator") == "The Narrator"


def test_the_voice_narrator_is_still_the_cast_one():
    R = book({"John Watson": "a doctor", "Holmes": "a detective"}, {"Watson": {"same_as": "narrator"}})
    assert R.person("narrator") == "John Watson" and R.person("I") == "John Watson"


def test_no_narrator_person_is_nobody():
    R = book({"Mary": "a woman"})
    assert R.person("narrator") is None and R.person("I") is None and R.person("me") is None


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
