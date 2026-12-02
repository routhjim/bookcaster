"""A baby (a look's age under two) is drawn, checked and sized as a baby (11-29: "a boy of about 0" was drawn a
child of six standing in a wrap, passed its sheet's age check because 0 counted as no age, and was staged as a
small standing figure)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "assets" / "scenes")]

from tts_reader import video  # noqa: E402
import stature  # noqa: E402

BABY = "a girl of about 0, no facial hair, a tuft of red hair, rosy face, grey eyes, wrapped in a yellow blanket"


def test_a_baby_is_told_from_a_child_by_the_looks_age():
    assert video.is_infant(BABY) and video.is_infant("a boy of about 1, fair hair")
    assert not video.is_infant("a girl of about 2, fair hair") and not video.is_infant("a foal of about 0, brown")
    assert not video.is_infant("a woman, grey hair")


def test_a_babys_sheet_asks_for_a_baby_lying_down():
    t = video.sheet_prompt(BABY, "ink and wash")
    assert "a newborn baby girl, only weeks old, a tuft of red hair" in t and "lying on its back" in t
    assert "of about 0" not in t and "facial hair" not in t and "full length, standing" not in t and "never standing" in t
    one = video.sheet_prompt("a boy of about 1, fair hair", "ink and wash")
    assert "a baby boy of about one year, fair hair" in one
    # everyone else's sheet keeps its words (its file is named by their hash)
    child = video.sheet_prompt("a girl of about 7, fair hair", "ink and wash")
    assert "full length, standing. a girl of about 7, fair hair." in child and "baby" not in child


def test_a_babys_sheet_is_checked_as_a_baby(monkeypatch):
    import flow3d
    import remake_chapter as R
    asked = []

    def judge(q):
        asked.extend(q)
        return {x["id"]: {"infant": "No, a child of about six"} if "infant" in x["ask"] else {"age": "30", "gender": "woman"}
                for x in q}
    monkeypatch.setattr(R, "vl_batch", judge)
    items = [({"id": "ref_a", "path": "a.png"}, {"name": "A", "age": 0.0, "gender": "woman", "infant": True}),
             ({"id": "ref_b", "path": "b.png"}, {"name": "B", "age": 30.0, "gender": "woman"})]
    fails = flow3d._sheet_verdicts(items)
    assert list(fails) == ["ref_a"] and fails["ref_a"] == ["age: reads older, look a tiny baby"]
    assert list(asked[0]["ask"]) == ["infant"]
    monkeypatch.setattr(R, "vl_batch", lambda q: {x["id"]: {"infant": "Yes"} for x in q})
    assert flow3d._sheet_verdicts(items[:1]) == {}


def test_a_newborn_is_a_newborns_length():
    assert stature.scale("a girl of about 0, red hair") == round(0.29 * stature.CHILD_DERATE, 3)
    assert stature.scale("a boy of about 1, fair hair") == round(0.43 * stature.CHILD_DERATE, 3)     # (median heights, derated, 12-02)
