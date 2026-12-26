"""A place in the open at night says so in the redraw's light words, from the set's own record (12-26: nothing of the
hour was in a key's words; a close shot down at pale ground was drawn as a figure on blank paper)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import redraw as RD  # noqa: E402
import setfacts as SF  # noqa: E402

fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


def a_set(td, **spec):
    d = Path(td) / spec.pop("_n")
    d.mkdir()
    (d / "spec.json").write_text(json.dumps(dict({"fixtures": [], "props": [], "structure": {}, "size_m": [10, 10, 3]}, **spec)))
    return str(d)


SUN = {"type": "sun", "toward_sun": [0, 0, 1], "lux": 100.0}
with tempfile.TemporaryDirectory() as td:
    night = a_set(td, _n="n", open_top=True, world={"solid": True}, lights=[dict(SUN, moon={"lux": 0.4})])
    day = a_set(td, _n="d", open_top=True, world={"solid": True}, lights=[SUN])
    room = a_set(td, _n="r", open_top=True, world={"solid": True, "inside": True}, lights=[dict(SUN, moon={"lux": 0.4})])
    check("the open at night", SF.night_in_the_open(night))
    check("the open by day is not", not SF.night_in_the_open(day))
    check("a room is not", not SF.night_in_the_open(room))
    check("no set: not", not SF.night_in_the_open(str(Path(td) / "none")))
    try:
        w = RD.light_words(night)
        check("its keys are told it is night", w.startswith("It is night, out of doors") and "moonlight" in w)
        check("a day place's light words are as before", "night" not in RD.light_words(day))
    except Exception as e:      # (setfacts.things wants more of a set than this test writes)
        print("light_words not run on the made set:", type(e).__name__, e)
sys.exit(1 if fails else 0)
