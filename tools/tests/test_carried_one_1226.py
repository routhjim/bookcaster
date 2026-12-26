"""A thing carried from place to place is one thing: the book's first look and size of it are every place's
(story_keys.book_things). Run: python tools/tests/test_carried_one_1226.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import story_keys as SK  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print("PASS" if cond else "FAIL", name)


with tempfile.TemporaryDirectory() as td:
    f = Path(td) / "engine" / "carried_things.json"
    harbour = [{"id": "h1", "kind": "hand_thing", "longest_m": 0.3, "look": "a squat iron lantern"}]
    got = SK.book_things(f, ["lantern"], harbour)
    check("the first place's look stands as written", got == harbour)
    check("and is kept for the book", json.loads(f.read_text())["lantern"]["look"] == "a squat iron lantern")
    deck = [{"id": "h1", "kind": "hand_thing", "longest_m": 0.12, "look": "an earthenware mug"},
            {"id": "h2", "kind": "hand_thing", "longest_m": 0.45, "look": "a white tin drum of a lantern"}]
    got = SK.book_things(f, ["a mug", "the lantern"], deck)
    check("a later place's lantern is the first one's", got[1]["look"] == "a squat iron lantern" and got[1]["longest_m"] == 0.3)
    check("its id and kind are the place's own", got[1]["id"] == "h2" and got[1]["kind"] == "hand_thing")
    check("a thing new to the book keeps its words", got[0]["look"] == "an earthenware mug")
    cabin = [{"id": "h1", "kind": "hand_thing", "longest_m": 0.2, "look": "a dark soot-stained mug"}]
    got = SK.book_things(f, ["His  Mug"], cabin)
    check("his mug is the mug", got[0]["look"] == "an earthenware mug" and got[0]["longest_m"] == 0.12)
    check("the place's own list is not changed", cabin[0]["look"] == "a dark soot-stained mug")
    f.write_text("not json")
    got = SK.book_things(f, ["lantern"], [dict(harbour[0], look="a brass lantern")])
    check("an unreadable record starts again", got[0]["look"] == "a brass lantern"
          and json.loads(f.read_text())["lantern"]["look"] == "a brass lantern")
    check("names", SK.thing_key("The last warm loaf") == "last warm loaf" and SK.thing_key("theatre glasses") == "theatre glasses")

sys.exit(0 if ok else 1)
