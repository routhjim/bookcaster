"""12-20 user: "there's almost no shots of people actually singing now". On a chorus ("ALL SING, led by The Captain")
the director left a group talk shot's "speaker" blank; the planner threw each out for a filler of the first of the
cast alone (13 of 63 shots of A Place for All Ashore). Who speaks in a talk shot is a fact of the sound: it is read
from the lines, never asked for. CPU only.
    ~/tts_reader/.venv/bin/python3 tools/tests/test_talk_voices_1220.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as S
fails = []
def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)

cast = ["The Captain", "Young Elsie", "Old Tom"]
lines = [(0.0, 3.0, "The Captain"), (3.0, 4.9, "The Captain"), (8.0, 10.0, "Young Elsie"), (10.0, 12.0, "Old Tom")]
def talk(start, speaker="", **k):
    return dict({"start": start, "kind": "talk", "speaker": speaker, "framing": "group"}, **k)
quiet = lambda start: {"start": start, "kind": "quiet"}

sh = [talk(0.0), quiet(3.0), talk(8.0, "The Captain"), talk(10.0, "Old Tom"), quiet(12.0)]
n = S._talk_voices(sh, 14.0, lines, cast)
check("a chorus shot with no speaker: the one who sings then", sh[0]["speaker"] == "The Captain", sh[0])
check("someone named who is silent then: the one heard", sh[2]["speaker"] == "Young Elsie", sh[2])
check("the right speaker is kept", sh[3]["speaker"] == "Old Tom" and n == 2, (sh[3], n))
check("the rule check then finds no speakerless talk shot",
      not any("without a" in f or "not speaking" in f for f in S._shot_faults({"shots": sh}, cast, 14.0, lines)),
      S._shot_faults({"shots": sh}, cast, 14.0, lines))

two = [talk(7.0), quiet(11.5)]                       # two voices in one shot: not ours to choose
S._talk_voices(two, 14.0, lines, cast)
check("two voices in the shot: left as written", two[0]["speaker"] == "", two)
none = [talk(5.0), quiet(7.5)]                       # nobody is heard: nothing to read
S._talk_voices(none, 14.0, lines, cast)
check("nobody heard: left as written (the rule check says so)", none[0]["speaker"] == "" and any(
    "without a" in f for f in S._shot_faults({"shots": none}, cast, 14.0, lines)), none)
check("starts that are not numbers: untouched", S._talk_voices([{"start": "x", "kind": "talk"}], 5.0, lines, cast) == 0)
sys.exit(1 if fails else 0)
