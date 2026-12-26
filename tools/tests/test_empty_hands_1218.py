"""12-18 user: "the props in hands wording has gone too far, there doesn't need to be something in everyone's hands
every shot" (78% of the people in a song's shots held a thing, a third of them a thing the shot never used), and a
singer whose key had empty hands gripped a rope by the end of his talk clip. The director is told when a hand holds a
thing, the talk words say nothing new comes in, and a talk clip is asked whether its end holds what its start lacks."""
import sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
import shot_flow as S

fails = []
def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)

r = S.SHOT_RULES
check("the director is told when a thing is in a hand", "EMPTY HANDS" in r and "only while its holder is using it" in r)
# 12-25, the user: "I don't think this is just for songs": every film's director decides where each held thing is
check("... and decides shot to shot where each thing is, where the passage does not say",
      "WHERE EACH THING IS, YOUR DECISION" in r and "Put AWAY" in r and "Put DOWN" in r and "never in\n  two places" in r
      and "where the passage says" in r)
check("... and no longer to say what every hand holds", "Say what the hands hold" not in r and "say what each holds" not in r)
# four people scattered over a deck (foreground table, back wall, far side): 8 of 11 wide shots lost someone
check("a shot's people stand together", "ONE GROUP" in r and "one view holds them all" in r)
check("the passage's end names only what is still in use", "what each one holds" not in r)
check("a song's people are not shown by what they hold", "with what they hold" not in S.SONG_RULES
      and "holding what" not in S.SONG_RULES)
check("the talk words end on nothing new", S.NOTHING_NEW.strip().endswith("no new thing comes into the picture."))
src = (HERE.parent / "shot_flow.py").read_text()
check("... in a person's talk prompt", 'No text anywhere in the picture.{NOTHING_NEW}")' in src)

import characters as CH
d = Path(tempfile.mkdtemp(prefix="hands_"))
mp4 = d / "talk-000119_s0.mp4"
import subprocess
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=160x90:d=2:r=24", str(mp4)], check=True)
asked = []
def fake(ans):
    def f(items):
        asked.extend(items)
        return {x["id"]: {k: ans for k in x["ask"]} for x in items}
    return f
CH.vl_ask = fake("Yes")
fa = S.MF.new_thing_faults(mp4)
check("a thing in the hands at the end is a fault", fa == ["a thing in the hands at the end that the start does not have"], fa)
check("the judge sees the start beside the end", len(asked) == 1 and len(asked[0].get("images") or []) == 2
      and all(Path(p).exists() for p in asked[0]["images"]), asked)
CH.vl_ask = fake("No")
check("none: no fault", S.MF.new_thing_faults(mp4) == [])
check("a clip that cannot be read is no fault", S.MF.new_thing_faults(d / "missing.mp4") == [])
# --- a passage whose staging lost named people is asked once more ----------------------------------------------------
import json
bk = Path(tempfile.mkdtemp()); sd_ = bk / "work" / "video" / "01_song" / "shots"; sd_.mkdir(parents=True)
eg = bk / "work" / "video" / "engine" / "ship_deck"; eg.mkdir(parents=True)
(eg / "keys.json").write_text(json.dumps([
    {"shot": "quiet-00m43s-000433", "key": True, "staging_miss": ["b " + S.NOT_SEEN, "a thing covers 20% of the frame"]},
    {"shot": "action-00m47s-000475", "key": True, "staging_miss": ["b's shins pass through the bench"]},
    {"shot": "quiet-01m06s-000666", "key": True, "staging_miss": ["c " + S.NOT_SEEN]},
    {"shot": "talk-00m41s-000415", "key": True}]))
check("the passage's shots that lost a named person", S.staged_lost(sd_, 35.0, 51.6) == ["quiet-00m43s-000433"],
      S.staged_lost(sd_, 35.0, 51.6))
check("another passage's are not its own", S.staged_lost(sd_, 51.6, 66.6) == [], S.staged_lost(sd_, 51.6, 66.6))
check("... the end is the next passage's start", S.staged_lost(sd_, 51.6, 68.5) == ["quiet-01m06s-000666"])
check("a book never staged: nothing", S.staged_lost(Path(tempfile.mkdtemp()) / "a" / "b" / "shots", 0, 999) == [])
(eg / "keys.json").write_text("{not json")
check("a report that cannot be read: nothing", S.staged_lost(sd_, 0, 999) == [])
sp_ = (HERE.parent / "assets" / "scenes" / "speakers.py").read_text()
check("the words are the staging's own", S.NOT_SEEN in sp_)
src_ = (HERE.parent / "shot_flow.py").read_text()
check("asked once: the answer that comes back is marked", 'not got.get("regrouped")' in src_ and '"regrouped": True' in src_)
sys.exit(1 if fails else 0)

