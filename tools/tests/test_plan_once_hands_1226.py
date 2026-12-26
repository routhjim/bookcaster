"""A person is listed once in a shot, and a song's passage keeps a thing in a hand in at most half of its shots of
people (shot_flow._twice_faults, _hands_faults). Run: python tools/tests/test_plan_once_hands_1226.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import shot_flow as SF  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print("PASS" if cond else "FAIL", name)


def shot(start, *people, kind="quiet"):
    return {"kind": kind, "start": start, "people": [{"name": n, "holds": h} for n, h in people]}


two = [shot(0, ("Old Finn", "the rope line"), ("Old Finn", "")), shot(3, ("Old Finn", ""), ("Cook", ""))]
f = SF._twice_faults(two)
check("a name listed twice in a shot is a fault", len(f) == 1 and f[0].startswith("shot 1 lists Old Finn 2 times"))
check("two different people are none", not SF._twice_faults(two[1:]))
check("a talk shot with nobody listed is none", not SF._twice_faults([{"kind": "talk", "start": 0}]))

all_held = [shot(0, ("Old Finn", "lantern")), shot(3, ("Old Finn", "lantern")), shot(6, ("Old Finn", "mug")),
            shot(9, ("Old Finn", "mug"))]
f = SF._hands_faults(all_held)
check("a thing in a hand in every shot is a fault", len(f) == 1 and f[0].startswith("4 of this passage's 4 shots")
      and "at most 2" in f[0] and "shots 1, 2, 3, 4" in f[0])
half = [shot(0, ("Old Finn", "lantern")), shot(3, ("Old Finn", "")), shot(6, ("Old Finn", "mug")),
        shot(9, ("Old Finn", "nothing"))]
check("half of the shots is within the rule", not SF._hands_faults(half))
check("one shot with a thing in a hand is fine", not SF._hands_faults([shot(0, ("Cook", "the loaf"))]))
check("two of two is a fault, one of two is not", SF._hands_faults(all_held[:2]) and not SF._hands_faults(half[:2]))
talk = [dict(shot(0, kind="talk")), shot(3, ("Old Finn", "lantern")), dict(shot(6, kind="talk")), shot(9, ("Cook", ""))]
check("talk shots are not counted", not SF._hands_faults(talk))
placed = [dict(shot(0, ("Old Finn", "holding a lantern")), placed=[{"name": "Old Finn", "holds": ""}]),
          dict(shot(3, ("Old Finn", "a lantern")), placed=[{"name": "Old Finn", "holds": ""}])]
check("the composed shot's hands are the ones counted", not SF._hands_faults(placed))
sf = SF._song_faults(all_held, 12.0)
check("a song's passage gets the hands fault", any("have a thing in someone's hand" in x for x in sf))

sys.exit(0 if ok else 1)
