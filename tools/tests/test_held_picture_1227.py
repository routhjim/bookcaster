"""Three shots running of one picture in one framing are a fault; the same people shown in another framing, a talk
shot or a cutaway between, or only two such shots, are not (shot_flow._held_faults).
Run: python tools/tests/test_held_picture_1227.py"""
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


def shot(framing="wide", picture="Ann sits by the stove; Bo stands at the door", place="Kitchen", kind="quiet"):
    return {"kind": kind, "place": place, "framing": framing, "picture": picture}


f = SF._held_faults([shot(), shot(), shot(), shot()])
check("four of one picture running: one fault naming them", len(f) == 1 and f[0].startswith("shots 1 to 4"))
check("two running are let be", SF._held_faults([shot(), shot()]) == [])
check("another framing each time is no fault", SF._held_faults([shot(), shot("medium"), shot(), shot("close")]) == [])
check("a cutaway between breaks the run", SF._held_faults([shot(), shot(), shot(place="The Mill", picture="a mill"),
                                                          shot(), shot()]) == [])
check("a talk shot between breaks the run", SF._held_faults([shot(), shot(), shot(kind="talk"), shot(), shot()]) == [])
check("talk shots are not counted", SF._held_faults([shot(kind="talk")] * 4) == [])
check("a later run is found too", len(SF._held_faults([shot("medium"), shot(), shot(), shot()])) == 1)
print("all passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
