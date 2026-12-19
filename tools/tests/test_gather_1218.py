"""12-18: a song's director stood four people across a 14 m deck in 13 shots (and, told to stand them together, did
it again); of the shots whose people stood over 5 m apart, 14 of 17 were keyed with someone out of the frame. The
staging now steps the far ones in beside the others (from_plan.gather)."""
import math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import from_plan as FP

fails = []
def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)

ROOM = [14.0, 7.4, 20.0]
def spread(pos, who, moved):
    p = {k: moved.get(k, pos[k]) for k in who}
    return max(math.dist(p[a], p[b]) for a in who for b in who)

# the deck's opening shot as it was staged: the cook by the provisions on the far right, 10.3 m from the fiddler
pos = {"a": [5.95, 1.4], "b": [-1.9, 3.15], "c": [-0.593, 2.451], "d": [-4.35, 2.2]}
got = FP.gather([["a", "b", "c", "d"]], pos, set(), [], ROOM, False)
check("the one far from the rest steps in", list(got) == ["a"], got)
check("... to within reach of every other", spread(pos, "abcd", got) <= 2 * FP.GROUP_REACH_M and
      all(math.dist(got["a"], pos[k]) <= FP.GROUP_REACH_M + 2.6 for k in "bcd"), got)
check("... and not onto anyone", all(math.dist(got["a"], pos[k]) >= 0.5 for k in "bcd"), got)
check("... the three who stood together stay", not set(got) & set("bcd"))
# people within reach of each other: nobody moves (a shot the staging held as it was)
near = {"a": [0.0, 0.0], "b": [2.5, 0.5], "c": [-1.5, 2.5], "d": [1.0, 3.0]}
check("a group within one view is left as it stands", FP.gather([["a", "b", "c", "d"]], near, set(), [], ROOM) == {})
# someone seated far off stays seated: the others come to them
got = FP.gather([["a", "b"]], {"a": [-5.0, 0.0], "b": [4.0, 0.0]}, {"b"}, [], ROOM)
check("who sits stays: the other one comes", list(got) == ["a"] and math.dist(got["a"], [4.0, 0.0]) <= FP.GROUP_REACH_M, got)
check("two who cannot move are left", FP.gather([["a", "b"]], {"a": [-5.0, 0.0], "b": [4.0, 0.0]}, {"a", "b"}, [], ROOM) == {})
# a shot of one, and people the shot does not show, are nobody's business
check("a shot of one moves nobody", FP.gather([["a"], []], pos, set(), [], ROOM) == {})
check("who is not in the shot stays", FP.gather([["b", "c"]], pos, set(), [], ROOM) == {})
# two shots of one group: the second is judged from where the first left them
got = FP.gather([["b", "a"], ["a", "d"]], pos, set(), [], ROOM)
p2 = {k: got.get(k, pos[k]) for k in pos}
check("each shot of the group holds its people", math.dist(p2["a"], p2["b"]) <= FP.GROUP_REACH_M
      and math.dist(p2["a"], p2["d"]) <= FP.GROUP_REACH_M, got)
# the one the shot is about stays when the others can come to them
got = FP.gather([["a", "b"]], {"a": [-5.0, 0.0], "b": [4.0, 0.0]}, set(), [], ROOM)
check("of two, the other comes to the one the shot is about", list(got) == ["b"], got)
# a creature among them: nobody is gathered to it, and who steps in stays out of its reach
bp = {"a": [-6.0, 0.0], "b": [0.0, 0.0], "x": [5.0, 0.0]}
check("nobody is gathered to a creature", FP.gather([["a", "x"]], bp, {"x"}, [], ROOM, beasts={"x": 4.5}) == {})
got = FP.gather([["b", "a", "x"]], {"a": [-6.0, 0.0], "b": [3.0, 0.0], "x": [5.0, 3.0]}, {"x"}, [], ROOM, beasts={"x": 2.0})
check("who steps in keeps the creature's reach clear", list(got) == ["a"] and
      math.dist(got["a"], [5.0, 3.0]) >= 2.0 + FP.PERSON_GAP_M - 1e-6, got)
# who only stands there steps in, a thing held idle before the chest or not; who acts stays
check("someone holding a thing idle is at ease", FP.at_ease(FP.HOLD_POSE, None) and FP.at_ease(None, None))
check("someone at an act is not", not FP.at_ease(FP.WORK_ACTIONS[0], None) and not FP.at_ease(None, FP.WORK_ACTIONS[0]))
# two within reach of the one, on either side of them, but 6 m from each other: one of them steps in too
got = FP.gather([["a", "b", "c"]], {"a": [0.0, 0.0], "b": [3.0, 0.0], "c": [-3.0, 0.0]}, set(), [], ROOM)
p3 = {"a": [0.0, 0.0], "b": [3.0, 0.0], "c": [-3.0, 0.0], **got}
check("no two of a shot's people are left out of each other's reach", got and spread(p3, "abc", {}) <= FP.GROUP_REACH_M, got)
check("a player and one who raises a thing step in as well", FP.at_ease(FP.PLAY_ACTIONS[0]) and FP.at_ease(FP.RAISE_ACTIONS[0]))
sys.exit(1 if fails else 0)
