"""A place's drawing is asked whether it has room for what its story does there (scenes/concept.py room_needs,
room_asks, room_for). 12-07: the quarters' first drawing had one two-tier bunk for three people who lie down there;
found only once its set was built, it cost 75 minutes of stopped staging and four rebuilds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import concept as C  # noqa: E402

shots = [
    [{"name": "Daven Iru", "pose": "lying", "at": "the bunk bed"}, {"name": "Lio", "pose": "lying on his back", "at": "on the cot"}],
    [{"name": "Daven Iru", "pose": "lying", "at": "the bunk bed"}],
    [{"name": "Daven Iru", "pose": "sitting", "at": "edge of bunk"}, {"name": "Sena", "pose": "standing", "at": "toward camera"},
     {"name": "Lio", "pose": "standing", "at": "behind Sena"}],
    [{"name": "Sena", "pose": "standing", "at": "by the door"}, {"name": "Sena", "pose": "in flight, wings spread", "at": ""}],
    [{"name": "Sena", "pose": "standing", "at": "by the door"}],
]
n = C.room_needs(shots, "none")
assert (n["lying"], n["sitting"], n["people"], n["crowd"]) == (2, 1, 3, ""), n
at = {(e["pose"], e["at"]): e for e in n["at"]}
assert at[("lying", "the bunk bed")]["shots"] == 2 and ("lying", "on the cot") in at
assert ("standing", "by the door") in at                      # two shots stand there
assert ("standing", "toward camera") not in at                # one standing shot is not asked about
assert not any("Sena" in e["at"] for e in n["at"])            # a place said by another person asks nothing of the room
assert n["at"][0]["at"] in ("the bunk bed", "by the door")    # the most used first
print("ok a story's needs of a place are read from its plan")

q = C.room_asks(n)
assert "lying" in q and "floor" in q and "sitting" not in q, q.keys()
assert "bunk bed" in q["lying"][0] and "2" in q["lying"][0]
assert not C.room_asks(C.room_needs([[{"name": "A", "pose": "standing", "at": "toward camera"}]]))
print("ok its needs make their questions")

seen = {}


def ask(items):
    seen.update(items[0]["ask"])
    return {"room": {k: ("No. The only sleeping place is a bunk bed." if ("lies down" in v or "lie down" in v) else
                         "" if "floor" in v else "Yes. It is there.") for k, v in items[0]["ask"].items()}}


r = C.room_for("x.png", n, ask)
assert all(v.startswith(C.ROOM_HEAD) for v in seen.values())
assert len(r["lacks"]) == 3 and all("bunk" in w or "bed" in w for w in r["lacks"]), r["lacks"]
assert r["asked"]["floor"]["ok"]                                # no answer is not a no
assert C.room_for("x.png", {"at": []}, ask) == {"lacks": [], "asked": {}}
print("ok a drawing without a place to lie for each is said to lack them")
