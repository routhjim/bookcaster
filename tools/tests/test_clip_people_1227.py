"""A clip's head count is held against its own opening picture: nobody new in a place with a crowd or in a shot of no
one, and no fault for what the opening picture already shows (mannequin_flow.fight_clip_ok, clip_people_most).
Run: python tools/tests/test_clip_people_1227.py"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mannequin_flow as MF  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print("PASS" if cond else "FAIL", name)


M = MF.clip_people_most
check("the shot's own number where the opening picture has no more", M(2, "2") == 2 and M(3, "two? 2") == 3)
check("a shadow counted from the first frame on is no fault", M(1, "2") == 2)
check("a crowd's shot is held to its opening picture, within one", M(None, "6") == 7 and M(3, "8") == 9)
check("a shot of no one is held to no one", M(None, "0") == 0)
check("a few uncounted people are held exactly", M(None, "3") == 3)
check("nothing known, nothing held", M(None, "") is None and M(None, None) is None)
check("no first count: the shot's number", M(2, "") == 2)

# the whole check, the vision judge and ffmpeg stood in for
counts = {}
fake = types.ModuleType("characters")
fake.vl_ask = lambda items: {it["id"]: {"whole": "yes", "count": counts.get(it["id"], counts["*"])} for it in items}
fake._yes = lambda v: str(v or "").lower().startswith("yes")
sys.modules["characters"] = fake


class _R:
    stdout = "4.0"


def _run(cmd, **kw):
    if cmd[0] == "ffmpeg":
        Path(cmd[-1]).write_bytes(b"x")
    return _R()


MF.subprocess = types.SimpleNamespace(run=_run)
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    mp4 = Path(td) / "c.mp4"
    counts = {"0.0": "6", "*": "6", "3.8": "9"}
    f = MF.fight_clip_ok(mp4, None)
    check("a crowd's clip that gains people is faulted", f == ["9 people, not 7, at 3.8 s"])
    counts = {"0.0": "6", "*": "7"}
    check("a crowd counted one more or less is not", MF.fight_clip_ok(mp4, None) == [])
    counts = {"0.0": "2", "*": "2"}
    check("one person and a shadow, the same all through: no fault", MF.fight_clip_ok(mp4, 1) == [])
    counts = {"0.0": "0", "*": "0", "2.8": "1"}
    check("someone walking into a shot of no one is faulted", MF.fight_clip_ok(mp4, None) == ["1 people, not 0, at 2.8 s"])
    counts = {"0.0": "3", "*": "3", "1.8": "4"}
    check("a fourth among three is faulted as before", MF.fight_clip_ok(mp4, 3) == ["4 people, not 3, at 1.8 s"])
print("all passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
