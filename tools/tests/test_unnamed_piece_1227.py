"""A made piece nobody named goes by its look's first words whatever its number, and the preflight asks for a rebuild
only for one with no look either (assets/redraw/setfacts.py things, assets/scenes/preflight.py words_why)."""
import json
import sys
import tempfile
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A / "redraw"), str(A / "scenes"), str(A / "sets"), str(A)]
import setfacts as SF  # noqa: E402
import preflight as PF  # noqa: E402

fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


with tempfile.TemporaryDirectory() as td:
    d = Path(td) / "s"
    d.mkdir()
    fx = [{"asset": "none_a", "name": n, "position": [i, 0.0], "look": look}
          for i, (n, look) in enumerate([("work_piece", "iron kettle, black iron; long ago"),
                                         ("work_piece_3", "milking stool, of pale wood"),
                                         ("work_piece_s12", "reed basket, woven; long ago"),
                                         ("work_piece_s13", "")])]
    (d / "spec.json").write_text(json.dumps({"fixtures": fx, "props": [], "structure": {}, "size_m": [6, 6, 3]}))
    th = {t["name"]: t for t in SF.things(str(d))}
    check("the first by its look", th["work_piece"]["words"].startswith("the iron kettle"))
    check("a numbered one by its look", th["work_piece_3"]["words"].startswith("the milking stool"))
    check("one found in the drawing by its look", th["work_piece_s12"]["words"].startswith("the reed basket"))
    why = PF.words_why(str(d), list(th.values()))
    check("only the one with no look is asked to be built again", len(why) == 1 and why[0].startswith("1 piece"))

print("FAILED: " + ", ".join(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
