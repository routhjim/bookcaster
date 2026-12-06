"""12-06: a thing drawn alone from its cut is looked at for other things, and drawn again when one came with it. The
study's desk was drawn with the chair behind it and the forge's hearth with the bench before it, each shaped as one
model. Run: python tools/tests/test_alone_gate_1206.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import generate as G  # noqa: E402
import concept as CO  # noqa: E402

assert G.cut_of(["x", "--desc", "One single object, alone: desk, oak; 1883.", "--recipe", "cut", "--seed", "{seed}"]) == "desk"
assert G.cut_of(["x", "--desc", "desk", "--recipe", "sheet"]) == ""


class R:
    def __init__(self, rc):
        self.returncode = rc


calls = []
assert G.not_alone("d", "p.png", "desk", lambda a: (calls.append(a), R(1))[1])
assert "--alone" in calls[0] and calls[0][-1] == "desk"
assert not G.not_alone("d", "p.png", "desk", lambda a: R(0))
assert not G.not_alone("d", "p.png", "desk", lambda a: R(2))        # (not judged: the drawing stands)
assert "desk" in CO.ALONE_ASK.format(n="desk") and "yes or no" in CO.ALONE_ASK
print("ok a thing drawn with another is known")
