"""12-04: nothing looked for a place's drawn things in its built set (the study's rug was 3 cm across, its
clock and lamp black boxes, and the set was "ok"). Run: python tools/tests/test_set_seen_1204.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("scenes", ""):
    sys.path.insert(0, str(A / sub))
import concept as CO  # noqa: E402

things = CO.sheet_things(["desk; 1; centre; 1.5; wood", "rug; 1; centre; 1.8; wool", "Desk; 1; left",
                          "books; many; left and right"])
assert things == ["desk", "rug", "books"], things
said = {"0|0": "Yes", "0|1": "no", "1|0": "No.", "1|1": "no", "2|1": "yes"}
res = CO.set_seen(["a.png", "b.png"], things, lambda asks: {a["id"]: {"seen": said.get(a["id"], "")} for a in asks})
assert res["missing"] == ["rug"] and res["seen"] == {"desk": 1, "rug": 0, "books": 1}, res
assert CO.set_seen([], things, lambda a: {})["missing"] == things
print("ok")
