"""A piece's own name in a picture's words (sets/place_layout.py own_name): every thing a room took from its drawing
was "the work piece" in its keys' words, the stable's clay oil lamp "the lantern" (12-07)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import place_layout as L  # noqa: E402

N = L.own_name
assert N({"kind": "work_piece", "look": "red tapestry, fabric, dark red; Roman Judea, c. 4 BC"}) == "red tapestry"
assert N({"kind": "work_piece", "look": "Amphora: tall, narrow-necked clay jar"}) == "amphora"
assert N({"kind": "work_piece", "look": "a control stick, of steel"}) == "control stick"
assert N({"kind": "landmark", "look": "Lamp post; iron"}) == "lamp post"
assert N({"kind": "lantern", "look": "Oil lamp: small, open clay dish with a wick"}) == "oil lamp"
assert N({"kind": "bench", "look": "Bench: a simple seat"}) == ""                 # (its kind's own name)
assert N({"kind": "cradle", "look": "manger, a rectangular wooden feeding trough"}) == ""       # (no colon: its look)
# (12-20: a name ends where the look goes on to describe the thing - "of", "with" - so only what comes before counts)
assert N({"kind": "work_piece", "look": "a long low thing of many words that names nothing at all, grey"}) == "long low thing"
assert N({"kind": "work_piece", "look": "a long low grey battered heavy old weathered thing, grey"}) == ""
assert N({"kind": "work_piece", "look": "x", "called": "the anvil"}) == "the anvil" and N({"kind": "work_piece"}) == ""
print("ok a piece's own name")
