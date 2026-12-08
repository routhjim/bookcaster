"""12-07: a drawn doorway's dark beyond is the drawing's own picture of it, laid on its leaf as a drawn window's is on
its pane: every doorway was one flat black board in its keys. One with no picture stays dark.
Run: python tools/tests/test_doorway_picture_1207.py"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", ""):
    sys.path.insert(0, str(A / sub))
import place_build as PB  # noqa: E402
import world_parts as WP  # noqa: E402

room = {"kind": "room", "name": "r", "size_m": [4.0, 7.0, 2.2],
        "doors": [{"side": "north", "at_m": 0.5, "width_m": 1.2, "height_m": 2.0, "material": PB.DOORWAY_DARK,
                   "picture": "/tmp/doorway_0.png", "nits": 20.0},
                  {"side": "east", "at_m": 0.0, "width_m": 1.0, "height_m": 2.0, "material": PB.DOORWAY_DARK}]}
w = WP.build({"schema": WP.SCHEMA, "stage_m": [4, 7, 2.2], "ground": [{"material": "earth"}], "parts": [room]})
mats = {k: v for k, v in w["materials"].items() if k.startswith("pane_r_door_")}
assert len(mats) == 1, list(w["materials"])
m = next(iter(mats.values()))
assert m["texture"] == "/tmp/doorway_0.png" and m["nits"] == 20.0 and abs(m["width_m"] - 1.2) < 1e-6 \
    and abs(m["height_m"] - 2.0) < 1e-6 and abs(m["u0"] - (0.5 - 0.6)) < 1e-6, m
assert PB.DOORWAY_NITS[0] < PB.DOORWAY_NITS[1] < 300
print("ok a drawn doorway shows the drawing's picture of what lies beyond")
