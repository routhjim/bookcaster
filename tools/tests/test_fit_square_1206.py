"""12-06: a thing the room's measure has against a wall is fitted square to that wall. Turned to fill an outline
half hidden by the hearth, the forge's bench stood at 55 degrees to its back wall, a metre out from it, beside the
hearth it is drawn behind. Run: python tools/tests/test_fit_square_1206.py"""
import math
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("img3d", "sets", ""):
    sys.path.insert(0, str(A / sub))
import numpy as np  # noqa: E402
import sheet_fit as SF  # noqa: E402

walls = {"left": -3.0, "right": 3.0, "back": 5.0}
rng = np.random.default_rng(1)
pts = rng.uniform([-1.0, 3.8, 0.0], [0.6, 4.3, 0.9], (400, 3))          # a bench's seen points, out from the back wall
ext = np.array([1.8, 1.0, 0.8])
y, flat, deep = SF.yaws_for(ext, pts, walls)
assert len(y) == SF.YAWS and flat is None and deep is None
assert SF.SQUARE_TO_WALL is False               # (off: rooms are built square to the eye whatever their drawing's turn)
y, flat, deep = SF.yaws_for(ext, pts, walls, "back")
assert len(y) == SF.YAWS and flat is None and deep is None
SF.SQUARE_TO_WALL = True
y, flat, deep = SF.yaws_for(ext, pts, walls, "back")
assert [round(math.degrees(a)) for a in y] == [0, 90, 180, 270] and flat is None and deep is None
SF.SQUARE_TO_WALL = False
# (a flat thing on a wall keeps its own two faces)
thin = np.array([1.2, 0.05, 0.9])
on = rng.uniform([-0.5, 4.9, 1.0], [0.5, 4.98, 1.8], (400, 3))
y, flat, deep = SF.yaws_for(thin, on, walls, "back")
assert len(y) == 2 and flat == "back"
assert SF.AGAINST == {"north": "back", "west": "left", "east": "right"}
print("ok a thing against a wall stands square to it")

# square as the model's own footprint lies: a long box turned 30 degrees in its file
b = rng.uniform([-0.9, -0.25, 0.0], [0.9, 0.25, 0.8], (3000, 3))
assert SF.straight(b) == 0.0
t = SF.turned(b, math.radians(30))
a0 = math.degrees(SF.straight(t))
assert abs(a0 - 60) <= 2, a0                       # (turned 60 more it lies square again)
r = SF.turned(t, math.radians(a0))
assert min(np.ptp(r[:, 0]), np.ptp(r[:, 1])) < 0.56
print("ok square as its own footprint lies")

# a thing fitted a little over another's top stands on it
out = {"desk": {"xy": [0.0, 1.0], "z": 0.0, "yaw_deg": 90.0, "size_m": [0.9, 1.2, 0.69]},
       "lamp": {"xy": [-0.4, 0.9], "z": 0.79, "yaw_deg": 0.0, "size_m": [0.2, 0.2, 0.6]},
       "clock": {"xy": [2.0, 3.0], "z": 1.5, "yaw_deg": 0.0, "size_m": [0.3, 0.2, 0.4]},
       "sword": {"xy": [0.0, 1.0], "z": 0.75, "yaw_deg": 0.0, "size_m": [0.1, 0.02, 0.9], "at_wall": "back"}}
assert SF.sit(out) == {"lamp": "desk"} and out["lamp"]["z"] == 0.69 and out["clock"]["z"] == 1.5 and out["sword"]["z"] == 0.75
out["lamp"].update(xy=[0.0, 1.55], z=0.79)                    # (turned a quarter, the desk reaches 0.45 that way: off it)
assert SF.sit(out) == {} and out["lamp"]["z"] == 0.79
print("ok a thing over another's top stands on it")

# end for end: the turn that looks more like the drawing, where both fill the outline
t30 = {"yaw": math.radians(30), "iou": 0.83, "like": -0.05, "score": 0.8}
t210 = {"yaw": math.radians(210), "iou": 0.79, "like": 0.2, "score": 0.78}
assert SF.front_back(t30, [t30, t210]) is t210
assert SF.front_back(t30, [t30, dict(t210, iou=0.6)]) is t30            # (it does not fill the outline)
assert SF.front_back(t30, [t30, dict(t210, like=0.0)]) is t30           # (no more like it)
assert SF.front_back(t30, [t30, dict(t210, yaw=math.radians(120))]) is t30
print("ok turned end for end where it looks more like the drawing")
