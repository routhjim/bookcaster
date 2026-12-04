"""12-04: a room whose drawing shows no door was measured at the depth model's own metres (the study 8.5 m deep,
its desk 0.98 m tall). Its known things' own heights give its scale. Run: python tools/tests/test_kinds_scale_1204.py
(needs numpy)."""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "img3d"))
import concept_depth as CD  # noqa: E402

ks = {"writing_desk": [1.2, 0.65, 0.76], "bookcase": [1.1, 0.35, 2.0], "armchair": [0.85, 0.85, 1.0],
      "desk_chair": [0.5, 0.52, 0.9], "work_piece": [1, 1, 1], "rug": [2.4, 1.6, 0.02]}
th = {"a": {"kind": "writing_desk", "height": 0.98}, "b": {"kind": "bookcase", "height": 1.725},
      "c": {"kind": "armchair", "height": 1.095}, "d": {"kind": "desk_chair", "height": 1.097},
      "e": {"kind": "work_piece", "height": 3.0}, "f": {"kind": "rug", "height": 0.6}}
s = CD.kinds_scale(th, ks)
assert 0.8 < s < 0.9, s                        # (the middle of 0.78, 1.16, 0.91, 0.82; work pieces and rugs say nothing)
assert CD.kinds_scale({k: th[k] for k in ("a", "b")}, ks, 1.0) == 1.0          # (two voices are too few)
assert CD.kinds_scale({"a": {"kind": "writing_desk", "height": 0.1}, "b": th["b"], "c": th["c"]}, ks) > 0
print("ok")
# a back wall's turn from square to the eye, from its far points' line across the floor
import numpy as np  # noqa: E402
x = np.linspace(-2, 2, 400)
square = np.stack([x, np.full_like(x, 4.0), np.ones_like(x)], 1)
turned = np.stack([x, 4.0 + np.tan(np.radians(30)) * x, np.ones_like(x)], 1)
assert abs(CD.wall_yaw(square)) < 1 and abs(CD.wall_yaw(turned) - 30) < 3, (CD.wall_yaw(square), CD.wall_yaw(turned))
print("ok yaw")
