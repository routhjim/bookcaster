"""What a person holds or wears is held near the engine's frame in a key (redraw/guides.py things_mask).

12-16: a mug stood upright in a closed hand in the frame and every key painted the hand empty. The engine now says
where each held or worn thing is (its placed box), the guides mark it in the frame where the frame's depth is the
thing's own, and the painter starts those pixels at a lower strength (qwen_image init "keep").
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")           # (the guides tool runs in its own environment)
pytest.importorskip("torch")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "redraw"))
sys.path.insert(0, str(HERE.parent / "assets" / "scenes"))
import framing  # noqa: E402
import guides as G  # noqa: E402

W, H = 1152, 640
CAM = {"position": [0.0, -3.0, 1.5], "target": [0.0, 0.0, 1.3], "focal_mm": 50.0}
MUG = {"person": "a", "asset": "mug", "center": [0.2, 0.0, 1.2], "half_m": [0.06, 0.045, 0.05]}


def depth(cm):
    return np.full((H, W), float(cm), np.float32)


def test_a_held_thing_is_marked_where_it_stands_in_the_frame():
    q = framing.project(CAM, MUG["center"], (W, H))
    m = G.things_mask([MUG], CAM, depth(q[2] * 100.0), W, H)
    assert m is not None and m[int(q[1] * H), int(q[0] * W)] == 255
    ys, xs = np.nonzero(m)
    assert 20 < xs.max() - xs.min() < 120 and 20 < ys.max() - ys.min() < 120      # the thing and a little round it
    assert m[10, 10] == 0


def test_what_stands_before_it_is_not_marked():
    q = framing.project(CAM, MUG["center"], (W, H))
    assert G.things_mask([MUG], CAM, depth(q[2] * 100.0 - 80.0), W, H) is None    # a mast before the mug


def test_nothing_held_or_behind_the_camera_gives_no_mask():
    assert G.things_mask([], CAM, depth(300.0), W, H) is None
    behind = dict(MUG, center=[0.0, -6.0, 1.2])
    assert G.things_mask([behind], CAM, depth(300.0), W, H) is None
