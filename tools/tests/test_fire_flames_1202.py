"""12-02: an open fire's glow was two balls one on the other; every key drew a white snowman by the fire. Its glow is
a low ember bed and tongues of flame (sets/world_parts.py fire)."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "sets")]

import world_parts as W  # noqa: E402


class _O:
    def __init__(self):
        self.balls, self.cones, self.poles, self.lights, self.solids = [], [], [], [], []

    def ball(self, name, c, d, mat, size=None, up=None):
        self.balls.append((name, c, d, mat, size))

    def cone(self, name, base, d, h, mat, up=None):
        self.cones.append((name, base, d, h, mat, up))

    def pole(self, *a):
        self.poles.append(a)


def test_a_fire_is_embers_and_flames_not_stacked_balls():
    o = _O()
    W.fire(o, {"name": "bonfire", "at": [0, 0, 0], "diameter_m": 1.0})
    glow_balls = [b for b in o.balls if b[3] == "glow_fire"]
    assert len(glow_balls) == 1 and glow_balls[0][4][2] <= 0.12        # one flat bed of embers
    assert len(o.cones) == W.FLAMES and all(c[4] == "glow_fire" and c[3] > c[2] for c in o.cones)
    assert len(o.lights) == 1
