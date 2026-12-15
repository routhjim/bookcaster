"""The mesh gate measures the arm against itself (12-15): a man in a paper crown, his arms level and free, had no
figure because his armpit was a low share of a height his crown made."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "img3d"))
import mesh_gate as MG  # noqa: E402


def figure(crown=0.0, web=0.0, n=400):
    """Points of a front view: legs, a body, a head, level arms; `crown` of height on the head; `web` of cloth
    hanging under each arm at the body's side."""
    def box(x0, x1, z0, z1):
        g = np.meshgrid(np.linspace(x0, x1, max(4, int((x1 - x0) * n))), np.linspace(z0, z1, max(4, int((z1 - z0) * n))))
        return np.c_[g[0].ravel(), g[1].ravel()]
    parts = [box(-0.10, -0.02, 0.0, 0.45), box(0.02, 0.10, 0.0, 0.45), box(-0.10, 0.10, 0.45, 0.82),
             box(-0.05, 0.05, 0.82, 1.0), box(-0.45, 0.45, 0.72, 0.82)]
    if crown:
        parts.append(box(-0.05, 0.05, 1.0, 1.0 + crown))
    if web:
        parts += [box(0.10, 0.30, 0.72 - web, 0.72), box(-0.30, -0.10, 0.72 - web, 0.72)]
    return np.vstack(parts)


def test_bare_headed_passes_as_before():
    r = MG.gate(figure(), 0.70, 0.05, 0.68)
    assert r["pass"], r


def test_a_crown_does_not_fail_free_arms():
    r = MG.gate(figure(crown=0.09), 0.70, 0.05, 0.68)
    assert r["left_of_picture"]["free"] < 0.70          # (the share of the whole height alone refuses him)
    assert r["left_of_picture"]["root"] <= MG.ROOT_MAX
    assert r["pass"], r


def test_a_web_under_the_arm_still_fails():
    r = MG.gate(figure(crown=0.09, web=0.12), 0.70, 0.05, 0.68)
    assert not r["pass"], r


def test_a_mark_from_before_is_tried_again():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
    import story_keys as SK
    assert "root" in SK.figure_rules("a man of about fifty")
