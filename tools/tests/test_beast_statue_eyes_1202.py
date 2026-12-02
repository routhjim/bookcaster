"""12-02: a dog built as a statue was framed from a man's eye height a metre off, and its keys were the ground with
a dog on it seen from over its back. A standing statue is measured as a creature: its head at its front end, its
eyes near its top (img3d/ue_stage_figure.py beast_head; scenes/scene.py "beast")."""
import sys
from unittest import mock
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A / "img3d")]
sys.modules.setdefault("unreal", mock.MagicMock())

import ue_stage_figure as F  # noqa: E402


def test_a_dogs_head_is_at_its_front_and_near_its_top():
    lo, hi = [-0.2, -0.5, 0.0], [0.2, 0.5, 1.0]            # a metre long along y, a metre high
    head, eye_z, chin_z, extra = F.beast_head(lo, hi, 0.0, -1.0)
    assert extra == {"creature": True}
    assert abs(head[0]) < 1e-6 and abs(head[1] + 0.4) < 1e-6
    assert 0.8 <= eye_z <= 0.9 and chin_z < eye_z
