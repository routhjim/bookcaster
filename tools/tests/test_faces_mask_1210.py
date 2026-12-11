"""The faces mask's levels: a side-on person between the facing and turned-away ones, all within the mask's range,
nothing at 1.0 (the drawing would start from noise and lose the frame's composition); heads unchanged."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("cv2")      # (guides.py runs in the hyworld venv)

spec = importlib.util.spec_from_file_location("guides", Path(__file__).parents[1] / "assets/redraw/guides.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def test_faces_levels_in_range_and_ordered():
    f = G.FACES
    for k in ("room", "body", "away", "away_head", "head", "side", "side_head"):
        assert f["bg"] <= f[k] <= f["st"], k
    assert f["st"] < 1.0
    assert f["away"] <= f["side"] <= f["body"]
    assert f["away_head"] <= f["side_head"] <= f["head"]


def test_heads_side_on_as_before():
    h = G.HEADS
    assert h["side"] == G.HEADS_BODY and h["side_head"] == G.HEADS_ST
