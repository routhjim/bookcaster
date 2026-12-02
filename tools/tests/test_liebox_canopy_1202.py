"""12-02: a manger with a little roof on four posts had its lie box read off the roof, and the baby lay on top of
it (characters/liebox.py under_canopy; places/generate.py lie_stale)."""
import json
import sys
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A / "characters"), str(A / "places"), str(A)]

import liebox as LB  # noqa: E402


def _box(z, half=0.3, n=40):
    g = np.linspace(-half, half, n)
    xx, yy = np.meshgrid(g, g)
    return np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)], 1)


def test_a_roof_over_the_straw_is_a_canopy():
    straw = np.concatenate([_box(0.26 + 0.005 * k) for k in range(4)])      # most of the middle's vertices
    roof = _box(0.70)
    P = np.concatenate([straw, roof, _box(0.0, 0.32, 10)]).astype(np.float32)
    cut = LB.under_canopy(P)
    assert cut is not None and 0.26 <= cut < 0.4
    box = LB.lie_box(P)
    assert box["canopy"] and abs(box["box"]["top_z_m"] - 0.27) < 0.03 and box["v"] == LB.LIE_V


def test_a_plain_bed_has_no_canopy():
    P = np.concatenate([_box(0.0, 0.3, 10), np.concatenate([_box(0.5 + 0.005 * k) for k in range(4)])]).astype(np.float32)
    assert LB.under_canopy(P) is None
    assert "canopy" not in LB.lie_box(P)


def test_an_old_box_is_stale(tmp_path, monkeypatch):
    import generate as G
    d = tmp_path / "prop" / "bed_x"
    d.mkdir(parents=True)
    (d / "asset.json").write_text(json.dumps({"supports": [{"posture": "lying", "box": {"top_z_m": 0.7}}]}))
    monkeypatch.setattr(G, "record", lambda aid, lib: lib / "prop" / aid / "asset.json")
    assert G.lie_stale("bed_x", tmp_path)
    (d / "asset.json").write_text(json.dumps({"supports": [{"posture": "lying", "v": LB.LIE_V}]}))
    assert not G.lie_stale("bed_x", tmp_path)
