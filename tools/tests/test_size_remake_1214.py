"""A thing made before at another size under the same words is made again at the size asked (tools/assets/places/
pieces.py generation_request, made_longest). A deck's barrel, rope coil and lantern, first made at the landmark's own
4 m, were found by their words when later given 0.8, 0.5 and 0.4 m, and a barrel taller than the crew stood (12-14)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "places"))
sys.path.insert(0, str(HERE.parent / "assets"))
import pieces as P  # noqa: E402


def made(lib, aid, longest):
    d = lib / "prop" / f"{aid}_tr"
    d.mkdir(parents=True)
    (d / "asset.json").write_text(json.dumps({"blender": {"dims_m": [longest * 0.8, longest * 0.8, longest]}}))


def test_made_far_from_the_size_asked_is_made_again_and_near_it_keeps_its_id(tmp_path, monkeypatch):
    monkeypatch.setattr(P.C, "LIBRARY", tmp_path)
    K = P.kinds()
    barrel = {"id": "p6", "kind": "landmark", "look": "A wooden barrel, staved and hooped", "longest_m": 0.8}
    first = P.generation_request(barrel, K)["asset_id"]
    made(tmp_path, first[:-3], 4.0)
    again = P.generation_request(barrel, K)["asset_id"]
    assert again != first
    hatch = {"id": "p5", "kind": "landmark", "look": "A square open hatch", "longest_m": 1.2}
    h = P.generation_request(hatch, K)["asset_id"]
    made(tmp_path, h[:-3], 1.25)
    assert P.generation_request(hatch, K)["asset_id"] == h
