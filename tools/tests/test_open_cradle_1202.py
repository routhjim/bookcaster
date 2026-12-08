"""12-02: a manger came with a little pitched roof on four posts over its straw. A cradle is open above: one measured
with a roof over where one lies is made again (places/generate.py open_above, roofed)."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "places")]

import generate as G  # noqa: E402
import pieces as P  # noqa: E402


def test_a_cradle_is_open_above_and_a_bed_is_not():
    assert G.open_above("cradle")
    assert not G.open_above("bed")
    assert "no roof" in P.kinds()["cradle"]["need_words"]


def test_a_roofed_cradle_is_seen(tmp_path, monkeypatch):
    d = tmp_path / "prop" / "cradle_x"
    d.mkdir(parents=True)
    rec = d / "asset.json"
    monkeypatch.setattr(G, "record", lambda aid, lib: lib / "prop" / aid / "asset.json")
    rec.write_text(json.dumps({"supports": [{"posture": "lying", "canopy": True, "v": 2}]}))
    assert G.roofed("cradle_x", tmp_path)
    rec.write_text(json.dumps({"supports": [{"posture": "lying", "v": 2}]}))
    assert not G.roofed("cradle_x", tmp_path)


def test_a_roofed_cradle_in_the_library_is_made_again(tmp_path, monkeypatch):
    req = P.generation_request({"kind": "cradle", "look": "manger, a wooden trough filled with straw"})
    calls = []
    monkeypatch.setattr(G, "record", lambda aid, lib: Path("x") if not calls else None)
    monkeypatch.setattr(G, "roofed", lambda aid, lib: True)
    monkeypatch.setattr(G, "tiered", lambda aid, lib: False)
    monkeypatch.setattr(G, "_clear", lambda *a: calls.append("clear"))
    monkeypatch.setattr(G, "_try", lambda req, lib, seed, run, unsourced=False, last=False:
                        calls.append(("try", seed, unsourced)) or {"asset_id": req["asset_id"], "ok": True})
    monkeypatch.setattr(G, "stale_world", lambda *a: None)
    monkeypatch.setattr(G, "shell_too_big", lambda *a: None)
    out = G.make(req, tmp_path, seed=11)
    assert out["ok"] and calls[0] == "clear" and calls[1] == ("try", 12, True)
