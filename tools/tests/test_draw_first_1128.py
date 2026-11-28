"""11-28: a set's pieces and the things for the hand get their first drawings in one entry of the line (the drawing
model loaded once). Made-up pieces only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", ""):
    sys.path.insert(0, str(A / sub))
import generate as G  # noqa: E402


def req(aid, src=None):
    dv = ["py", "run_asset.py", "--line-cmd", "image", "refs", "--id", f"gen_draw_{aid}", "--", "py",
          "/t/refs/ref_draw.py", "draw", aid, "--desc", f"One single mug, {aid}.", "--recipe", "sheet", "--seed",
          "{seed}"] + (["--sources", src] if src else [])
    return {"request": {"asset_id": aid + "_tr", "plan": {"draw_id": aid, "steps": [
        {"step": "draw", "argv": dv}, {"step": "spec", "spec": {}}]}}}


def test_first_drawings_go_in_one_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "REFS", tmp_path / "refs")
    (tmp_path / "refs" / "mug_c").mkdir(parents=True)
    (tmp_path / "refs" / "mug_c" / "three_quarter.png").write_bytes(b"x")          # drawn already
    ran = []
    n = G.draw_first([req("mug_a"), req("jetty_b", "/p/concept.png"), req("mug_c")], 11,
                     lambda argv: ran.append(argv) or SimpleNamespace(returncode=0), work=tmp_path)
    assert n == 2 and len(ran) == 1
    argv = ran[0]
    assert argv[:2] == ["py", "run_asset.py"] and argv[argv.index("--") + 1:][1:3] == ["/t/refs/ref_draw.py", "batch"]
    jobs = json.loads(Path(argv[-1]).read_text())
    assert [j["id"] for j in jobs] == ["mug_a", "jetty_b"] and jobs[0]["seed"] == 11
    assert jobs[1]["sources"] == ["/p/concept.png"] and jobs[0]["desc"] == "One single mug, mug_a."
    assert all(not k.startswith("_") for j in jobs for k in j)


def test_one_piece_or_a_panorama_is_left_to_its_own_try(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "REFS", tmp_path / "refs")
    ran = []
    run = lambda argv: ran.append(argv) or SimpleNamespace(returncode=0)
    assert G.draw_first([req("mug_a")], 11, run, work=tmp_path) == 0 and not ran
    pano = req("view_x")
    dv = pano["request"]["plan"]["steps"][0]["argv"]
    dv[dv.index("draw")] = "picture"
    assert G.batch_job(pano["request"], 11) is None
