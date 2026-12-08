"""Only the pieces that could not be made from their pictures are built from plain solids."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets"))
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
import story_keys as SK  # noqa: E402


def test_the_generators_report_says_which_kinds_were_not_made():
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "generate.log"
        f.write_text("[10:01] cmd rc=0\n[\n {\"kind\": \"bed\", \"ok\": true, \"why\": \"made\"},\n"
                     " {\"kind\": \"single_bed\", \"ok\": false, \"why\": \"it has a tier above its mattress\"}\n]\n")
        assert SK.not_made(f) == {"single_bed"}
        f.write_text("no report here\n")
        assert SK.not_made(f) is None and SK.not_made(Path(td) / "none.log") is None


def test_only_those_kinds_are_planned_as_solids():
    from types import SimpleNamespace as NS
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "place_spec_c.json").write_text(json.dumps({"pieces": [
            {"id": "p1", "kind": "bed"}, {"id": "p2", "kind": "single_bed"}, {"id": "p7", "kind": "locker"}]}))

        def llm(_jid, _log, cmds):
            Path(cmds[0][3]).write_text(json.dumps({k: {"glb": f"{k}.glb", "size_m": [1, 1, 1], "parts": 3}
                                                    for k in ("p1", "p2", "p7")}))
        was = SK.llm
        SK.llm = llm
        try:
            me = NS(d=lambda place: d, places={"Q": {"slug": "q"}}, _build=lambda *a: 0)
            assert SK.Story.solid_pieces(me, "Q", {"single_bed"}) == 1
            assert list(json.loads((d / "solid_pieces.json").read_text())) == ["p2"]
            assert SK.Story.solid_pieces(me, "Q") == 3                    # (unasked: every piece, as before)
            assert SK.Story.solid_pieces(me, "Q", {"table"}) == 0 and not (d / "solid_pieces.json").exists()
            # a flat thing already laid as a slab with its picture stays listed through it all
            rug = {"p9": {"glb": "rug.glb", "size_m": [2.0, 1.4, 0.02], "parts": []}}
            for kinds, n, ids in (({"single_bed"}, 1, ["p2", "p9"]), ({"table"}, 0, ["p9"]), (None, 3, ["p1", "p2", "p7", "p9"])):
                (d / "solid_pieces.json").write_text(json.dumps(rug))
                assert SK.Story.solid_pieces(me, "Q", kinds) == n
                got = json.loads((d / "solid_pieces.json").read_text())
                assert sorted(got) == ids and got["p9"] == rug["p9"]
        finally:
            SK.llm = was


if __name__ == "__main__":
    test_the_generators_report_says_which_kinds_were_not_made()
    test_only_those_kinds_are_planned_as_solids()
    print("ok")


def test_a_thing_askew_at_a_wall_is_asked_about_too():
    assert SK.askew({"at_wall": "left", "yaw_deg": 45.0}) and SK.askew({"at_wall": "back", "yaw_deg": 250.0})
    assert not SK.askew({"at_wall": "left", "yaw_deg": 95.0}) and not SK.askew({"yaw_deg": 45.0})
    assert not SK.askew({"at_wall": "left", "yaw_deg": 45.0, "flat": True})
