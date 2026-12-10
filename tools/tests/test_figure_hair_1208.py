"""12-08: the generator gives hair's wisps a clear texture, as it does a pane of glass; the glass rule (inner_wall.py,
12-07: what stands behind a pane is kept, the pane left out) took a figure's hair for panes and left it out: a woman
drawn with dark hair tied back stood in the engine bald. A figure's models are shaped with --no-glass."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "img3d"))
import img3d as I  # noqa: E402


def test_a_figures_shape_jobs_say_no_glass():
    src = (A / "img3d" / "cast_char.py").read_text()
    assert '"res": 1024, "no_glass": True}' in src                        # the kept generator's jobs
    assert src.count('"--build", "rocm", "--no-glass"]') == 2 and '"--build", "rocm"]' not in src   # the one-off ones


def test_the_inner_wall_step_is_told(tmp_path, monkeypatch):
    out = tmp_path / "m.glb"
    out.write_bytes(b"x")
    seen = []

    class R:
        returncode, stdout, stderr = 0, "", ""

    def fake(argv, **k):
        if "inner_wall.py" in " ".join(map(str, argv)):
            seen.append([str(x) for x in argv])
            Path(argv[-2] if argv[-1] == "--no-glass" else argv[-1]).write_bytes(b"y")
        else:
            R.stdout = "0"
        return R
    monkeypatch.setattr(I.subprocess, "run", fake)
    I.inner_wall(out, "65", tmp_path / "log", {}, None, ["--no-glass"])
    assert seen and seen[0][-1] == "--no-glass" and out.read_bytes() == b"y"
    seen.clear()
    out.write_bytes(b"x")
    I.inner_wall(out, "65", tmp_path / "log", {})
    assert seen and "--no-glass" not in seen[0]                           # a thing may have panes


def test_the_kept_worker_is_told(monkeypatch):
    rows = []

    class P:
        class stdin:
            write = staticmethod(rows.append)
            flush = staticmethod(lambda: None)
        stdout = iter(['INNER_DONE {"rc": 0}\n'])
        poll = staticmethod(lambda: None)
    w = I.InnerWall("65")
    w.p = P
    assert w.run("a_raw.glb", "a.glb", ["--no-glass"])[0] == 0
    assert json.loads(rows[0])["args"] == ["--no-glass"]


def test_the_step_itself_knows_the_word():
    src = (A / "img3d" / "inner_wall.py").read_text()
    assert 'ap.add_argument("--no-glass"' in src and "if plain and not a.no_glass else None" in src


def test_a_figure_built_from_a_model_that_lost_glass_is_made_again(tmp_path):
    sys.path.insert(0, str(A))
    import story_keys as SK
    w = tmp_path / "sena"
    (w / "w" / "draw").mkdir(parents=True)
    rows = []
    for n, glass, best in (("s1", 0, False), ("s2", 24632, True)):
        png = w / "w" / "draw" / f"{n}.png"
        png.with_suffix(".glb").write_bytes(b"x")
        png.with_suffix(".log").write_text("...\nINNER_WALL " + json.dumps(
            {"faces_in": 10, **({"glass": glass} if glass else {})}) + "\n")
        rows.append({"file": str(png), **({"shaped_as_best": True} if best else {})})
    (w / "w" / "choices.json").write_text(json.dumps({"gate": {"drawings": rows}}))
    assert SK.hair_lost(w)
    rows[0]["shaped_as_best"], rows[1]["shaped_as_best"] = True, False     # built from the one with none
    (w / "w" / "choices.json").write_text(json.dumps({"gate": {"drawings": rows}}))
    assert not SK.hair_lost(w)
    assert not SK.hair_lost(tmp_path / "nobody")


def test_a_remake_in_place_of_a_faulty_figure_asks_for_the_least_webbed():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "assets"
    sk = (root / "story_keys.py").read_text()
    m = re.search(r'if "glass" in remake( or "blank eye" in remake)?:\n\s+base = base \+ \["--least-webbed"\]', sk)
    assert m, "the hair remake no longer asks for the least webbed mesh"
    cc = (root / "img3d" / "cast_char.py").read_text()
    assert '"--least-webbed"' in cc and "if not chosen and a.least_webbed:" in cc
    # ... and it is taken before the run gives up
    assert cc.index("if not chosen and a.least_webbed:") < cc.index('raise RuntimeError(f"no figure passed both gates')


def test_a_loose_sleeve_follows_the_arm_and_built_figures_are_fitted_again():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "assets"
    bc = (root / "img3d" / "bl_combo.py").read_text()
    # the rule stands after the sleeve tube and before the coat's weights are taken from the torso
    assert bc.index("sleeve &= ~below | tube") < bc.index('REP["loose_sleeve_verts"]') < bc.index('mask = fig.vertex_groups.new(name="_coat")')
    assert "d3.object = armo" in bc and "sleeve |= loose" in bc and bc.index("sleeve |= loose") < bc.index("bpy.data.objects.remove(armo)")
    sk = (root / "story_keys.py").read_text()
    assert '"sleeve_again"' in sk


def test_a_childs_figure_is_matched_at_its_own_neck_and_sized_by_its_own_top(tmp_path=None):
    import json, sys, tempfile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "assets"
    bc = (root / "img3d" / "bl_combo.py").read_text()
    assert 'by_ = "outline"' in bc.replace("zn, by_ = zp[alt], \"outline\"", 'by_ = "outline"') and 'REP["figure_top_m"]' in bc
    assert '"neck_again"' in (root / "story_keys.py").read_text()
    sys.path.insert(0, str(root / "scenes"))
    sys.path.insert(0, str(root))
    import from_plan as FP
    lib = Path(tempfile.mkdtemp())
    d = lib / "character" / "girl_x_01"
    d.mkdir(parents=True)
    (d / "character.json").write_text(json.dumps({"figure_tall_k": 1.108}))
    assert FP.tall_k(lib, "girl_x_01") == 1.108
    assert FP.tall_k(lib, "girl_x_01_nightdress") == 1.108          # an outfit of hers: her base figure's
    assert FP.tall_k(lib, "man_y_01") == 1.0 and FP.tall_k(lib, None) == 1.0
    (d / "character.json").write_text(json.dumps({"figure_tall_k": 2.0}))
    assert FP.tall_k(lib, "girl_x_01") == 1.3


def test_a_coats_front_is_no_loose_sleeve_and_coated_figures_are_fitted_again():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "assets"
    bc = (root / "img3d" / "bl_combo.py").read_text()
    assert "& (d_arm < d_torso) & (d_torso > LOOSE_OFF))" in bc
    assert '"coat_again"' in (root / "story_keys.py").read_text()


def test_a_long_skirt_follows_both_legs_and_skirted_figures_are_fitted_again():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "assets"
    bc = (root / "img3d" / "bl_combo.py").read_text()
    assert 'SKIRT_SITS = bool(JOB.get("long_skirt")) and JOB.get("skirt_sits", True) is not False' in bc
    for g in ('"thigh_l"', '"thigh_r"', '"calf_l"', '"calf_r"'):
        assert g in bc[bc.index("if SKIRT_SITS:"):bc.index('REP["skirt_verts"]')]
    assert '"skirt_again"' in (root / "story_keys.py").read_text()


def test_the_neck_is_searched_low_enough_for_a_child_and_figures_are_fitted_again():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "assets"
    bc = (root / "img3d" / "bl_combo.py").read_text()
    assert 'max(0.72, exp_ - float(JOB.get("neck_search_below", 0.14)))' in bc
    assert '"neck2_again", "reach_again", "socket_again", "rest_again")' in (root / "story_keys.py").read_text()
