"""bookcaster tidy: only what a rule names is waste; a LoRA with no pick keeps everything."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tts_reader import tidy as T  # noqa: E402


def book(tmp: Path) -> Path:
    b = tmp / "a_book"
    vd = b / "work" / "video"
    for who, picked in (("orla", True), ("tam", False)):
        ld = vd / "charlora" / who / "lora"
        (ld / "cache").mkdir(parents=True)
        (ld / "cache" / "x.pt").write_bytes(b"c" * 10)
        for n in (100, 200, 300):
            (ld / f"step_00{n}.safetensors").write_bytes(b"s" * 100)
        (ld / "step_00300.pt").write_bytes(b"p" * 500)
        (ld / "train.log").write_text("log")
        if picked:
            (ld / "USE").write_text("step_00200.safetensors\n")
        prev = vd / "charlora" / who / "lora.prev"
        prev.mkdir()
        (prev / "step_00100.safetensors").write_bytes(b"s" * 100)
        (vd / "charlora" / who / "data").mkdir()
        (vd / "charlora" / who / "data" / "sheet.jpg").write_bytes(b"j")
    (vd / "01_ch" / "mannequin").mkdir(parents=True)
    (vd / "01_ch" / "shots").mkdir()
    (vd / "01_ch" / "plan.json").write_text("{}")
    (vd / "old-1101").mkdir()
    (vd / "charlora_old_1101").mkdir()
    (vd / "older_notes").mkdir()
    for i, n in enumerate(("before-1", "before-2")):
        s = vd / "engine" / "the_hall" / "history" / n
        s.mkdir(parents=True)
        import os
        os.utime(s, (1000 + i, 1000 + i))
    (b / "out").mkdir()
    (b / "out" / "a.mp4").write_bytes(b"v")
    (b / "book.txt").write_text("t")
    return b


def test_only_named_leftovers_are_waste(tmp_path):
    b = book(tmp_path)
    got = {str(p.relative_to(b)) for p, _, _ in T.waste(b)}
    v = "work/video/"
    assert got == {v + "charlora/orla/lora/step_00100.safetensors", v + "charlora/orla/lora/step_00300.safetensors",
                   v + "charlora/orla/lora/step_00300.pt", v + "charlora/orla/lora/cache", v + "charlora/orla/lora.prev",
                   v + "01_ch/mannequin", v + "old-1101", v + "charlora_old_1101", v + "engine/the_hall/history/before-1"}


def test_a_lora_with_no_pick_keeps_everything(tmp_path):
    b = book(tmp_path)
    assert T.lora_waste(b / "work/video/charlora/tam") == []
    (b / "work/video/charlora/tam/lora/USE").write_text("step_00900.safetensors")      # names a file not there
    assert T.lora_waste(b / "work/video/charlora/tam") == []


def test_tidy_lists_then_removes_and_the_essentials_stay(tmp_path):
    b = book(tmp_path)
    said = []
    n = T.tidy(b, log=said.append)
    assert n > 0 and (b / "work/video/charlora/orla/lora.prev").exists() and "add --do" in said[-1]
    T.tidy(b, do=True, kinds=T.AUTO, log=said.append)
    assert not (b / "work/video/charlora/orla/lora.prev").exists() and (b / "work/video/old-1101").exists()
    T.tidy(b, do=True, log=said.append)
    left = {str(p.relative_to(b)) for p in b.rglob("*") if p.is_file()}
    assert "work/video/charlora/orla/lora/step_00200.safetensors" in left and "work/video/charlora/orla/lora/USE" in left
    assert "work/video/charlora/orla/data/sheet.jpg" in left and "out/a.mp4" in left and "work/video/01_ch/plan.json" in left
    assert sum("tam/" in x for x in left) == 8 and T.waste(b) == []
    assert (b / "work/video/older_notes").exists() and (b / "work/video/engine/the_hall/history/before-2").exists()


def test_archive_copies_the_book_without_its_waste(tmp_path):
    b = book(tmp_path)
    assert T.archive(b, tmp_path / "disk", log=lambda *_: None) == 0
    c = tmp_path / "disk" / "a_book"
    assert (c / "work/video/charlora/orla/lora/step_00200.safetensors").exists() and (c / "out/a.mp4").exists()
    assert not (c / "work/video/charlora/orla/lora.prev").exists() and not (c / "work/video/01_ch/mannequin").exists()
    assert (c / "work/video/charlora/tam/lora.prev").exists()


def test_3d_build_area_keeps_final_objects_and_unfinished_work(tmp_path):
    import json, os, time
    from tts_reader import tidy as TD
    ue = tmp_path / "ue"
    w, lib = ue / "lab" / "img3d_props", ue / "library"
    w.mkdir(parents=True)
    for did in ("mug_gen_aa_01", "jetty_gen_bb_01", "new_gen_cc_01", "cot_gen_dd_01", "urn_gen_ee_01", "pot_gen_ff_01"):
        for e in (".glb", ".ply", "_base.png", "_cutout.png", ".json", ".log"):
            (w / f"{did}{e}").write_bytes(b"x" * 10)
    (w / "lone.ply").write_bytes(b"x")                              # no model beside it: not the shape model's
    old = time.time() - 3 * 86400
    for f in w.iterdir():
        if not f.name.startswith("new_"):
            os.utime(f, (old, old))
        if f.name.startswith(("cot_", "pot_")):                     # made two hours ago
            os.utime(f, (time.time() - 7200, time.time() - 7200))
    d = lib / "prop" / "mug_gen_aa_01_tr" / "export"
    d.mkdir(parents=True)
    (d / "mug_gen_aa_01_tr.glb").write_bytes(b"x")
    for aid in ("cot_gen_dd_01_tr", "urn_gen_ee_01_tr", "pot_gen_ff_01_tr"):
        (lib / "prop" / aid / "export").mkdir(parents=True)
        (lib / "prop" / aid / "export" / f"{aid}.glb").write_bytes(b"x")
    (lib / "manifest.json").write_text(json.dumps({"assets": {
        "mug_gen_aa_01_tr": {"dir": "prop/mug_gen_aa_01_tr", "checks_passed": True},
        "cot_gen_dd_01_tr": {"dir": "prop/cot_gen_dd_01_tr", "checks_passed": True},     # finished two hours ago
        "urn_gen_ee_01_tr": {"dir": "prop/urn_gen_ee_01_tr", "checks_passed": False},    # failed, days old, kept
        "pot_gen_ff_01_tr": {"dir": "prop/pot_gen_ff_01_tr", "checks_passed": False},    # failed two hours ago
        "jetty_gen_bb_01_tr": {"dir": "prop/jetty_gen_bb_01_tr", "checks_passed": False}}}))
    got = sorted((p.name, k) for p, k, _ in TD.build_waste(ue))
    want = [("jetty_gen_bb_01.ply", "cloud"), ("pot_gen_ff_01.ply", "cloud")]
    for did in ("mug_gen_aa_01", "cot_gen_dd_01", "urn_gen_ee_01"):
        want += [(f"{did}.ply", "cloud"), (f"{did}.glb", "shaped"), (f"{did}_base.png", "shaped"),
                 (f"{did}_cutout.png", "shaped")]
    assert got == sorted(want), got
    TD.tidy_builds(ue, do=True, log=lambda *_: None)
    left = sorted(f.name for f in w.iterdir())
    assert "mug_gen_aa_01.json" in left and "mug_gen_aa_01.log" in left and "mug_gen_aa_01.glb" not in left
    assert "jetty_gen_bb_01.glb" in left and "new_gen_cc_01.ply" in left and "lone.ply" in left
    assert "pot_gen_ff_01.glb" in left and "new_gen_cc_01.glb" in left
    assert (d / "mug_gen_aa_01_tr.glb").exists()                    # the library is never touched


def test_the_approved_snapshot_of_a_place_is_no_waste(tmp_path):
    b = book(tmp_path)
    (b / "work/video/engine/the_hall/approved.json").write_text('{"snapshot": "before-1"}')
    got = {str(p.relative_to(b)) for p, _, _ in T.waste(b)}
    assert not any("history" in g for g in got)
