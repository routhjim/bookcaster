"""11-28: a figure's drawings are refused before they are shaped when there is too little air between arm and body
at the elbow, and the drawing model stays loaded for the whole loop. Made-up figures only."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "img3d"))
sys.path.insert(0, str(A))
import pose_gate as PG  # noqa: E402


def figure(path, arm_deg, body_w=150, skirt=False):
    """A plain figure on grey: head, body, legs (or a skirt to the floor), two straight arms at arm_deg from vertical."""
    im = Image.new("RGB", (900, 1200), (200, 200, 200))
    d = ImageDraw.Draw(im)
    cx, top, bot = 450, 100, 1100
    d.ellipse([cx - 55, top, cx + 55, top + 130], fill=(90, 60, 40))
    d.rectangle([cx - body_w // 2, top + 130, cx + body_w // 2, 640], fill=(40, 60, 110))
    if skirt:
        d.polygon([(cx - body_w // 2, 600), (cx + body_w // 2, 600), (cx + 260, bot), (cx - 260, bot)], fill=(40, 60, 110))
    else:
        d.rectangle([cx - body_w // 2, 640, cx - 12, bot], fill=(60, 50, 40))
        d.rectangle([cx + 12, 640, cx + body_w // 2, bot], fill=(60, 50, 40))
    import math
    ln = 400
    for sgn in (-1, 1):
        x0, y0 = cx + sgn * (body_w // 2 - 10), top + 170
        x1, y1 = x0 + sgn * ln * math.sin(math.radians(arm_deg)), y0 + ln * math.cos(math.radians(arm_deg))
        d.line([x0, y0, x1, y1], fill=(40, 60, 110), width=56)
    im.save(path)
    return str(path)


def test_arms_held_close_are_refused_and_arms_held_wide_pass(tmp_path):
    close = PG.gate(figure(tmp_path / "close.png", 12), 28.0, 0.0, 0.0, 0.04, 0.68)
    wide = PG.gate(figure(tmp_path / "wide.png", 50), 28.0, 0.0, 0.0, 0.04, 0.68)
    for side in ("left_of_picture", "right_of_picture"):
        assert close[side]["air"] is not None and close[side]["air"] < 0.04 < wide[side]["air"]
    assert not close["pass"] and wide["pass"]
    # (not asked: the drawing is judged as before)
    assert PG.gate(str(tmp_path / "close.png"), 28.0, 0.0, 0.0)["pass"]


def test_a_skirt_to_the_floor_is_still_measured(tmp_path):
    r = PG.gate(figure(tmp_path / "skirt.png", 50, skirt=True), 28.0, 0.0, 0.0, 0.04, 0.68)
    assert r["left_of_picture"]["air"] and r["right_of_picture"]["air"] and r["pass"]


def test_the_drawer_is_started_once_and_fed_round_after_round(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("ASSETS_UE_HOME", str(tmp_path))
    CC = importlib.import_module("cast_char")
    started = []

    def fake_line(args, log_file=None):
        """A drawer: reads job rows from the feed until it ends, answers each in the log."""
        started.append(args)
        feed = args[-1].rpartition("< ")[2].strip()
        with open(feed) as f, open(log_file, "a") as out:
            out.write('{"phase": "load drawing model (kept)", "seconds": 0.0}\n')
            out.flush()
            for row in f:
                j = json.loads(row)
                Path(j["path"]).write_text("drawn")
                out.write(json.dumps({"id": j["id"], "seconds": 0.0}) + "\n")
                out.flush()
        import subprocess
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    monkeypatch.setattr(CC, "line", fake_line)
    s = CC.DrawSession("t", tmp_path, tmp_path / "draw.log")
    for rnd in range(3):
        jobs = [{"id": f"t_r{rnd}_{k}", "path": str(tmp_path / f"r{rnd}_{k}.png")} for k in range(2)]
        got = s.draw(jobs, wait_s=20)
        assert set(got) == {j["id"] for j in jobs} and all(Path(j["path"]).exists() for j in jobs)
    s.close()
    assert len(started) == 1 and not s.th.is_alive()            # one load for three rounds; the card given back
    assert not (tmp_path / "draw.feed").exists()


def test_a_drawer_that_dies_is_said_not_waited_for(tmp_path, monkeypatch):
    import importlib
    import subprocess
    CC = importlib.import_module("cast_char")
    monkeypatch.setattr(CC, "line", lambda args, log_file=None: subprocess.CompletedProcess(args, 1, stdout="no card", stderr=""))
    s = CC.DrawSession("t", tmp_path, tmp_path / "draw.log")
    try:
        s.draw([{"id": "x", "path": str(tmp_path / "x.png")}], wait_s=20)
        assert False, "a dead drawer must raise"
    except RuntimeError as exc:
        assert "drawer ended" in str(exc)
    finally:
        s.close()


def test_the_generator_is_started_once_and_a_failed_shape_is_one_more_try(tmp_path, monkeypatch):
    import importlib
    import subprocess
    CC = importlib.import_module("cast_char")
    started = []

    def fake_line(args, log_file=None):
        """A shape generator: answers each job row; a picture named bad fails."""
        started.append(args)
        with open(args[-1]) as f, open(log_file, "a") as out:
            for row in f:
                j = json.loads(row)
                ok = "bad" not in j["image"]
                if ok:
                    Path(j["out"]).write_text("mesh")
                out.write("[img3d] 00:00:00 some progress line\n")
                out.write(json.dumps({"id": j["id"], "rc": 0 if ok else 1, "seconds": 0.0}) + "\n")
                out.flush()
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    monkeypatch.setattr(CC, "line", fake_line)
    s = CC.ShapeSession("t", tmp_path, tmp_path / "shape.log")
    assert s.shape("a", tmp_path / "bad.png", tmp_path / "a.glb")["rc"] == 1      # (said, not raised)
    assert s.shape("b", tmp_path / "good.png", tmp_path / "b.glb")["rc"] == 0 and (tmp_path / "b.glb").exists()
    s.close()
    assert len(started) == 1 and "engine" in started[0] and "--serve" in started[0]


def test_the_gate_answers_in_json_for_a_drawing_that_passes(tmp_path):
    """(11-28: a passing drawing's verdict was a numpy bool, the gate died writing it, and every drawing that
    passed was taken for a failure: two figures drew fifteen pictures each and shaped none)"""
    import subprocess
    good = figure(tmp_path / "good.png", 50)
    g = subprocess.run([sys.executable, str(A / "img3d" / "pose_gate.py"), good, "--min-armpit", "0.5",
                        "--min-air", "0.04", "--elbow", "0.68"], capture_output=True, text=True)
    row = json.loads(g.stdout.strip().splitlines()[-1])
    assert g.returncode == 0 and row["pass"] is True and row["left_of_picture"]["pass"] is True
    bad = figure(tmp_path / "bad.png", 12)
    g = subprocess.run([sys.executable, str(A / "img3d" / "pose_gate.py"), bad, "--min-armpit", "0.5",
                        "--min-air", "0.04", "--elbow", "0.68"], capture_output=True, text=True)
    assert g.returncode == 1 and json.loads(g.stdout.strip().splitlines()[-1])["pass"] is False
