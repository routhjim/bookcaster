"""12-01: a set's props are shaped on both cards at once, the generator loaded once a card. Made-up props."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", "img3d", ""):
    sys.path.insert(0, str(A / sub))
import generate as G  # noqa: E402
import shape_batch as SB  # noqa: E402


def req(did, size=1.0, made_as=None, shape_tool="prop_one.py"):
    return {"request": {"asset_id": f"{did}_tr", "plan": {"draw_id": did, "steps": [
        {"step": "spec", "spec": {"size_m": [size, 0.5, 0.5], **({"made_as": made_as} if made_as else {})}},
        {"step": "shape", "argv": ["python", "run_asset.py", "--line-cmd", "engine", "shape", "--", "python",
                                   f"/x/{shape_tool}", did]}]}}}


def test_the_shapes_to_make_are_the_drawn_props_without_one(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "REFS", tmp_path / "refs")
    monkeypatch.setattr(G.C, "UE_HOME", tmp_path / "ue")
    for d in ("pail_gen_01", "rack_gen_01", "shell_gen_01", "cart_gen_01"):
        (tmp_path / "refs" / d).mkdir(parents=True)
        (tmp_path / "refs" / d / "three_quarter.png").write_bytes(b"x")
    (tmp_path / "ue" / "lab" / "img3d_props").mkdir(parents=True)
    (tmp_path / "ue" / "lab" / "img3d_props" / "cart_gen_01.glb").write_bytes(b"x")     # (shaped before)
    rows = G.shape_jobs([req("pail_gen_01"), req("rack_gen_01", size=1.6), req("shell_gen_01", made_as="shell"),
                         req("cart_gen_01"), req("stool_gen_01")])
    assert [(r["id"], r["res"]) for r in rows] == [("pail_gen_01", 512), ("rack_gen_01", 512)]


def test_both_cards_take_jobs_from_one_list_and_one_left_idle_is_taken_off_the_line(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "shape_jobs", lambda uniq, drawing=False: [{"id": f"p{i}", "image": str(tmp_path / "pic.png"), "out": str(tmp_path / f"p{i}.glb")} for i in range(3)])
    started, cancelled = [], []

    class Entry:                             # card "image" does every job; card "engine" never gets its turn
        def __init__(self, argv):
            self.card = argv[argv.index("--line-cmd") + 1]
            self.claims = Path(argv[-2])
            self.done = False
            started.append(self.card)

        def poll(self):
            if self.card == "image" and not self.done:
                self.claims.mkdir(parents=True, exist_ok=True)
                for i in range(3):
                    assert SB.take(self.claims, f"p{i}", "image")
                    (tmp_path / f"p{i}.glb").write_bytes(b"x")
                self.done = True
            if self.card == "engine" and "engine" in cancelled:
                return 1
            return 0 if self.card == "image" else None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass
    real = subprocess.run
    monkeypatch.setattr(G.subprocess, "run", lambda argv, **k: cancelled.append("engine") or real(["true"]))
    n = G.shape_first([], start=Entry, work=tmp_path / "w", poll_s=0)
    assert n == 3 and sorted(started) == ["engine", "image"] and cancelled == ["engine"]
    assert not SB.take(tmp_path / "w" / "shape_batch_p0.claims", "p0", "engine")      # (taken once only)


def test_a_try_finds_its_shape_made_and_only_bakes():
    src = (A / "img3d" / "prop_one.py").read_text()
    assert "if not glb.exists():" in src


def test_a_card_shapes_each_prop_as_soon_as_its_picture_is_drawn(tmp_path, monkeypatch):
    jobs = [{"id": f"p{i}", "image": str(tmp_path / f"p{i}.png"), "out": str(tmp_path / f"p{i}.glb")} for i in range(2)]
    jf = tmp_path / "jobs.json"
    jf.write_text(json.dumps(jobs))
    flag = tmp_path / "drawn"
    (tmp_path / "p0.png").write_bytes(b"x")                  # (p1 is still being drawn, then never is)
    fed = []

    class Child:                             # (as the real generator: it opens its feed to read as it starts)
        def __init__(self, argv, **k):
            self.fifo = Path(argv[-1])
            self.stdout = self
            self.rd = {}
            threading.Thread(target=lambda: self.rd.setdefault("f", open(self.fifo)), daemon=True).start()

        def readline(self):
            while "f" not in self.rd:
                time.sleep(0.01)
            row = self.rd["f"].readline()
            if not row:
                return ""
            j = json.loads(row)
            fed.append(j["id"])
            Path(j["out"]).write_bytes(b"x")
            return json.dumps({"id": j["id"], "rc": 0}) + "\n"

        def wait(self, timeout=None):
            return 0
    monkeypatch.setattr(SB, "POLL_S", 0.01)
    monkeypatch.setattr(SB.subprocess, "Popen", Child)
    threading.Timer(0.2, lambda: flag.write_text("over")).start()
    SB.main([str(jf), str(tmp_path / "claims"), "image", "--drawn", str(flag)])
    assert fed == ["p0"] and (tmp_path / "claims" / "p0").read_text() == "image"


def test_every_prop_is_shaped_at_512_unless_it_says_otherwise():
    import prop_one as PO
    assert PO.shape_res({"size_m": [0.4, 0.4, 0.4]}) == 512                  # (small: was 1024)
    assert PO.shape_res({"size_m": [3, 3, 3]}) == 512
    assert PO.shape_res({"shape_res": 1024}) == 1024
    assert PO.shape_res({"shape_res": 1024}, {"res": 1536}) == 1536


FAKE_TRELLIS = """#!/usr/bin/env python3
# stand-in for trellis-cli --serve --pipeline: a job's GPU part ends ("gpu done") before its file is written,
# and the file of job k is written while job k+1 is read
import sys, time, threading
args = sys.argv[1:]
pipe = "--pipeline" in args
prev = None
def write(out):
    time.sleep(0.2)
    open(out, "w").write("glb")
    print(f"[trellis] job done rc=0 seconds=0.2 out={out}", file=sys.stderr, flush=True)
for line in sys.stdin:
    image, out = line.rstrip("\\n").split("\\t")[:2]
    print("[3/7] sparse-structure flow", flush=True)
    time.sleep(0.05)
    if not pipe:
        open(out, "w").write("glb")
        print(f"[trellis] job done rc=0 seconds=0.1", file=sys.stderr, flush=True)
        continue
    print(f"[trellis] job gpu done seconds=0.05 out={out}", file=sys.stderr, flush=True)
    if prev:
        prev.join()
    prev = threading.Thread(target=write, args=(out,))
    prev.start()
if prev:
    prev.join()
"""


def _serve(tmp_path, monkeypatch, pipelined, n=3):
    import os
    import img3d as I
    b = tmp_path / "bin"
    b.mkdir()
    (b / "trellis-cli").write_text(FAKE_TRELLIS)
    (b / "trellis-cli").chmod(0o755)
    if pipelined:
        (b / "PIPELINE").write_text("")
    monkeypatch.setattr(I, "device_env", lambda dev, build: (dict(os.environ), b))
    monkeypatch.setattr(I, "take_lock", lambda dev: os.open(os.devnull, os.O_RDONLY))
    feed = tmp_path / "feed.jsonl"
    feed.write_text("".join(json.dumps({"id": f"p{i}", "image": str(tmp_path / f"p{i}.png"),
                                        "out": str(tmp_path / f"p{i}.glb"), "keep_inner": True}) + "\n"
                            for i in range(n)))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        I.serve(str(feed), "fake", "65")
    rows = [json.loads(x) for x in buf.getvalue().splitlines() if x.startswith("{")]
    return I, rows


def test_a_pipelined_generator_frees_the_card_before_each_shape_is_written(tmp_path, monkeypatch):
    I, rows = _serve(tmp_path, monkeypatch, True)
    answers = [r for r in rows if "rc" in r]
    assert sorted(r["id"] for r in answers) == ["p0", "p1", "p2"] and all(r["rc"] == 0 for r in answers)
    assert [r["id"] for r in rows if r.get("event") == "gpu done"] == ["p0", "p1", "p2"]
    # p1 went in before p0's file was written: its "gpu done" comes before p0's answer
    order = [(r["id"], "gpu" if r.get("event") else "rc") for r in rows]
    assert order.index(("p1", "gpu")) < order.index(("p0", "rc"))
    rep = json.loads((tmp_path / "p0.json").read_text())
    assert rep["pipelined"] and "write_mesh" in rep["stage_s"] and rep["stage_s"].get("structure") is not None


def test_an_older_generator_is_served_one_job_at_a_time(tmp_path, monkeypatch):
    I, rows = _serve(tmp_path, monkeypatch, False)
    assert sorted(r["id"] for r in rows if "rc" in r) == ["p0", "p1", "p2"]
    assert all(r["rc"] == 0 for r in rows if "rc" in r)
    assert not json.loads((tmp_path / "p2.json").read_text())["pipelined"]


def test_the_inner_wall_worker_is_started_once_for_many_models(tmp_path, monkeypatch):
    import img3d as I
    starts = tmp_path / "starts"
    worker = tmp_path / "fake_wall.py"
    worker.write_text(f"""import sys, json, shutil
open({str(starts)!r}, "a").write("x")
for row in sys.stdin:
    j = json.loads(row)
    shutil.copy(j["inp"], j["out"])
    print("INNER_WALL", json.dumps({{"kept_frac": 0.5}}), flush=True)
    print("INNER_DONE", json.dumps({{"out": j["out"], "rc": 0}}), flush=True)
""")
    monkeypatch.setattr(I, "TORCH_PY", sys.executable)
    monkeypatch.setattr(I, "HIP_INDEX", Path("/usr/bin/echo"))
    real_popen = subprocess.Popen
    monkeypatch.setattr(I.subprocess, "Popen", lambda argv, **k: real_popen([argv[0], str(worker)], **k))
    w = I.InnerWall("65")
    for i in range(3):
        g = tmp_path / f"m{i}.glb"
        g.write_text("mesh")
        st = {}
        I.inner_wall(g, "65", tmp_path / f"m{i}.log", st, w)
        assert g.read_text() == "mesh" and "inner_wall" in st and not (tmp_path / f"m{i}_raw.glb").exists()
    w.close()
    assert starts.read_text() == "x"
