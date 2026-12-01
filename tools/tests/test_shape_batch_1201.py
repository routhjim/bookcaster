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

        def __iter__(self):
            while "f" not in self.rd:
                time.sleep(0.01)
            j = json.loads(self.rd["f"].readline())
            fed.append(j["id"])
            Path(j["out"]).write_bytes(b"x")
            yield json.dumps({"id": j["id"], "rc": 0}) + "\n"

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
