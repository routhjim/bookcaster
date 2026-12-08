"""12-03: the drawing card's shape entry starts only once the drawing is over (started beside the drawing it took
the card first and waited there for pictures that card was to draw: the Baker Street study, 25 minutes)."""
import sys
import threading
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("places", "img3d", ""):
    sys.path.insert(0, str(A / sub))
import generate as G  # noqa: E402
import shape_batch as SB  # noqa: E402


def _run(tmp_path, monkeypatch, draw_leaves_work: bool):
    rows = [{"id": f"p{i}", "image": str(tmp_path / f"p{i}.png"), "out": str(tmp_path / f"p{i}.glb")}
            for i in range(3)]
    monkeypatch.setattr(G, "shape_jobs", lambda uniq, drawing=False: rows)
    flag = tmp_path / "drawn"
    started = []

    class Entry:                             # "engine" shapes p0 at once; the rest only once a card is free
        def __init__(self, argv):
            self.card = argv[argv.index("--line-cmd") + 1]
            self.claims = Path(argv[argv.index("--drawn") - 2])
            started.append((self.card, flag.exists()))
            self.done = False
            self.poll()                      # (a real entry works on its own, polled or not)

        def poll(self):
            if self.done:
                return 0
            self.claims.mkdir(parents=True, exist_ok=True)
            todo = (["p0"] if draw_leaves_work else [r["id"] for r in rows]) \
                if self.card == "engine" and not flag.exists() else \
                [r["id"] for r in rows if (self.card == "image" or not draw_leaves_work)]
            for j in todo:
                if SB.take(self.claims, j, self.card):
                    Path(tmp_path / f"{j}.glb").write_bytes(b"x")
            if flag.exists() and (self.card == "image" or not draw_leaves_work):
                self.done = True
                return 0
            return None

        def wait(self, timeout=None):        # (after its cancel: an entry taken off the line ends)
            self.done = True
            return 0

        def terminate(self):
            self.done = True
    monkeypatch.setattr(G.subprocess, "run", lambda argv, **k: None)
    for r in rows:
        Path(r["image"]).write_bytes(b"x")
    threading.Timer(0.3, lambda: flag.write_text("over")).start()
    G.shape_first([], start=Entry, work=tmp_path / "w", poll_s=0.02, drawn=flag)
    return started


def test_the_drawing_cards_entry_waits_for_the_drawing(tmp_path, monkeypatch):
    started = _run(tmp_path, monkeypatch, draw_leaves_work=True)
    assert started[0] == ("engine", False)
    assert ("image", True) in started and ("image", False) not in started


def test_no_entry_on_the_drawing_card_when_the_other_took_every_job(tmp_path, monkeypatch):
    started = _run(tmp_path, monkeypatch, draw_leaves_work=False)
    assert [c for c, _ in started] == ["engine"]


def test_no_card_is_held_before_the_first_picture(tmp_path, monkeypatch):
    """12-08: the engine card's entry was started at once and held its card for pictures the drawing card was to
    draw; that card was a figure's, kept for the figure's shapes, which waited for the engine card. Three hours."""
    rows = [{"id": f"p{i}", "image": str(tmp_path / f"p{i}.png"), "out": str(tmp_path / f"p{i}.glb")} for i in range(2)]
    monkeypatch.setattr(G, "shape_jobs", lambda uniq, drawing=False: rows)
    monkeypatch.setattr(G.subprocess, "run", lambda argv, **k: None)
    flag = tmp_path / "drawn"
    started = []

    class Entry:
        def __init__(self, argv):
            self.card = argv[argv.index("--line-cmd") + 1]
            self.claims = Path(argv[argv.index("--drawn") - 2])
            started.append((self.card, [Path(r["image"]).exists() for r in rows]))

        def poll(self):
            self.claims.mkdir(parents=True, exist_ok=True)
            for r in rows:
                if Path(r["image"]).exists() and SB.take(self.claims, r["id"], self.card):
                    Path(r["out"]).write_bytes(b"x")
            return 0 if flag.exists() else None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass
    threading.Timer(0.25, lambda: Path(rows[0]["image"]).write_bytes(b"x")).start()     # the drawing gets its card late
    threading.Timer(0.45, lambda: (Path(rows[1]["image"]).write_bytes(b"x"), flag.write_text("over"))).start()
    G.shape_first([], start=Entry, work=tmp_path / "w", poll_s=0.02, drawn=flag)
    assert started[0] == ("engine", [True, False])             # not before a picture was there
    assert all(Path(r["out"]).exists() for r in rows)
