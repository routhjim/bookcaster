"""11-28: a place's figures are made in three phases, the drawing model and the shape generator each loaded once
for all of them. Made-up people only."""
import sys
import types
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("img3d", ""):
    sys.path.insert(0, str(A / sub))
import story_keys as K  # noqa: E402


class FakeSession:
    made, closed = [], []

    def __init__(self, tag, rdir, log_file):
        self.fifo, self.log = Path(rdir) / f"{type(self).__name__}.feed", Path(log_file)
        FakeSession.made.append(type(self).__name__)

    def close(self):
        FakeSession.closed.append(type(self).__name__)


class Draw(FakeSession):
    pass


class Shape(FakeSession):
    pass


def story(tmp_path, built):
    s = K.Story.__new__(K.Story)
    s.work = tmp_path
    s.look = {"characters": {"Orla": "a woman", "Tam": "a man", "Bryn": "a man"}}
    s.marks = []
    s._head_mark = lambda n, w: s.marks.append(("head", n))
    s._fit_mark = lambda w: s.marks.append(("fit", w.name))
    s._built = lambda n: n in built
    return s


def test_the_models_are_loaded_once_and_no_step_asks_for_a_card_that_is_held(tmp_path, monkeypatch):
    FakeSession.made, FakeSession.closed = [], []
    calls = []

    def fake_sh(argv, logf=None, env=None, cwd=None, limit_s=None):
        held = bool(env and env.get("ASSETS_CAST_DRAW") and env.get("ASSETS_CAST_SHAPE"))
        open_now = len(FakeSession.made) > len(FakeSession.closed)
        if "mh" in argv:                                    # (the shape session must not exist yet)
            assert "Shape" not in FakeSession.made
        calls.append((argv[0], tuple(argv[1:]), held, open_now))
        return 0
    monkeypatch.setattr(K, "sh", fake_sh)
    monkeypatch.setattr(K, "fail_mark", lambda w, look: None)
    CC = types.SimpleNamespace(DrawSession=Draw, ShapeSession=Shape)
    s = story(tmp_path, built={"Orla", "Tam", "Bryn"})
    jobs = [{"name": "Orla", "w": tmp_path / "orla", "base": ["orla"], "kind": "fresh", "fid": "f1"},
            {"name": "Tam", "w": tmp_path / "tam", "base": ["tam"], "kind": "head"},
            {"name": "Bryn", "w": tmp_path / "bryn", "base": ["bryn"], "kind": "sheet"}]
    for j in jobs:
        j["w"].mkdir()
    s._cast_phased("A place", jobs, CC)
    assert FakeSession.made == ["Draw", "Shape"] and sorted(FakeSession.closed) == ["Draw", "Shape"]
    # A: the new figure's sheet before any session is open (it needs the image card), then its body while the
    # drawing model is loading and before the shape generator takes the engine's card
    assert calls[0] == ("orla", ("--until", "choose"), False, False)
    # (every figure's body before the shape session exists, a figure made again as much as a new one)
    assert sorted(calls[1:4]) == sorted((n, ("--until", "mh"), False, True) for n in ("orla", "tam", "bryn"))
    assert FakeSession.made[0] == "Draw"
    del calls[0:3]
    # B: every figure's drawings and shape, fed to the kept sessions
    assert calls[1:4] == [("orla", ("--until", "shape"), True, True),
                          ("tam", ("--from", "draw", "--until", "shape"), True, True),
                          ("bryn", ("--from", "draw", "--until", "shape"), True, True)]
    # C: outfits and imports, with both cards given back
    assert calls[4:] == [(n, ("--from", "combo", "--until", "seats"), False, False) for n in ("orla", "tam", "bryn")]
    assert ("head", "Orla") in s.marks and ("head", "Tam") in s.marks and ("fit", "tam") in s.marks


def test_a_figure_whose_drawings_fail_is_tried_once_more_and_then_left(tmp_path, monkeypatch):
    FakeSession.made, FakeSession.closed = [], []
    calls, failed = [], []

    def fake_sh(argv, logf=None, env=None, cwd=None, limit_s=None):
        calls.append(tuple(argv))
        return 1 if argv[0] == "orla" and "shape" in argv else 0
    monkeypatch.setattr(K, "sh", fake_sh)
    monkeypatch.setattr(K, "fail_mark", lambda w, look: failed.append(w.name))
    s = story(tmp_path, built={"Tam"})
    jobs = [{"name": "Orla", "w": tmp_path / "orla", "base": ["orla"], "kind": "fresh", "fid": "f1"},
            {"name": "Tam", "w": tmp_path / "tam", "base": ["tam"], "kind": "head"}]
    for j in jobs:
        j["w"].mkdir()
    s._cast_phased("A place", jobs, types.SimpleNamespace(DrawSession=Draw, ShapeSession=Shape))
    assert calls.count(("orla", "--until", "shape")) == 1 and calls.count(("orla", "--from", "draw", "--until", "shape")) == 1
    assert ("orla", "--from", "combo", "--until", "seats") not in calls          # (nothing to fit)
    assert ("tam", "--from", "combo", "--until", "seats") in calls and failed == ["orla"]
    assert sorted(FakeSession.closed) == ["Draw", "Shape"]                       # (the cards are given back)


def test_a_figure_feeds_the_casts_own_session_and_leaves_it_running(tmp_path, monkeypatch):
    import json
    import os
    import threading
    import cast_char as CC
    feed, logp = tmp_path / "kept.feed", tmp_path / "kept.log"
    os.mkfifo(feed)
    keeper = os.open(feed, os.O_RDWR)                       # (the cast's own hold on the feed)
    logp.write_text('{"id": "earlier", "seconds": 0.0}\n')

    def drawer():
        with open(feed) as f, open(logp, "a") as out:
            for row in f:
                out.write(json.dumps({"id": json.loads(row)["id"], "seconds": 0.0}) + "\n")
                out.flush()
    threading.Thread(target=drawer, daemon=True).start()
    monkeypatch.setenv("ASSETS_CAST_DRAW", f"{feed}|{logp}")
    monkeypatch.setattr(CC, "line", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no session of its own")))
    s = CC.DrawSession("t", tmp_path, tmp_path / "own.log")
    assert set(s.draw([{"id": "x1", "path": "p"}, {"id": "x2", "path": "q"}], wait_s=20)) == {"x1", "x2"}
    s.close()
    assert feed.exists()                                    # (still the cast's: not ended, not removed)
    os.close(keeper)
