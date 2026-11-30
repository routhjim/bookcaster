"""Every job of the directing model is asked of the director's own server when it has one and it answers (11-29:
only the shot plan went there; the places' specs, worlds and staging were written by the box's smaller model)."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("", "scenes", "sets", "places"):
    sys.path.insert(0, str(A / sub))
import story_keys as SK  # noqa: E402


def test_a_model_job_goes_to_the_directors_server_and_falls_back(monkeypatch, tmp_path):
    ran, lined = [], []
    monkeypatch.setattr(SK, "sh", lambda argv, logf=None, **k: (ran.append([str(a) for a in argv]), 0)[1])
    monkeypatch.setattr(SK, "line", lambda *a, **k: (lined.append(a), 0)[1])
    monkeypatch.setattr(SK, "log", lambda m: None)
    cmds = [["py", "one.py", "in", "out"], ["py", "two.py"]]
    # none set, or set and silent: the box's model, as a line job
    monkeypatch.setattr(SK, "director_url", lambda: None)
    assert SK.llm("j1", tmp_path / "a.log", cmds) == 0 and not ran and len(lined) == 1
    # set and answering: each command with its url, no line job, the box's model not started
    monkeypatch.setattr(SK, "director_url", lambda: "http://director/v1/chat/completions")
    assert SK.llm("j2", tmp_path / "b.log", cmds) == 0
    assert ran == [c + ["--url", "http://director/v1/chat/completions"] for c in cmds] and len(lined) == 1
    # a script's own "written with faults" is its answer, not the server's failure
    monkeypatch.setattr(SK, "sh", lambda argv, logf=None, **k: 1)
    assert SK.llm("j3", tmp_path / "c.log", cmds) == 1 and len(lined) == 1
    # the server failing under a command: the box's model is asked
    monkeypatch.setattr(SK, "sh", lambda argv, logf=None, **k: 2)
    assert SK.llm("j4", tmp_path / "d.log", cmds) == 0 and len(lined) == 2


def test_every_model_script_takes_a_url_and_sends_words_only():
    src = (A / "story_keys.py").read_text()
    import re
    scripts = set(re.findall(r'llm\(f"[^"]+", [^\[]+\[\[\s*PY, HERE / "(\w+)" / "(\w+\.py)"', src))
    assert len(scripts) >= 6, scripts
    for folder, name in scripts:
        t = (A / folder / name).read_text()
        assert "--url" in t, name
        assert "image_url" not in t and "base64" not in t, name          # (pictures never leave the box)


def test_no_server_set_is_none(monkeypatch):
    monkeypatch.delenv("BOOKCASTER_DIRECTOR_URL", raising=False)
    assert SK.director_url() is None


def test_a_server_that_lists_its_models_and_refuses_requests_is_not_the_director(monkeypatch):
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

        def do_POST(self):
            self.send_response(503); self.end_headers(); self.wfile.write(b"{}")

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("BOOKCASTER_DIRECTOR_URL", f"http://127.0.0.1:{srv.server_port}/v1/chat/completions")
    monkeypatch.setattr(SK, "log", lambda m: None)
    try:
        assert SK.director_url() is None
    finally:
        srv.shutdown()
