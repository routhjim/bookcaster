"""The director's own chat model (BOOKCASTER_DIRECTOR_URL): used when it answers, the usual model otherwise (11-29)."""
import http.server
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from tts_reader import bookcaster as BC  # noqa: E402

LOCAL = ("http://127.0.0.1:1/v1/chat/completions", "usual")


class Models(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


def served():
    s = http.server.HTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}/v1/chat/completions"


def setup(monkeypatch, url="", model=""):
    monkeypatch.setattr(BC, "LLM_URL", LOCAL[0])
    monkeypatch.setattr(BC, "LLM_MODEL", LOCAL[1])
    monkeypatch.setattr(BC, "DIRECTOR_URL", url)
    monkeypatch.setattr(BC, "DIRECTOR_MODEL", model)
    monkeypatch.setattr(BC, "DIRECTOR_ANSWER_S", 1.0)
    BC._DIRECTOR.clear()


def test_unset_the_usual_model_directs(monkeypatch):
    setup(monkeypatch)
    said = []
    assert BC.director_llm(said.append) == LOCAL and not said
    assert BC.director_call(lambda u, m: (u, m), 10, 10, said.append) == LOCAL


def test_a_server_that_answers_directs_with_its_model_or_the_usual_name(monkeypatch):
    s, url = served()
    try:
        setup(monkeypatch, url, "fast")
        said = []
        assert BC.director_llm(said.append) == (url, "fast") and "its own model" in said[0]
        assert BC.director_llm(said.append) == (url, "fast") and len(said) == 1          # asked once a run
        setup(monkeypatch, url)
        assert BC.director_llm(lambda m: None) == (url, "usual")
    finally:
        s.shutdown()


def test_a_server_that_does_not_answer_is_said_and_the_usual_model_directs(monkeypatch):
    setup(monkeypatch, "http://127.0.0.1:9/v1/chat/completions", "fast")
    said = []
    assert BC.director_llm(said.append) == LOCAL
    assert len(said) == 1 and "did not answer" in said[0] and "127.0.0.1:9" in said[0]


def test_requests_go_one_at_a_time_within_the_context_and_fall_back_on_a_failure(monkeypatch):
    s, url = served()
    try:
        setup(monkeypatch, url, "fast")
        inside, most, said = [0], [0], []

        def fn(u, m):
            inside[0] += 1
            most[0] = max(most[0], inside[0])
            threading.Event().wait(0.05)
            inside[0] -= 1
            return u
        ts = [threading.Thread(target=BC.director_call, args=(fn, 100, 100, said.append)) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert most[0] == 1
        # too long for the server with its answer: the usual model, this request only
        assert BC.director_call(lambda u, m: u, 3 * 60000, 5000, said.append) == LOCAL[0]
        assert any("over the 64000" in x for x in said) and BC.director_llm() == (url, "fast")

        def fails(u, m):
            if u == url:
                raise ConnectionResetError("gone")
            return u
        assert BC.director_call(fails, 100, 100, said.append) == LOCAL[0]
        assert any("failed" in x for x in said) and BC.director_llm() == LOCAL       # the rest of the run too
    finally:
        s.shutdown()


def test_the_directors_calls_use_it_and_the_picture_calls_do_not():
    sf = (ROOT / "tools" / "shot_flow.py").read_text()
    assert sf.count("_direct(log, ") >= 6 and "BC.director_call(" in sf
    bc = (ROOT / "tts_reader" / "bookcaster.py").read_text()
    assert "video._look_at(LLM_URL, LLM_MODEL" in bc and "_look_at(DIRECTOR" not in bc
    assert "director_call" in (ROOT / "tools" / "plan_review.py").read_text()
    assert (ROOT / "tools" / "mannequin_flow.py").read_text().count("BC.director_call(") == 2
    assert "BOOKCASTER_DIRECTOR_URL" in (ROOT / "README.md").read_text()


def test_the_shot_flows_director_request_runs(monkeypatch):
    import shot_flow as SF
    setup(monkeypatch)
    got = []
    monkeypatch.setattr(SF, "_converse", lambda u, m, msgs, **kw: (got.append((u, m, kw)) or "ok", 0))
    assert SF._direct(lambda m: None, [{"role": "user", "content": "hello"}], max_tokens=400) == ("ok", 0)
    assert got == [(LOCAL[0], LOCAL[1], {"max_tokens": 400})]
