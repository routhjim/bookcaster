"""Every request of words addressed to the box's model is asked of the director's own server when it is set and
answers; pictures never are (11-29)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from tts_reader import director as D  # noqa: E402
from tts_reader import speakers as SP  # noqa: E402

BOX, DIR = D.BOX_URL, "http://director/v1/chat/completions"


def fresh(monkeypatch, up=True):
    D._STATE.update(checked=0.0, up=False, down_until=0.0, said=set())
    monkeypatch.setenv("BOOKCASTER_DIRECTOR_URL", DIR)
    monkeypatch.setenv("BOOKCASTER_DIRECTOR_MODEL", "big")
    monkeypatch.delenv("BOOKCASTER_LLM_URL", raising=False)

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return b"{"

    def urlopen(url, timeout=0):
        if not up:
            raise OSError("no route")
        return R()
    monkeypatch.setattr(D, "urlopen", urlopen)


def test_words_for_the_boxs_model_go_to_the_director(monkeypatch):
    fresh(monkeypatch)
    said = []
    assert D.words(lambda u, m: (u, m), BOX, "small", 300, 100, said.append) == (DIR, "big")
    assert len(said) == 1 and "its own model" in said[0]
    # a request sent somewhere else on purpose is left alone
    assert D.words(lambda u, m: (u, m), "http://other/v1/chat/completions", "x", 300, 100, said.append)[0].startswith("http://other")
    # one too long for the director's context: the box's model
    assert D.words(lambda u, m: (u, m), BOX, "small", 4 * D.CONTEXT, 100, said.append) == (BOX, "small")


def test_no_server_or_a_silent_one_is_the_boxs_model(monkeypatch):
    fresh(monkeypatch, up=False)
    said = []
    assert D.words(lambda u, m: (u, m), BOX, "small", 300, 100, said.append) == (BOX, "small")
    assert "failed" in said[0]
    monkeypatch.delenv("BOOKCASTER_DIRECTOR_URL")
    assert D.words(lambda u, m: (u, m), BOX, "small", 300, 100, said.append) == (BOX, "small")


def test_a_request_the_server_fails_is_asked_of_the_box_and_so_is_what_follows(monkeypatch):
    fresh(monkeypatch)
    calls = []

    def fn(u, m):
        calls.append(u)
        if u == DIR:
            raise OSError("reset")
        return u
    assert D.words(fn, BOX, "small", 300, 100, lambda m: None) == BOX and calls == [DIR, BOX]
    assert D.words(fn, BOX, "small", 300, 100, lambda m: None) == BOX and calls == [DIR, BOX, BOX]


def test_a_picture_never_leaves_the_box(monkeypatch):
    fresh(monkeypatch)
    sent = []
    monkeypatch.setattr(SP, "_post_chat", lambda url, body, timeout: (sent.append((url, body["model"])), {})[1])
    SP.post_chat(BOX, {"model": "small", "max_tokens": 50, "messages": [{"role": "user", "content": "who speaks?"}]}, 9)
    SP.post_chat(BOX, {"model": "small", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "what?"}]}]}, 9)
    assert sent == [(DIR, "big"), (BOX, "small")]
    # the two helpers that send a picture do not come through the router at all
    src = (ROOT / "tts_reader" / "video.py").read_text()
    for name in ("def _look_at(", "def _look_at_probs("):
        body = src[src.index(name):src.index(name) + 1400]
        assert "director" not in body and "image_url" in body


def test_the_text_helpers_all_route():
    assert "director.words(ask, url, model" in (ROOT / "tts_reader" / "score.py").read_text()
    assert "director.words(ask, url, model" in (ROOT / "tools" / "shot_flow.py").read_text()


def test_the_directors_server_gets_no_model_name(monkeypatch):
    """12-23: the desktop serves several models and routes a request by what it holds, when none is named."""
    monkeypatch.setenv("BOOKCASTER_DIRECTOR_URL", DIR)
    monkeypatch.delenv("BOOKCASTER_DIRECTOR_MODEL", raising=False)
    b = {"model": "small", "messages": []}
    assert D.named(b, DIR) == {"messages": []} and b["model"] == "small"
    assert D.named(b, BOX) == b                                   # the box's own model is named as it was
    monkeypatch.setenv("BOOKCASTER_DIRECTOR_MODEL", "big")
    assert D.named(dict(b, model="big"), DIR)["model"] == "big"   # a model set by hand is named
    for f in ("tts_reader/score.py", "tools/shot_flow.py", "tts_reader/speakers.py"):
        assert "director.named(" in (ROOT / f).read_text(), f
