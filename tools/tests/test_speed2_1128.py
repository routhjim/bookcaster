"""11-28: a director's try that mends nothing is not asked again; its conversation is marked for the server to
keep; letting a kept scene go never writes over the staged scene's record."""
import importlib.util
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as SF  # noqa: E402


def test_a_try_with_no_fewer_faults_is_the_last():
    assert SF._retry_worth(None, 6)                 # after the first try: asked again
    assert SF._retry_worth((6, "r1"), 2)            # fewer faults: once more
    assert not SF._retry_worth((6, "r1"), 6)        # the same faults again
    assert not SF._retry_worth((2, "r2"), 5)


def test_the_conversation_so_far_is_marked_for_the_server(monkeypatch):
    sent = {}

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout=0):
        sent.update(json.loads(req.data))
        return R(json.dumps({"choices": [{"message": {"content": "ok"}}],
                             "usage": {"prompt_tokens_details": {"cached_tokens": 12}}}).encode())
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]
    assert SF._converse("http://x", "m", msgs, prefix=3) == ("ok", 12)
    assert sent["strata_prefix"] == {"messages": 3}
    sent.clear()
    SF._converse("http://x", "m", msgs[-1:])        # a question of its own: nothing marked
    assert "strata_prefix" not in sent


def test_letting_a_scene_go_writes_its_own_file():
    p = Path(__file__).resolve().parents[1] / "assets" / "scenes" / "scene.py"
    src = p.read_text()
    ns = {}
    exec(src[src.index("def result_name"):src.index("def main()")], ns)
    assert ns["result_name"]() == "result.json"
    assert ns["result_name"](True) == "release.json"
    assert 'odir / result_name(a.release)' in src


def test_a_restaged_shot_takes_its_wide_at_once_and_a_songs_answers_are_keyed_on_how_they_are_asked():
    src = (Path(__file__).resolve().parents[1] / "assets" / "scenes" / "speakers.py").read_text()
    assert 'if t["n"] >= MAX_TRIES or restaged(c):' in src
    assert SF.SONG_ASK_REV and '(SONG_ASK_REV if song else "")' in Path(SF.__file__).read_text()
