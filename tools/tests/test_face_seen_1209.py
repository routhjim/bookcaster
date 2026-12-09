"""A made figure's face is looked at: a blank eye has it made again, once (the user's girl, 12-09)."""
import json
import sys
import tempfile
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "scenes")]


def test_the_answer_is_read_plainly():
    import concept as CO
    f = lambda txt: CO.face_seen("x.png", lambda rows: {"face": {"eyes": txt}})        # noqa: E731
    assert f("Both.")["eyes"] is True and f("one")["eyes"] is False
    assert f("none")["eyes"] is False and f("hidden")["eyes"] is None and f("I cannot tell")["eyes"] is None
    assert "one at a time" in CO.FACE_ASK and f("both")["rev"] == CO.FACE_REV
    # (a model that reasons aloud: its answer line is what counts, not a word on the way to it)
    long = "Looking at each eye separately:\n- right eye: pale, no iris; each one differs\n- left eye: dark iris\n\nANSWER: one"
    assert f(long)["eyes"] is False and f("Each one has an iris.\n**Answer:** both")["eyes"] is True
    assert f("Looking at each one of the eyes, both seem")["eyes"] is None            # (cut off: no verdict)


def test_a_blank_eye_remakes_the_figure_once_and_then_it_stays():
    import story_keys as SK
    import concept
    CO_REV = concept.FACE_REV
    w = Path(tempfile.mkdtemp())
    close = w / "w" / "scenes" / "check_X" / "close.png"
    close.parent.mkdir(parents=True)
    close.write_bytes(b"png")
    asked = []

    def seeing(kind, jid, logf, cmd):
        asked.append(jid)
        Path(cmd[-1]).write_text(json.dumps({"eyes": False, "a": "one", "rev": CO_REV}))
        return 0
    old, SK.seeing = SK.seeing, seeing
    try:
        me = type("K", (), {"whole": True, "FACE_REMAKES": 1})()
        blank = lambda: SK.Story._face_blank(me, "Lio", w)                     # noqa: E731
        assert blank() is True and len(asked) == 1 and (w / "face_remakes").read_text() == "1"
        assert blank() is False and len(asked) == 1                       # (the same view: not asked again; made once)
        (w / "face_remakes").unlink()
        Path(close.with_name("face.json")).write_text(json.dumps({"eyes": True, "rev": CO_REV, "of": close.stat().st_mtime_ns}))
        assert blank() is False and not (w / "face_remakes").exists()     # (both eyes: nothing)
        assert SK.Story._face_blank(me, "Lio", Path(tempfile.mkdtemp())) is False   # (no close view)
    finally:
        SK.seeing = old


def test_a_remake_for_a_blank_eye_takes_the_best_of_a_run_that_fails_its_gates():
    sk = (A / "story_keys.py").read_text()
    assert 'if "glass" in remake or "blank eye" in remake:' in sk and "FACE_REMAKES = 2" in sk
