"""A held pose given as a word ("lying", "sitting") reads as its short name in the video step's words (12-02: a hand-put
"Baby Jesus in the manger" came as "lying" and POSE_WORDS["lying"] failed the whole video)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as SF  # noqa: E402


def test_pose_hold_takes_pose_words(monkeypatch):
    monkeypatch.setattr(SF, "describe", lambda book, w, dress: "the baby in white")
    monkeypatch.setattr(SF, "_shot_dress", lambda cx, s: None)
    monkeypatch.setattr(SF, "_side", lambda s, w: "")
    monkeypatch.setattr(SF.RG, "Book", lambda b: b)
    cx = SimpleNamespace(book=Path("."))
    out = SF._pose_hold(cx, {"pose_held": {"Baby": "lying", "Mary": "standing", "X": "floating"}})
    assert out == " The baby in white stays lying down throughout."
    # a pose that changes in the shot is not held
    assert SF._pose_hold(cx, {"pose_held": {"Baby": "lying"}, "pose_after": {"Baby": "sitting"}}) == ""
    assert SF._pose_hold(cx, {"pose_held": {"Baby": "lie"}, "pose_after": {"Baby": "lying"}}) != ""


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
