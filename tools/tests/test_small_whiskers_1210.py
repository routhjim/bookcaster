"""Small faces are asked whose whiskers they have; a miss there counts, never blocks (12-10: Watson drawn as a
second Holmes in wide shots)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "redraw"))
import facegate as FG  # noqa: E402
from PIL import Image  # noqa: E402


def _p(hh, sheet="s.png"):
    return {"sheet": sheet, "head_to_camera_deg": 5.0,
            "joints2d": {"FACIAL_L_Eye": [0.41, 0.30, 1], "FACIAL_R_Eye": [0.39, 0.30, 1],
                         "head_top": [0.40, 0.30 - hh * 0.4, 1], "chin": [0.40, 0.30 + hh * 0.6, 1]}}


class J:
    def __init__(self, sheet, drawn):
        self.a = [sheet, drawn]

    def ask(self, im, q, n, side):
        return self.a.pop(0)


def test_small_faces_are_due_and_big_ones_go_to_the_gate():
    assert FG.whiskers_due(_p(0.06)) and not FG.whiskers_due(_p(0.03))
    assert not FG.whiskers_due(_p(0.2)) and not FG.whiskers_due(_p(0.06, sheet=None))


def test_a_small_face_losing_its_moustache_counts_and_one_gaining_one_does_not_block(tmp_path):
    sheet = tmp_path / "s.png"
    Image.new("RGB", (64, 64)).save(sheet)
    fr = Image.new("RGB", (1152, 640))
    FG._SHEET_WHISKERS.clear()
    r = FG.ask_whiskers(J("moustache", "none"), fr, _p(0.06, str(sheet)))
    assert r.get("whiskers_lost") and r.get("whiskers_ok") is not False
    FG._SHEET_WHISKERS.clear()
    r = FG.ask_whiskers(J("none", "moustache"), fr, _p(0.06, str(sheet)))
    assert r.get("whiskers_ok") is None and r.get("whiskers_lost") and r.get("whiskers_small")
