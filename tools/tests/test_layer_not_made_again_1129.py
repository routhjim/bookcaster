"""11-29: an outer layer that failed is not made again from the same drawings and the same fit (img3d/cast_char.py).
It was drawn, shaped and fitted again at every set's stances, and failed the same way each time. Made-up files."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "img3d"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets"))
import cast_char as CC  # noqa: E402


def test_the_same_drawings_and_fit_are_the_same_word_and_a_change_of_any_is_another(tmp_path):
    sheet, fit = tmp_path / "sheet.png", tmp_path / "fit.py"
    sheet.write_bytes(b"one")
    fit.write_text("a = 1")
    jobs = [{"prompt": "a cloak worn over a figure", "seed": 5, "size": [8, 12]}]
    w = CC.layer_tried(jobs, sheet, 12, fit)
    assert w == CC.layer_tried([dict(jobs[0], path="elsewhere")], sheet, 12, fit)
    assert w != CC.layer_tried([dict(jobs[0], seed=6)], sheet, 12, fit)
    assert w != CC.layer_tried(jobs, sheet, 14, fit)
    fit.write_text("a = 2")
    assert w != CC.layer_tried(jobs, sheet, 12, fit)
    fit.write_text("a = 1")
    sheet.write_bytes(b"two")
    assert w != CC.layer_tried(jobs, sheet, 12, fit)


def test_only_a_failure_from_the_same_word_stands(tmp_path):
    rec = tmp_path / "layer.json"
    assert not CC.layer_failed_as(rec, "abc")                       # (never tried)
    rec.write_text(json.dumps({"ok": False, "report": {}}))
    assert not CC.layer_failed_as(rec, "abc")                       # (an older record: tried once more)
    rec.write_text(json.dumps({"ok": False, "tried": "abc"}))
    assert CC.layer_failed_as(rec, "abc") and not CC.layer_failed_as(rec, "abd")
    rec.write_text(json.dumps({"ok": True, "tried": "abc"}))
    assert not CC.layer_failed_as(rec, "abc")
