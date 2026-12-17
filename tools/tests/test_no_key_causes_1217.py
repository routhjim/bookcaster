"""Two causes of shots left without a key (12-17): the second-draw step ended on a picture with words painted into
it, so nothing of the place was drawn again; and the face gate's tight square alone threw out a human face."""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "redraw"))
import facegate as FG  # noqa: E402
import test_arms_lost_retry_1210 as R  # noqa: E402
from test_face_gate_1118 import _Two, _due_person  # noqa: E402


def test_the_retry_step_does_not_end_on_a_picture_fault(monkeypatch):
    import json
    import tempfile
    A = R.A
    d = Path(tempfile.mkdtemp())
    sd = d / "pl_g01"
    sd.mkdir()
    (sd / "truth.json").write_text(json.dumps({"shots": {"s01": {"things": []}}}))
    (d / "image_jobs.jsonl").write_text(json.dumps({"id": "k1", "prompt": "P.", "seed": 7, "path": str(d / "k1.png"),
                                                    "init": {"image": "x", "strength": 0.8}}) + "\n")
    (d / "meta.json").write_text(json.dumps({"k1": {"scene": "pl_g01", "cam": "s01", "people": []}}))
    for n in ("neck_eval", "colour_eval", "wear_eval", "lit_eval", "face_eval", "action_eval", "hair_eval", "look_eval"):
        monkeypatch.setattr(A, n, lambda *a, **k: None)
    monkeypatch.setattr(A, "item_fails", lambda rec: {"picture": ["lettered"]})
    out = d / "retry.jsonl"
    A.cmd_retry({"out": str(d), "scenes": [str(sd)], "cast": {}}, {"k1": {"people": {}}}, out)
    j = json.loads(out.read_text().splitlines()[0])
    assert j["id"] == "k1__x" and j["seed"] == 1007 and "Nothing is written" in j["prompt"]


def test_a_face_called_a_statue_up_close_and_human_from_wider_is_not_blocked():
    im = Image.new("RGB", (1152, 640))
    got = FG.ask(_Two("statue", "human"), im, _due_person())
    assert got["human_face_ok"] is None and got["human_face"] == "statue" and got["human_face_wide"] == "human"


def test_a_face_called_no_human_face_in_both_looks_still_fails():
    im = Image.new("RGB", (1152, 640))
    assert FG.ask(_Two("statue", "creature"), im, _due_person())["human_face_ok"] is False
