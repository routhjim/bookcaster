"""A retry for arms the drawing lost is drawn nearer the engine frame (12-10: 8 of 27 sitting-room keys kept no
arms after a words-only retry)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "redraw"))
import accept as A  # noqa: E402


def _run(fails, missing=()):
    d = Path(tempfile.mkdtemp())
    sd = d / "pl_g01"
    sd.mkdir()
    (sd / "job.json").write_text(json.dumps({"characters": {"a": {"id": "man_x_01"}}}))
    A.RD.entry_facts = lambda fig: {"missing_layers": list(missing)} if fig == "man_x_01" else {}
    (sd / "truth.json").write_text(json.dumps({"shots": {"s01": {"things": []}}}))
    job = {"id": "k1", "prompt": "P.", "seed": 7, "path": str(d / "k1.png"), "init": {"image": "x", "strength": 0.8}}
    (d / "image_jobs.jsonl").write_text(json.dumps(job) + "\n")
    (d / "meta.json").write_text(json.dumps({"k1": {"scene": "pl_g01", "cam": "s01", "people": [
        {"key": "a", "box": [0, 0, 1, 1], "head_to_camera_deg": 0, "posture": "sitting", "body_to_camera_deg": 0,
         "nearer_shoulder": "left"}]}}))
    for n in ("neck_eval", "colour_eval", "wear_eval", "lit_eval", "face_eval", "action_eval", "hair_eval"):
        setattr(A, n, lambda *a, **k: None)
    A.look_eval = lambda *a, **k: None
    A.item_fails = lambda rec: {"a": list(fails)}
    A.worth_again = lambda f: True
    out = d / "retry.jsonl"
    A.cmd_retry({"out": str(d), "scenes": [str(sd)], "cast": {}}, {"k1": {"people": {}}}, out)
    return json.loads(out.read_text().splitlines()[0])


def test_arms_lost_is_drawn_nearer_the_engine_frame():
    j = _run(["arms", "arms lost"])
    assert j["init"]["strength"] == A.ARMS_LOST_STRENGTH and j["seed"] == 1007


def test_other_misses_keep_the_strength():
    assert _run(["neck"])["init"]["strength"] == 0.8


def test_not_nearer_a_figure_built_without_a_layer_the_person_wears():
    """12-28: his sheet and the key's words have a cloak, his figure none; drawn nearer the engine frame he lost it."""
    j = _run(["arms", "arms lost"], missing=["dark blue wool cloak"])
    assert j["init"]["strength"] == 0.8 and j["seed"] == 1007
