"""A character sheet drawn as a cartoon face is caught and redrawn; a sheet that passed is not asked again (12-11)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import flow3d  # noqa: E402
import remake_chapter as R  # noqa: E402
from tts_reader import video  # noqa: E402


def _items(tmp):
    p = tmp / "refs" / "girl-1.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"doll")
    return [({"id": "ref_girl", "path": str(p), "seed": 1, "prompt": "a girl"}, {"name": "Girl", "age": 12, "gender": "woman"})]


def test_a_cartoon_face_fails_the_sheet(tmp_path=None):
    import tempfile
    tmp = Path(tmp_path or tempfile.mkdtemp())
    items = _items(tmp)
    seen = []
    old = R.vl_batch
    try:
        R.vl_batch = lambda q: (seen.extend(q), {x["id"]: {"age": "12", "gender": "woman", "cartoon": "b"} for x in q})[1]
        assert flow3d._sheet_verdicts(items) == {"ref_girl": ["style: a cartoon face"]}
        assert "cartoon" in seen[0]["ask"]
        R.vl_batch = lambda q: {x["id"]: {"age": "12", "gender": "woman", "cartoon": "a"} for x in q}
        assert flow3d._sheet_verdicts(items) == {}
    finally:
        R.vl_batch = old


def test_the_redraw_asks_for_a_real_face_and_a_passed_sheet_is_not_asked_again():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    items = _items(tmp)
    refs = tmp / "refs"
    prompts, asked = [], []
    olds = (flow3d._sheet_facts, R.vl_batch, video.draw_jobs)

    def judge(q):
        asked.extend(q)
        return {x["id"]: {"age": "12", "gender": "woman",
                          "cartoon": "b" if Path(x["image"]).read_bytes() == b"doll" else "a"} for x in q}

    def draw(jobs, refs_, log):
        for j in jobs:
            prompts.append(j["prompt"])
            Path(j["path"]).write_bytes(b"real")
    try:
        flow3d._sheet_facts = lambda plan, style, refs_: items
        R.vl_batch = judge
        video.draw_jobs = draw
        assert flow3d.check_sheets({}, "", refs, log=lambda *a: None) == {}
        assert "natural-sized eyes" in prompts[0] and "not a cartoon" in prompts[0]
        assert Path(items[0][0]["path"]).read_bytes() == b"real"
        ck = json.loads((refs / "sheet_checks.json").read_text())
        assert ck["passed"]["ref_girl"].startswith(f"{flow3d.SHEET_CHECK_V}:")
        n = len(asked)
        assert flow3d.check_sheets({}, "", refs, log=lambda *a: None) == {}
        assert len(asked) == n                    # passed as it stands: not asked again
        Path(items[0][0]["path"]).write_bytes(b"other")
        flow3d.check_sheets({}, "", refs, log=lambda *a: None)
        assert len(asked) > n                     # a changed sheet is asked again
    finally:
        flow3d._sheet_facts, R.vl_batch, video.draw_jobs = olds


def test_a_sheet_kept_as_it_was_is_not_rewritten():
    """Its file's time is what the LoRA follows: rewriting the same bytes would retrain it."""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    items = _items(tmp)
    refs = tmp / "refs"
    olds = (flow3d._sheet_facts, R.vl_batch, video.draw_jobs)
    p = Path(items[0][0]["path"])
    try:
        flow3d._sheet_facts = lambda plan, style, refs_: items
        R.vl_batch = lambda q: {x["id"]: {"age": "12", "gender": "woman", "cartoon": "b"} for x in q}
        video.draw_jobs = lambda jobs, r, log: None          # every redraw fails: the old sheet put back
        import os
        os.utime(p, (1, 1))
        flow3d.check_sheets({}, "", refs, log=lambda *a: None)
        assert p.read_bytes() == b"doll" and int(p.stat().st_mtime) == 1
    finally:
        flow3d._sheet_facts, R.vl_batch, video.draw_jobs = olds


def test_a_figure_is_made_again_when_its_sheet_was_redrawn():
    import hashlib
    import tempfile
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "tools" / "assets"))
    import story_keys as SK
    tmp = Path(tempfile.mkdtemp())
    sheet = tmp / "girl-1.png"
    sheet.write_bytes(b"real")
    sig = hashlib.sha1(b"real").hexdigest()[:16]
    me = SimpleNamespace(person=lambda n: {"sheet": str(sheet)}, cast={"Girl": "girl_x"})
    me._figure_rec = lambda n: {"sheet_sig": sig}
    assert not SK.Story._sheet_changed(me, "Girl")
    sheet.write_bytes(b"doll")
    assert SK.Story._sheet_changed(me, "Girl")
    me._figure_rec = lambda n: None                    # no figure yet: nothing to make again
    assert not SK.Story._sheet_changed(me, "Girl")


def test_a_sheet_that_passed_before_is_asked_only_the_new_question():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    items = _items(tmp) + [({"id": "ref_baby", "path": str(tmp / "refs" / "girl-1.png"), "seed": 1, "prompt": "b"},
                            {"name": "Baby", "age": 0, "infant": True})]
    refs = tmp / "refs"
    (refs / "sheet_checks.json").write_text(json.dumps({"failing": {}, "checked": 2, "redrawn": []}))
    asked = []
    olds = (flow3d._sheet_facts, R.vl_batch, video.draw_jobs)
    try:
        flow3d._sheet_facts = lambda plan, style, refs_: items
        R.vl_batch = lambda q: (asked.extend(q), {x["id"]: {k: {"age": "40", "cartoon": "a"}.get(k, "x")
                                                             for k in x["ask"]} for x in q})[1]
        video.draw_jobs = lambda jobs, r, log: None
        assert flow3d.check_sheets({}, "", refs, log=lambda *a: None) == {}     # its age (40) never asked
        assert [list(x["ask"]) for x in asked] == [["cartoon"]]                  # the baby: nothing asked
        assert set(json.loads((refs / "sheet_checks.json").read_text())["passed"]) == {"ref_girl", "ref_baby"}
    finally:
        flow3d._sheet_facts, R.vl_batch, video.draw_jobs = olds
