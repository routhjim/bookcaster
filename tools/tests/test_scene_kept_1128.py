"""11-28: the engine keeps a posed scene between staging rounds: a job with the same scene and poses renders only
its cameras; any other job lets the kept scene go first. The engine is stood in for; made-up jobs only."""
import importlib.util
import json
import sys
import types
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"


def load(tmp_path):
    class Any:                               # stands in for whatever the editor module is asked for
        def __getattr__(self, k): return Any()
        def __call__(self, *a, **k): return Any()
    sys.modules.setdefault("unreal", Any())
    sys.__dict__.pop("_scene_job_kept", None)
    try:
        sp = importlib.util.spec_from_file_location("scene_job_t", A / "scenes" / "ue" / "scene_job.py")
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
    except Exception as e:                   # (the editor's own modules are not here)
        import pytest
        pytest.skip(f"scene_job needs the editor: {e}")
    seen = []

    def fake(job, keep=False):               # poses once, then stills per pass, as _run does
        seen.append(("posed", job["id"]))
        try:
            while True:
                yield
                seen.append(("stills", job["id"], [c["name"] for c in job["cameras"]]))
                m._dump({"ok": True, "id": job["id"], "shots": [c["name"] for c in job["cameras"]]}, job["result"])
                if not keep:
                    break
                yield m.PARK
                nj = m.KEPT.pop("next")
                for k in ("cameras", "result", "out", "id"):
                    job[k] = nj[k]
        finally:
            seen.append(("cleanup", job["id"]))
        return {"ok": True, "id": job["id"]}
    m._run = fake
    return m, seen


def drive(m, job):
    g = m.run(job)
    try:
        while True:
            next(g)
    except StopIteration as e:
        return e.value


def job(tmp_path, jid, cams, who="orla", **kw):
    return dict({"id": jid, "characters": {who: {"yaw": 0}}, "cameras": [{"name": c} for c in cams],
                 "out": str(tmp_path), "result": str(tmp_path / f"{jid}.json")}, **kw)


def test_same_poses_go_on_and_other_poses_start_again(tmp_path):
    m, seen = load(tmp_path)
    assert drive(m, job(tmp_path, "r0", ["a", "b"], keep=True))["shots"] == ["a", "b"]
    assert drive(m, job(tmp_path, "r1", ["b"], keep=True))["shots"] == ["b"]          # the same scene: cameras only
    assert [s[0] for s in seen] == ["posed", "stills", "stills"]
    drive(m, job(tmp_path, "r2", ["b"], who="tam", keep=True))                          # someone else: run whole
    assert [s[0] for s in seen] == ["posed", "stills", "stills", "cleanup", "posed", "stills"]
    drive(m, job(tmp_path, "rel", [], release=True))
    assert seen[-1][0] == "cleanup" and not m.KEPT
    assert json.loads((tmp_path / "rel.json").read_text())["released"] is True


def test_a_job_that_does_not_keep_cleans_up_as_before(tmp_path):
    m, seen = load(tmp_path)
    assert drive(m, job(tmp_path, "one", ["a"]))["ok"] is True
    assert [s[0] for s in seen] == ["posed", "stills", "cleanup"] and not m.KEPT
