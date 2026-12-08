"""12-08: 73 of 290 staged cameras were in no scene record. The editor, letting a kept scene go when the staging
ends, wrote the last render's record over the whole one the staging had just written; a camera not in the record has
no guides, so no drawing: 65 shots of one story had no key and no reason."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "assets" / "scenes"))
import speakers as SP  # noqa: E402


def test_the_whole_record_is_written_after_the_kept_scene_is_let_go():
    with tempfile.TemporaryDirectory() as td:
        odir = Path(td)
        calls = []

        def let_go():                    # the editor's own write when the kept scene goes: the last round only
            calls.append("let go")
            (odir / "result.json").write_text(json.dumps({"shots": [{"name": "s19"}]}))
        old = SP.release_scene
        SP.release_scene = let_go
        try:
            SP.write_record(odir, {"shots": [{"name": "s18"}, {"name": "s19"}]})
        finally:
            SP.release_scene = old
        assert calls == ["let go"]
        assert [s["name"] for s in json.loads((odir / "result.json").read_text())["shots"]] == ["s18", "s19"]


def test_a_kept_scene_is_let_go_once():
    ran = []
    old_run, SP._KEPT[:] = SP.subprocess.run, ["spec.json"]
    SP.subprocess.run = lambda cmd, **kw: ran.append(cmd[-2:])
    try:
        SP.release_scene()
        SP.release_scene()               # (the exit hook after write_record: nothing left to let go)
    finally:
        SP.subprocess.run = old_run
        SP._KEPT[:] = []
    assert ran == [["spec.json", "--release"]]


def test_the_editor_does_not_write_a_parked_scenes_record_again():
    src = (ROOT / "tools" / "assets" / "scenes" / "ue" / "scene_job.py").read_text()
    park = src.index("yield PARK")
    assert 'r["_parked"] = True' in src[park - 200:park] and 'if not r.pop("_parked", None):' in src[park:]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
