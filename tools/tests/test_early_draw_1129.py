"""Keys drawn while their place is staged: which of them the drawing phase keeps, and the early drawer's inbox."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import early as E          # noqa: E402
import story_keys as SK    # noqa: E402


def _row(i, d, prompt="Orla by the pump"):
    return json.dumps({"id": i, "prompt": prompt, "seed": 7, "path": str(d / f"{i}.png")})


def _place(tmp_path, drawn=("g1", "g2"), logged=("g1", "g2")):
    early, run = tmp_path / "early", tmp_path / "run"
    (early / "pl_g01").mkdir(parents=True)
    run.mkdir()
    (early / "pl_g01" / "image_jobs.jsonl").write_text("\n".join(_row(i, early / "pl_g01") for i in ("g1", "g2")) + "\n")
    for i in drawn:
        (early / "pl_g01" / f"{i}.png").write_bytes(b"picture " + i.encode())
    (early / "early.log").write_text("".join(json.dumps({"id": i, "s": 9.0}) + "\n" for i in logged))
    return early, run


def test_a_picture_drawn_early_is_kept_and_not_drawn_again(tmp_path):
    early, run = _place(tmp_path)
    rows = [_row(i, run) for i in ("g1", "g2", "g3")]
    assert [json.loads(r)["id"] for r in SK.early_kept(rows, early)] == ["g3"]
    assert (run / "g1.png").read_bytes() == b"picture g1" and not (run / "g3.png").exists()


def test_a_job_with_other_words_is_drawn(tmp_path):
    early, run = _place(tmp_path)
    rows = [_row("g1", run, prompt="Orla and Tam by the pump"), _row("g2", run)]
    assert [json.loads(r)["id"] for r in SK.early_kept(rows, early)] == ["g1"]
    assert not (run / "g1.png").exists()


def test_a_picture_not_reported_drawn_is_drawn(tmp_path):
    early, run = _place(tmp_path, logged=("g1",))
    assert [json.loads(r)["id"] for r in SK.early_kept([_row("g1", run), _row("g2", run)], early)] == ["g2"]
    early, run = _place(tmp_path / "b", drawn=("g1",))
    assert [json.loads(r)["id"] for r in SK.early_kept([_row("g1", run), _row("g2", run)], early)] == ["g2"]


def test_no_early_drawing_at_all(tmp_path):
    (tmp_path / "run").mkdir()
    rows = [_row("g1", tmp_path / "run")]
    assert SK.early_kept(rows, tmp_path / "early") == rows


def test_the_inbox_gives_whole_lines_once(tmp_path):
    f = tmp_path / "inbox.jsonl"
    assert E.take(f, 0) == ([], 0)
    f.write_text('{"run": "a"}\nnot json\n{"en')
    msgs, pos = E.take(f, 0)
    assert msgs == [{"run": "a"}]
    with f.open("a") as h:
        h.write('d": true}\n')
    assert E.take(f, pos)[0] == [{"end": True}]


def test_groups_are_drawn_in_turn_and_the_waiting_ones_left_at_the_end(tmp_path, monkeypatch, capsys):
    import os
    import threading
    srv, ok, jobs = tmp_path / "srv", tmp_path / "ok", tmp_path / "jobs"
    srv.write_text('#!/bin/bash\nwhile read -r l; do sleep 0.3; echo "$l" | sed \'s/, "prompt".*/}/\'; done\n')
    ok.write_text("#!/bin/bash\nexit 0\n")
    jobs.write_text('#!/bin/bash\nexit 0\n')
    for f in (srv, ok, jobs):
        os.chmod(f, 0o755)
    inbox = tmp_path / "inbox.jsonl"
    msgs = []
    for g in ("a", "b", "c"):
        (tmp_path / g).mkdir()
        (tmp_path / g / "image_jobs.jsonl").write_text(_row(g, tmp_path / g) + "\n")
        msgs.append(json.dumps({"scenes": [g], "run": str(tmp_path / g / "run.json"), "out": str(tmp_path / g)}))
    inbox.write_text(msgs[0] + "\n")
    monkeypatch.setattr(E, "POLL_S", 0.05)
    monkeypatch.setattr(sys, "argv", ["early.py", str(inbox), "--set", "s", "--guides-py", str(ok), "--image-py", str(srv),
                                      "--py", str(jobs)])

    def later():
        import time
        time.sleep(0.15)                       # while the first group is being drawn
        with inbox.open("a") as h:
            h.write(msgs[1] + "\n" + msgs[2] + "\n" + '{"end": true}\n')
    threading.Thread(target=later).start()
    assert E.main() == 0
    out = capsys.readouterr().out
    assert '{"id": "a"' in out and '"id": "b"' not in out and "2 group(s) left" in out


def _check(d, ids, action="stands", result=True):
    d.mkdir(parents=True, exist_ok=True)
    out = d / "check_result.json"
    (d / "check.json").write_text(json.dumps({"out": str(out), "pose_model": "m", "items": [
        {"id": i, "redraw": str(d / f"{i}.png"), "engine": f"/seq/{i}.png", "people": [{"key": "a", "action": action}]}
        for i in ids]}))
    if result:
        out.write_text(json.dumps({i: {"people": {"a": {"neck_ok": True}}} for i in ids}))
    return d / "check.json"


def test_checks_made_early_are_kept_for_the_same_entry_only(tmp_path):
    early, run = tmp_path / "early", tmp_path / "run"
    _check(early / "pl_g01", ["g1", "g2"])
    _check(early / "pl_g02", ["g3"], action="sits")
    _check(early / "pl_g03", ["g4"], result=False)                # its check never finished
    cp = _check(run, ["g1", "g2", "g3", "g4", "g5"], result=False)
    assert SK.early_checked(cp, early, {"g1", "g3", "g4"}) == 1   # g2 was drawn again, g3's entry changed
    cfg = json.loads(cp.read_text())
    assert list(json.loads(Path(cfg["have"]).read_text())) == ["g1"] and len(cfg["items"]) == 5


def test_no_early_check_leaves_the_list_as_it_was(tmp_path):
    cp = _check(tmp_path / "run", ["g1"], result=False)
    before = cp.read_text()
    assert SK.early_checked(cp, tmp_path / "early", {"g1"}) == 0 and cp.read_text() == before
