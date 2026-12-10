"""A stretch's keys folder takes the place's newest keys (story_keys.newest_keys): a render of 2:10-5:00 after the
0-5:00 keys were drawn again used the night before's keys, and shots with no key there were held stills (12-10)."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import story_keys as SK  # noqa: E402


def test_newer_and_missing_keys_are_taken(tmp_path):
    old, new = tmp_path / "plan_130-300", tmp_path / "plan_0-300"
    old.mkdir(); new.mkdir()
    (old / "a_s0.png").write_bytes(b"old")
    t = time.time() - 3600
    os.utime(old / "a_s0.png", (t, t))
    for n in ("a", "b"):
        (new / f"{n}_s0.png").write_bytes(b"new")
        (new / f"{n}.shot_facts.txt").write_text("facts")
    (new / "c_s0.png").write_bytes(b"new")
    assert SK.newest_keys(old, ["a", "b"]) == 2
    assert (old / "a_s0.png").read_bytes() == b"new" and (old / "b_s0.png").exists()
    assert (old / "b.shot_facts.txt").exists() and not (old / "c_s0.png").exists()
    assert (old / "a_s0.png").stat().st_mtime > t + 3000          # (stamped now: clips from the old key are older)
    assert SK.newest_keys(old, ["a", "b"]) == 0                     # (already the newest)


def test_own_newer_key_is_kept(tmp_path):
    a, b = tmp_path / "p1", tmp_path / "p2"
    a.mkdir(); b.mkdir()
    (b / "x_s0.png").write_bytes(b"older")
    t = time.time() - 60
    os.utime(b / "x_s0.png", (t, t))
    (a / "x_s0.png").write_bytes(b"mine")
    assert SK.newest_keys(a, ["x"]) == 0 and (a / "x_s0.png").read_bytes() == b"mine"
