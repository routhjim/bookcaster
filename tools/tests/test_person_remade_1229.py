"""A person made again makes the places that show them stale (12-29).

A look given anew (a photograph, new words) made a new sheet and a new LoRA; the places already cast and drawn kept
the person as they had been, their steps marked done: 151 of a poem's 166 keys showed the narrator from before his
photograph. A place's cast step is done only while none of its people's sheets is newer than it, its drawing only
while none of their LoRAs is.
"""
import os
import sys
import time
import types
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "scenes"), str(A / "img3d")]
import story_keys as SK  # noqa: E402


def story(tmp: Path, files: dict):
    """A stand-in for Story with one place of two people; files: {name: {"sheet": path, "lora": path}}."""
    d = tmp / "place"
    d.mkdir(parents=True, exist_ok=True)
    s = types.SimpleNamespace(d=lambda place: d, people_of=lambda place: list(files), person=lambda n: files[n],
                              shots_of=lambda place: [])
    s.remade_since = types.MethodType(SK.Story.remade_since, s)
    s.done = types.MethodType(SK.Story.done, s)
    return s, d


def put(p: Path, when: float):
    p.write_text("x")
    os.utime(p, (when, when))


def test_a_newer_lora_makes_the_drawing_stale_and_a_newer_sheet_the_cast(tmp_path):
    now = time.time()
    f = {"Ann": {"sheet": str(tmp_path / "ann.png"), "lora": str(tmp_path / "ann.safetensors")},
         "Bo": {"sheet": str(tmp_path / "bo.png"), "lora": str(tmp_path / "bo.safetensors")}}
    for v in f.values():
        put(Path(v["sheet"]), now - 500)
        put(Path(v["lora"]), now - 400)
    s, d = story(tmp_path, f)
    for step in ("cast", "pass", "stage", "redraw", "keys", "drawn"):
        put(d / f".done_{step}", now - 300)
    assert all(s.done("p", st) for st in ("cast", "pass", "stage", "redraw", "keys", "drawn"))
    put(Path(f["Bo"]["lora"]), now - 100)                    # Bo's LoRA trained again after the place was drawn
    assert s.remade_since("p", "lora", now - 300) == ["Bo"]
    assert not s.done("p", "redraw") and not s.done("p", "drawn")
    assert s.done("p", "cast") and s.done("p", "stage") and s.done("p", "keys")     # (their own files are not newer)
    put(Path(f["Ann"]["sheet"]), now - 50)                   # Ann's sheet drawn again after the place was cast
    assert not s.done("p", "cast")
    put(d / ".done_cast", now)                               # the step run again: done again, no loop
    put(d / ".done_redraw", now)
    assert s.done("p", "cast") and s.done("p", "redraw")


def test_someone_with_no_file_of_their_own_changes_nothing(tmp_path):
    now = time.time()
    s, d = story(tmp_path, {"Dog": {"sheet": "", "lora": str(tmp_path / "missing.safetensors")}})
    put(d / ".done_redraw", now - 10)
    assert s.remade_since("p", "lora", now - 10) == [] and s.done("p", "redraw")
    s.person = lambda n: (_ for _ in ()).throw(KeyError(n))  # (no build record at all)
    assert s.done("p", "redraw")
