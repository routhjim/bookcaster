"""Each book's place is staged in its own set (tools/assets/scenes/from_plan.py --set, story_keys.py).

Two books each had a place called "Ship Deck (outside)"; the staging step looked its set up in the library by the
place's name, took the other book's deck, and every shot of the second book stood its people at the middle of a set
they were not planned in, with a stranger of that set's crowd filling the frame (12-13).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import staging_synth as S  # noqa: E402
import from_plan as FP  # noqa: E402

CAST = {"Alder": {"key": "a", "id": "fig_a"}}
SHOT = {"kind": "quiet", "framing": "medium", "place": "Ship Deck (outside)", "room": "a ship's deck",
        "fixtures": ["table"], "people": [{"name": "Alder", "pose": "standing", "at": "by the table", "facing": ""}]}


def two_books(tmp_path, monkeypatch):
    lib = S.make_library(tmp_path, [{"name": "table", "position": [1.0, 0.5], "size": [1.2, 0.7, 0.8]}],
                         set_id="aaa_ship_deck_outside_01")
    S.add_character(lib, "fig_a")
    for sid in ("aaa_ship_deck_outside_01", "zzz_ship_deck_outside_01"):
        d = lib / "set" / sid
        if not d.exists():
            shutil.copytree(lib / "set" / "aaa_ship_deck_outside_01", d)
        for f, key in (("spec.json", "place"), ("asset.json", None)):
            j = json.loads((d / f).read_text())
            if key:
                j[key] = SHOT["place"]
            else:
                j["id"] = sid
            (d / f).write_text(json.dumps(j))
    monkeypatch.setattr(FP.C, "LIBRARY", lib)
    (tmp_path / "plan.json").write_text(json.dumps({"s1": [SHOT]}))
    (tmp_path / "shots.txt").write_text("s1")
    (tmp_path / "cast.json").write_text(json.dumps(CAST))
    return lib


def staged_set(tmp_path, monkeypatch, extra):
    out = tmp_path / "out"
    shutil.rmtree(out, ignore_errors=True)
    monkeypatch.setattr(sys, "argv", ["from_plan.py", str(tmp_path / "plan.json"), str(tmp_path / "shots.txt"),
                                      str(tmp_path / "cast.json"), str(out)] + extra)
    FP.main()
    return {json.loads(p.read_text())["set"] for p in out.glob("pl_g*.json")}


def test_the_set_given_is_the_set_staged_even_when_another_book_has_a_place_of_that_name(tmp_path, monkeypatch):
    two_books(tmp_path, monkeypatch)
    assert staged_set(tmp_path, monkeypatch, ["--set", "aaa_ship_deck_outside_01"]) == {"aaa_ship_deck_outside_01"}
    assert staged_set(tmp_path, monkeypatch, ["--set", "zzz_ship_deck_outside_01"]) == {"zzz_ship_deck_outside_01"}


def test_story_keys_gives_the_staging_step_its_places_own_set():
    src = (Path(__file__).resolve().parents[1] / "assets" / "story_keys.py").read_text()
    for call in src.split('HERE / "scenes" / "from_plan.py"')[1:]:
        assert '"--set", self.places[place]["set"]' in call.split("from_plan.log" if "from_plan.log" in call[:600] else "drift.log")[0]
