"""A place the plan names at a piece that was not made is the floor where it would have stood (sets/place_build.py
build): one unmade broom stopped a whole stable, none of its 46 shots staged (12-11). Made-up room, no engine."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_piece_base_1120 as T  # noqa: E402

PB, P = T.PB, T.P


def test_a_place_at_an_unmade_piece_is_the_floor_and_reported(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    (lib / "prop").mkdir(parents=True)
    sp = T.spec_of([T.piece("p1", "table", ["at the table"]),
                    T.piece("p3", "work_piece", ["beneath the brooms"], "wall")], [],
                   {"at the table": "p1", "beneath the brooms": "p3"})

    def records_for(spec, library):          # (the broom has no record: it was not made)
        rec = {p["id"]: {"asset": f"{p['kind']}_x", "size_m": [0.6, 0.6, 0.95]} for p in spec["pieces"]
               if p["id"] != "p3"}
        return rec, P.resolve(spec["pieces"], [])
    monkeypatch.setattr(PB, "records_for", records_for)
    out, named, rep = PB.build(json.loads(json.dumps(sp)), "set_x", lib)
    assert named["beneath the brooms"] == "floor" and named["at the table"] == "table"
    assert rep["named_places"]["beneath the brooms"] == "floor"
    assert rep["places_on_floor"] == ["beneath the brooms"]


def test_a_place_at_a_made_piece_with_no_room_for_it_is_the_floor(tmp_path, monkeypatch):
    """A coiled rope made but with no free floor stopped a ship's deck and its 18 shots (12-13)."""
    lib = tmp_path / "lib"
    (lib / "prop").mkdir(parents=True)
    sp = T.spec_of([T.piece("p1", "table", ["at the table"]),
                    T.piece("p2", "work_piece", ["by the ropes"])], [],
                   {"at the table": "p1", "by the ropes": "p2"})

    def records_for(spec, library):          # (the rope is made, but far longer than the room)
        rec = {p["id"]: {"asset": f"{p['kind']}_x", "size_m": [0.6, 0.6, 0.95] if p["id"] != "p2" else [0.5, 40, 1]}
               for p in spec["pieces"]}
        res = P.resolve(spec["pieces"], [])
        for r in res["pieces"]:              # (every piece made: found in the library)
            r["status"] = "library"
        return rec, res
    monkeypatch.setattr(PB, "records_for", records_for)
    out, named, rep = PB.build(json.loads(json.dumps(sp)), "set_x", lib)
    assert named["at the table"] == "table"
    assert named["by the ropes"] == "floor" and rep["places_on_floor"] == ["by the ropes"]
