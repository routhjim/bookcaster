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
