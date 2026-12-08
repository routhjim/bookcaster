"""A room's set asks for the models its pieces were made as (12-08: the hangar's drawing was read to show its crate
no more; the fit kept for the crate went, the room's scale moved by a sixth, nothing was fitted anew so the pieces
were not looked through again, and the set asked for fourteen models at sizes nothing had been made at. Each of them
then stood as the library's nearest "work piece", one 12 m row of lockers, and every still of the set was black)."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A))
sys.path.insert(0, str(A / "sets"))
sys.path.insert(0, str(A / "places"))


def test_a_fit_that_went_is_a_change():
    import story_keys as S
    had = {"p1": {}, "p4": {}, "s2": {}}
    assert S.fits_changed(had, {"p1": {}, "s2": {}}, {})            # the crate's fit is gone, nothing fitted anew
    assert S.fits_changed(had, dict(had, s3={}), {"s3": {}})        # one fitted now
    assert not S.fits_changed(had, dict(had), {})                   # as it was: the pieces stand as they were made


def test_no_other_work_piece_stands_in(monkeypatch):
    import place_build as B
    recs = [{"asset_id": "work_piece_gen_aaaaaa_01_tr", "size_m": [1.0, 12.0, 1.0]},
            {"asset_id": "bed_gen_bbbbbb_01_tr", "size_m": [2.0, 1.0, 0.5]}]
    res = {"pieces": [
        {"id": "s4", "kind": "work_piece", "status": "generate", "nearest": {"asset_id": recs[0]["asset_id"], "score": 0.2}},
        {"id": "p2", "kind": "bed", "status": "generate", "nearest": {"asset_id": recs[1]["asset_id"], "score": 0.4}},
        {"id": "s5", "kind": "work_piece", "status": "library", "asset_id": recs[0]["asset_id"]}]}
    monkeypatch.setattr(B.P, "load_records", lambda lib: recs)
    monkeypatch.setattr(B.P, "period_records", lambda spec, r: r)
    monkeypatch.setattr(B.P, "resolve", lambda pieces, r, made_serves=True: res)
    rec, _ = B.records_for({"pieces": []}, None)
    assert "s4" not in rec                       # a locker is not stood as another work piece
    assert rec["p2"]["asset"] == recs[1]["asset_id"]     # a bed still stands as the nearest bed until its own is made
    assert rec["s5"]["asset"] == recs[0]["asset_id"]
