"""The pieces a set lacks are made each once, two at a time (assets/places/generate.py make_all)."""
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assets" / "places"))
sys.path.insert(0, str(HERE.parent / "assets"))
import generate as G  # noqa: E402


def test_each_asset_is_made_once_and_two_at_a_time(tmp_path):
    todo = [{"request": {"asset_id": a}} for a in ("x_tr", "y_tr", "x_tr", "z_tr", "x_tr")]
    now, most, calls, lock = [0], [0], [], threading.Lock()

    def fake(req, library, seed):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
            calls.append(req["asset_id"])
        time.sleep(0.05)
        with lock:
            now[0] -= 1
        return {"asset_id": req["asset_id"], "ok": True}
    made = G.make_all(todo, tmp_path, 11, make_=fake, jobs=2)
    assert sorted(calls) == ["x_tr", "y_tr", "z_tr"] and set(made) == {"x_tr", "y_tr", "z_tr"}
    assert most[0] == 2 and all(v["ok"] for v in made.values())
    assert G.make_all([], tmp_path, 11, make_=fake) == {}


def test_every_second_piece_is_shaped_on_the_drawing_card():
    """11-29: the drawings are all made first, and the drawing card then stood idle through every shape."""
    def piece(n, station="engine"):
        return {"request": {"asset_id": f"x{n}", "plan": {"steps": [
            {"step": "draw", "argv": ["line", "--line-cmd", "card05", "refs", "--", "draw"]},
            {"step": "shape", "station": station, "argv": ["line", "--line-cmd", station, "shape", "--", "shape", f"x{n}"]}]}}}
    ps = [piece(n) for n in range(5)]
    assert G.spread_shapes(ps, "card05") == 2
    where = [p["request"]["plan"]["steps"][1]["argv"][2] for p in ps]
    assert where == ["engine", "card05", "engine", "card05", "engine"]
    assert [p["request"]["plan"]["steps"][1]["station"] for p in ps][1] == "card05"
    assert ps[1]["request"]["plan"]["steps"][0]["argv"][2] == "card05"                 # (its drawing as it was)
    assert G.spread_shapes([piece(n) for n in range(4)], "igpu") == 0                  # (no card of its own)
    own = [piece(0), piece(1, "card05")]                                               # (a kind shaped there already)
    assert G.spread_shapes(own, "card05") == 0
    assert G.spread_shapes([{"request": {}}, {}], "card05") == 0
