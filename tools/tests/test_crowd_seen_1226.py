"""The place's own people are counted where they stand in a shot's frame when the staging stood no crowd for it,
and a key is marked as having a crowd only when some of them are in its frame. CPU only.
    ~/tts_reader/.venv/bin/python3 tools/tests/test_crowd_seen_1226.py"""
import json
import sys
import tempfile
from pathlib import Path
T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T / "assets")); sys.path.insert(0, str(T / "assets" / "redraw"))
import story_keys as SK
import redraw as RD
import setfacts as SFa
fails = []
def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    sd = td / "library" / "set" / "deck_01"
    sd.mkdir(parents=True)
    # the camera stands at the origin's south and looks north (+y): three of the crew ahead, one behind it, one a
    # hundred metres off, and a barrel that is nobody
    (sd / "spec.json").write_text(json.dumps({"size_m": [14, 14, 8], "crowd": "crew members in winter clothing", "fixtures": [
        {"name": "bystander", "asset": "b1", "position": [0.0, 4.0]},
        {"name": "bystander_2", "asset": "b2", "position": [1.5, 6.0]},
        {"name": "bystander_3", "asset": "b1", "position": [-1.5, 6.0]},
        {"name": "bystander_4", "asset": "b2", "position": [0.0, -9.0]},
        {"name": "bystander_5", "asset": "b1", "position": [0.0, 100.0]},
        {"name": "work_piece", "asset": "barrel", "position": [0.5, 3.0]}]}))
    north = {"position": [0.0, -3.0, 1.6], "target": [0.0, 4.0, 1.5], "focal_mm": 35}
    south = {"position": [0.0, -3.0, 1.6], "target": [0.0, -12.0, 1.5], "focal_mm": 35}
    east = {"position": [0.0, -3.0, 1.6], "target": [20.0, -3.0, 1.5], "focal_mm": 35}
    check("the set's own people are its bystander figures", len(SFa.bystanders(sd)) == 5)
    check("three stand ahead of a camera looking north", SFa.crowd_stood(sd, north) == {"heads": 3, "any": 3}, SFa.crowd_stood(sd, north))
    check("one behind it, seen when it looks south", SFa.crowd_stood(sd, south)["heads"] == 1)
    check("none where it looks east", SFa.crowd_stood(sd, east) == {"heads": 0, "any": 0})
    check("no camera: nothing can be told", SFa.crowd_stood(sd, {}) == {} and SFa.crowd_stood(None, north) == {})
    res = {"shots": [{"name": "s1", "camera": north}, {"name": "s2", "camera": east},
                     {"name": "s3", "camera": east, "crowd": {"moved": ["bystander"], "stay": ["bystander_2"], "hidden": []}}]}
    check("a shot with no crowd record is counted through its camera", RD.crowd_in_view(res, "s1", sd) == 3
          and RD.crowd_in_view(res, "s2", sd) == 0)
    check("the staging's own record stands where there is one", RD.crowd_in_view(res, "s3", sd) == 2)
    check("with no set to look at, an unrecorded shot has none (as before)", RD.crowd_in_view(res, "s1") == 0)
    g = td / "seq" / "pl_g01"
    g.mkdir(parents=True)
    (g / "result.json").write_text(json.dumps(res))
    check("crowd_seen reads a group's result", SK.crowd_seen(g, "s1", sd) == 3 and SK.crowd_seen(g, "s2", sd) == 0
          and SK.crowd_seen(g, "s3", sd) == 2)
    check("an unknown camera or no result: not told", SK.crowd_seen(g, "s9", sd) is None
          and SK.crowd_seen(td / "seq" / "none", "s1", sd) is None)
    keys = td / "keys"
    keys.mkdir()
    for i in ("a", "b", "c"):
        (keys / f"{i}.shot_facts.json").write_text(json.dumps({"visible": [], "count": 1}))
    n = SK.crowd_facts(keys, ["a", "b", "c"], sd, {"a": 3, "b": 0})
    got = {i: json.loads((keys / f"{i}.shot_facts.json").read_text()).get("crowd") for i in ("a", "b", "c")}
    check("a key with the place's people in its frame is marked", got["a"] == "crew members in winter clothing")
    check("a key with none of them is not", got["b"] is None and n == 2, (got, n))
    check("a key nothing is known of is marked, as before", got["c"] == "crew members in winter clothing")

print(f"{len(fails)} FAIL" if fails else "all passed")
sys.exit(1 if fails else 0)
