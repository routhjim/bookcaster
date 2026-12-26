"""The trial of STORY_KEYS_BIG_M: a landmark longer than it is left to the place's plan to build from parts, gets no
spot, and the plan's writer is told to build it. Unset, everything is as it was. CPU only.
    ~/tts_reader/.venv/bin/python3 tools/tests/test_big_landmark_trial_1226.py"""
import json
import os
import subprocess
import sys
from pathlib import Path
T = Path(__file__).resolve().parents[1]

CODE = r'''
import json, sys
sys.path.insert(0, "%s"); sys.path.insert(0, "%s"); sys.path.insert(0, "%s")
import world_parts as WP
import world_plan as PL
P = lambda i, look, m: {"id": i, "kind": "landmark", "look": look, "longest_m": m, "phrases": []}
spec = {"place": "Ship Deck (outside)", "kind": "outdoors", "room": "the open deck of a sailing ship",
        "pieces": [P("p1", "small wooden cabin, low wooden structure with a door", 3.0),
                   P("p2", "tall mast, wooden spar rising from the deck with rigging", 12.0),
                   P("p3", "rail and bulwark, wooden ship rail around the deck edge", 15),
                   P("p4", "A stone village on the distant horizon", 6),
                   {"id": "p5", "kind": "work_piece", "look": "a long spar lying on deck", "longest_m": 14}],
        "named_places": {"beside the tall mast": "p2", "by the small wooden cabin": "p1"}}
q = PL._prompt(spec, None, "dusk", "", "")
left = WP.without_far(spec)
print(json.dumps({"trial": WP.BIG_TRIAL, "far_m": WP.FAR_LANDMARK_M, "spot_ids": PL.spot_ids(spec),
                  "far": [p["id"] for p in spec["pieces"] if WP.far_off(p)],
                  "spots_line": [ln for ln in q.splitlines() if '"spots"' in ln][:1],
                  "told": "not made on their own" in q, "told_mast": "tall mast (about 12 m)" in q,
                  "told_rail": "rail and bulwark (about 15 m)" in q,
                  "kept": [p["id"] for p in left["pieces"]], "named": left["named_places"]}))
''' % (T / "assets", T / "assets" / "sets", T / "assets" / "scenes")

fails = []
def check(name, ok, got=None):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {got}"))
    ok or fails.append(name)

def run(val):
    env = {k: v for k, v in os.environ.items() if k != "STORY_KEYS_BIG_M"}
    if val is not None:
        env["STORY_KEYS_BIG_M"] = val
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout.strip().splitlines()[-1])

off = run(None)
check("unset: the limit is 25 m and nothing is told", off["trial"] is False and off["far_m"] == 25.0 and not off["told"], off)
check("unset: only what is far by its words is left to the land", off["far"] == ["p4"], off["far"])
check("unset: every piece is still offered a spot", all(f'"{i}"' in off["spots_line"][0] for i in ("p1", "p2", "p3", "p4", "p5")),
      off["spots_line"])
on = run("8")
check("set to 8: a 12 m mast and a 15 m rail are the plan's", on["trial"] and on["far"] == ["p2", "p3", "p4"], on["far"])
check("a work piece is never left to the land, whatever its length", "p5" in on["spot_ids"] and "p5" in on["kept"])
check("they get no spot", on["spot_ids"] == ["p1", "p5"] and '"p2"' not in on["spots_line"][0]
      and '"p1"' in on["spots_line"][0], on["spots_line"])
check("the writer is told to build them, by name and size", on["told"] and on["told_mast"] and on["told_rail"])
check("the set is built without them, and 'beside the tall mast' is the floor", on["kept"] == ["p1", "p5"]
      and on["named"] == {"beside the tall mast": "floor", "by the small wooden cabin": "p1"}, on)
check("a word that is no number leaves it off", run("big")["trial"] is False)
bc = (T.parent / "tts_reader" / "bookcaster.py").read_text()
check("a job is given the setting", '"STORY_KEYS_BIG_M"' in bc)

print(f"{len(fails)} FAIL" if fails else "all passed")
sys.exit(1 if fails else 0)
