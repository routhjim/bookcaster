"""charlora.draw kills a drawer that makes no new picture for the stall time, and retries the rest.
(12-03: a GPU wedge left qwen_image busy 6.5 h after its first picture.) Run: python tools/tests/test_draw_stall_1203.py"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charlora

charlora.need_mem = lambda *_: None
charlora.gpu_env = lambda: None
d = Path(tempfile.mkdtemp())
jobs = [{"id": f"p{i}", "path": str(d / f"p{i}.png")} for i in range(3)]
# a fake drawer: draws the first missing picture of its job file, then hangs
fake = d / "fake.py"
fake.write_text("import json,sys,time,pathlib\n"
                "js=json.load(open(sys.argv[1]))\n"
                "pathlib.Path(js[0]['path']).write_text('x')\n"
                "time.sleep(600)\n")
logs = []
charlora.log = logs.append
t = __import__("time").time()
try:
    charlora.DRAW_TRIES = 3
    import charlora as c
    orig = c._run_draw
    c._run_draw = lambda jf, od, paths, s, cmd=None: orig(jf, od, paths, s, [sys.executable, str(fake), str(jf)])
    c.draw(jobs, d, stall_s=2)
except SystemExit as e:
    raise AssertionError(f"should have finished after 3 tries: {e}")
assert all(Path(j["path"]).exists() for j in jobs), "each retry draws the next picture"
assert sum("killed" in m for m in logs) == 3, logs
assert __import__("time").time() - t < 60
# all stalls -> exits
jobs2 = [{"id": "q", "path": str(d / "never.png")}]
fake.write_text("import time\ntime.sleep(600)\n")
try:
    c.draw(jobs2, d, stall_s=1)
    raise AssertionError("no exit")
except SystemExit as e:
    assert "stalled" in str(e)
print("ok")
