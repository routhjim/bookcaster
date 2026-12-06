"""12-05: the vision judge asks the best model that answers. With a larger model set for it (VL_URL) and that
server away, every question went to nothing (the job failed) or, with the setting left off, to the 8B, which boxed
one of a study's two bookcases. The judge takes the first server of its list that answers a question about a
picture (VL_URL, then VL_FALLBACK_URL: the box's own model with pictures on), a server that stops answering during
a job is left for the next, and the 8B answers after the last; the flow's picture jobs start the box's model for
themselves when the larger one is away.
Run: python tools/tests/test_vision_chain_1205.py"""
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T))
sys.path.insert(0, str(T / "assets"))
sys.path.insert(0, str(T.parent))
for k in ("VL_URL", "VL_FALLBACK_URL"):
    os.environ.pop(k, None)
import vl_judge as V  # noqa: E402
from PIL import Image  # noqa: E402

STATE = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        code = STATE.get(self.server.name + " models", 200)
        self.send_response(code)
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = STATE.get(self.server.name, "ok")
        pics = [c for c in body["messages"][0]["content"] if c["type"] == "image_url"]
        if mode == "busy" or mode == "gone" or (mode == "no pictures" and pics):
            self.send_response({"busy": 503, "gone": 500}.get(mode, 400))
            self.end_headers()
            return
        out = json.dumps({"choices": [{"message": {"content": f"<think>hm</think>{self.server.name}"}}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out)


def serve(name):
    s = HTTPServer(("127.0.0.1", 0), H)
    s.name = name
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_port}"


class Small:                                    # (the 8B, in the test: no model is loaded)
    def __init__(self, device="cuda"):
        pass

    def ask(self, im, q, *a, **k):
        return "small"

    def ask_many(self, im, qs, *a, **k):
        return {k_: "small" for k_ in qs}

    def ask_images(self, ims, q, *a, **k):
        return "small"


V._Local = Small
big, box, dead = serve("big"), serve("box"), "http://127.0.0.1:9"
im = Image.new("RGB", (64, 64), (90, 90, 90))

# none set: the 8B, as it was; the set ones in their order, each once
assert V.servers() == [] and isinstance(V.Judge(), Small)
os.environ.update(VL_URL=big + "/", VL_FALLBACK_URL=box)
assert V.servers() == [big, box]
assert V.Judge().ask(im, "what") == "big"
# a server that takes no pictures is no vision model; a busy one is there
STATE["big"] = "no pictures"
assert not V.sees(big) and V.Judge().ask(im, "what") == "box"
STATE["big"] = "busy"
assert V.sees(big)
STATE["big"] = "ok"
# the larger model away: the box's own; both away: the 8B
os.environ["VL_URL"] = dead
assert V.Judge().ask(im, "what") == "box"
os.environ["VL_FALLBACK_URL"] = dead
assert isinstance(V.Judge(), Small)
print("ok the best model that answers")

# a server that stops answering during a job: the next one, then the 8B, from that question on
os.environ.update(VL_URL=big, VL_FALLBACK_URL=box)
j = V.Judge()
assert j.ask(im, "a") == "big"
STATE["big"] = "gone"
assert j.ask_many(im, {"a": "?", "b": "?"}) == {"a": "box", "b": "box"}
STATE["box"] = "gone"
assert j.ask_images([im, im], "a") == "small" and j.ask(im, "a") == "small"
assert j.ask_many(im, {"a": "?"}) == {"a": "small"}
STATE.clear()
print("ok left during a job")

# the flow's picture jobs: on the line as they were while the larger model answers (or none is set); with it away
# the box's own model is started for the job, which runs all the same where that fails
import story_keys as SK  # noqa: E402
ran = []
SK.line = lambda st, kind, jid, logf, cmd, env=None: ran.append((st, kind, [str(c) for c in cmd])) or 0
SK.log = lambda *a, **k: None
d = Path(tempfile.mkdtemp())
os.environ.pop("VL_URL")
os.environ.pop("VL_FALLBACK_URL")
SK.seeing("choose", "j1", d / "a.log", ["look", "x"])
os.environ["VL_URL"] = big
SK.seeing("choose", "j2", d / "b.log", ["look", "x"])
STATE["big models"] = 503                        # (busy: it is there)
SK.seeing("choose", "j3", d / "c.log", ["look", "x"])
assert [r[:2] for r in ran] == [("igpu", "choose")] * 3 and ran[0][2] == ["look", "x"], ran
os.environ["VL_URL"] = dead
SK.seeing("choose", "j4", d / "d.log", ["look", "it's"])
assert ran[3][:2] == ("igpu", "llm") and ran[3][2] == ["bash", str(d / "d.sh")], ran[3]
sh = (d / "d.sh").read_text()
assert "exit 1" not in sh.split("RC=0")[1].split("look")[0], sh       # (not started: the job runs all the same)
assert "if [ $UP = 1 ]; then export VL_FALLBACK_URL=http://127.0.0.1:18100; fi" in sh, sh
assert "look 'it'\"'\"'s' || RC=1" in sh and sh.rstrip().endswith("exit $RC"), sh
# ... and the directing model's own jobs still need it
SK.box_model_job("j5", d / "e.log", [["plan"]])
assert "[ $UP = 1 ] || exit 1" in (d / "e.sh").read_text() and "VL_FALLBACK_URL" not in (d / "e.sh").read_text()
print("ok the flow's picture jobs")

# the judge's caller makes room on the iGPU (the language model stopped) only where the 8B will load
import types  # noqa: E402
import characters as CH  # noqa: E402
down = []
fake = types.ModuleType("tts_reader.animate")
fake.strata_down = lambda log, why: down.append(why)
sys.modules["tts_reader.animate"] = fake
import tts_reader  # noqa: E402
tts_reader.animate = fake
os.environ.update(VL_URL=dead, VL_FALLBACK_URL=box)
CH.igpu_room()
assert down == [], down
os.environ["VL_FALLBACK_URL"] = dead
CH.igpu_room()
assert len(down) == 1, down
print("ok room on the iGPU")
