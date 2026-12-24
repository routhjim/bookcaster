"""12-24: the language model's address asks the desktop first and NemoChonk Nano when it is down (tools/llm_switch.py).
No real services: two stand-in servers, and NemoChonk's start and stop are faked."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["BOOKCASTER_DIRECTOR_CONTEXT"] = "64000"
import llm_switch as W  # noqa: E402

ok = True


def check(what, cond, got=None):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", what, "" if cond else got)


def server(name):
    class S(BaseHTTPRequestHandler):
        mode, seen = "ok", []

        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"status": "ok"}')

        def do_POST(self):
            S.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if S.mode == "die":
                return self.connection.close()
            self.send_response(503 if S.mode == "busy" else 400 if S.mode == "refuse" else 200); self.end_headers()
            self.wfile.write(json.dumps({"who": name}).encode())
    s = ThreadingHTTPServer(("127.0.0.1", 0), S)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return S, s.server_port


D, dp = server("desktop")
N, np = server("nano")
starts = []
W.NANO_PORT = np
W.nano.start = lambda: starts.append(1)
sw = ThreadingHTTPServer(("127.0.0.1", 0), W.Handler)
threading.Thread(target=sw.serve_forever, daemon=True).start()


def desktop(port):
    W.desktop = W.Desktop(f"http://127.0.0.1:{port}/v1/chat/completions" if port else "")


def ask(text="hi", n=10):
    b = json.dumps({"model": "flashnext-c2t8", "messages": [{"role": "user", "content": text}], "max_tokens": n}).encode()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{sw.server_port}/v1/chat/completions", b, timeout=30) as r:
            return json.loads(r.read())["who"]
    except urllib.error.HTTPError as e:
        return e.code


desktop(dp)
check("the desktop is asked first, nothing is loaded here", ask() == "desktop" and not starts)
check("... with no model's name", "model" not in D.seen[-1], D.seen[-1])
check("too long for the desktop: NemoChonk", ask("x" * 210000) == "nano" and starts)
check("a picture's bytes do not count as words", W.tokens_of({"messages": [{"content": [
    {"type": "image_url", "image_url": {"url": "data:" + "A" * 900000}}, {"type": "text", "text": "abc"}]}]}) == 1001)
D.mode = "busy"
check("busy is passed on: the caller waits and asks again", ask() == 503)
D.mode = "refuse"
check("a request the desktop refuses goes to NemoChonk", ask() == "nano")
D.mode = "die"
check("the desktop dies during a request: NemoChonk answers it", ask() == "nano")
D.mode = "ok"
check("... and the next one", ask() == "nano")
W.desktop.at = -1e9
check("the desktop is back: it is asked again", ask() == "desktop")
desktop(9)
check("no desktop: NemoChonk", ask() == "nano")
desktop(0)
check("none set: NemoChonk", ask() == "nano")

from tts_reader import animate as A  # noqa: E402
calls = []
A.subprocess.run = lambda cmd, **k: (calls.append(cmd), type("R", (), {"returncode": 3})())[1]
A._vae_server = lambda *a: calls.append("vae " + a[0])
A._flush = lambda: None
A.strata_room = lambda log: calls.append("room")
import tts_reader.boxlease as BL  # noqa: E402
BL.mine_or_free = lambda: True
import urllib.request as UR  # noqa: E402
real = UR.urlopen
UR.urlopen = lambda u, timeout=5: real(f"http://127.0.0.1:{dp}/") if ":18100/" in str(u) else real(u, timeout=timeout)
os.environ["BOOKCASTER_DIRECTOR_URL"] = f"http://127.0.0.1:{dp}/v1/chat/completions"
A.igpu("strata", lambda *a: None)
check("planning with the desktop up: nothing makes room on the iGPU", "room" not in calls and "vae down" not in calls, calls)
calls.clear()
os.environ["BOOKCASTER_DIRECTOR_URL"] = "http://127.0.0.1:9/v1/chat/completions"
A.igpu("strata", lambda *a: None)
check("... down: the iGPU is freed first", "room" in calls and "vae down" in calls, calls)
print("all passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
