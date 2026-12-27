#!/usr/bin/env python3
"""The address every language-model request of the box goes to (:18100, the unit strata-eval): the desktop's server
answers, and when it does not, NemoChonk Nano (Mistral 5 Nano) is loaded here and answers in its place (12-24, for the
box's own Flash-Next, which is gone).

  tools/llm_switch.py            serve (tools/llm_up.sh starts it as the unit)

- The desktop is BOOKCASTER_DIRECTOR_URL. It is asked first for every request, so it takes over again when it is back.
- NemoChonk starts on the first request the desktop does not answer, on a graphics card nobody holds (its lock,
  /tmp/gpu-<bus>.lock) with the iGPU's help, else on the iGPU alone. It is stopped after LLM_IDLE_S without a request,
  so a render never waits long for the card.
- A prompt too long for the desktop goes to NemoChonk too. "Busy" (429, 503) from the desktop is passed on: the callers
  wait and ask again.
GET /v1/models answers once a model can: the desktop's, or NemoChonk's after it is loaded."""
import fcntl
import http.client
import json
import os
import signal
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

H = Path.home()
PORT = int(os.environ.get("LLM_SWITCH_PORT", "18100"))
DESKTOP = os.environ.get("BOOKCASTER_DIRECTOR_URL", "").strip()
DESKTOP_CONTEXT = int(os.environ.get("BOOKCASTER_DIRECTOR_CONTEXT", "") or 64000)
CHARS_PER_TOKEN = 3.0
ANSWER_S = 5.0                                  # how long the desktop may take to say it is there, asked twice
IDLE_S = float(os.environ.get("LLM_IDLE_S", "120"))
NANO_PORT = int(os.environ.get("NANO_PORT", "18205"))
NANO_CONTEXT = 262144
# NemoChonk thinks before it answers whatever a request says, and its thinking is counted in the request's
# max_tokens: left to itself it took three quarters of every limit, and a long JSON answer came back cut off in the
# middle (12-27: a room's plan cut three times running, its set never built). So its thinking has a budget of its
# own, and a request's limit is raised by that budget and the engine's grace for closing a thought at a sentence's
# end: what the caller asked for is then the room of the answer alone.
NANO_THINK = int(os.environ.get("NANO_THINK", "2048"))
NANO_THINK_GRACE = 512


def nano_room(asked: int) -> int:
    """The limit given to NemoChonk for an answer of `asked` tokens: the answer's room, over its thinking's."""
    return min(int(asked) + NANO_THINK + NANO_THINK_GRACE + 8, NANO_CONTEXT // 2)
NEED_GB = int(os.environ.get("NANO_NEED_GB", "62"))
CARD_FREE_GB = 20
ENGINE = Path(os.environ.get("NANO_ENGINE", H / "maya-eval" / "project-maya-harness"))
MODEL = H / "models" / "NemoChonk-Nano-95B-A7B-Preview"
LOGS = Path(os.environ.get("NANO_LOGS", H / ".cache" / "tts_reader" / "nano"))


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Desktop:
    """The other machine's server: is it there (asked at most every ten seconds)?"""
    def __init__(self, url=None):
        self.url = urllib.parse.urlsplit(DESKTOP if url is None else url)
        self.at, self.ok, self.lock = -1e9, False, threading.Lock()

    def connect(self, timeout):
        return http.client.HTTPConnection(self.url.hostname, self.url.port or 80, timeout=timeout)

    def there(self) -> bool:
        with self.lock:
            if time.monotonic() - self.at > 10:
                was, self.ok = self.ok, bool(self.url.hostname) and any(self._asked() for _ in range(2))
                if was != self.ok or self.at < 0:
                    say(f"the desktop's model ({self.url.netloc or 'not set'}) "
                        + ("answers" if self.ok else "does not answer: NemoChonk Nano on this box takes over"))
                self.at = time.monotonic()
            return self.ok

    def _asked(self) -> bool:
        try:
            c = self.connect(ANSWER_S)
            c.request("GET", "/v1/models")
            return c.getresponse().status in (200, 429, 503)
        except (OSError, http.client.HTTPException):
            return False

    def lost(self, why):
        with self.lock:
            self.at, self.ok = time.monotonic(), False
        say(f"the desktop's model stopped answering ({why}): NemoChonk Nano on this box takes over")


class Nano:
    """NemoChonk Nano on this box, loaded when it is first needed."""
    def __init__(self):
        self.p, self.card, self.busy, self.used = None, None, 0, 0.0
        self.lock = threading.RLock()

    def _card(self):
        """A discrete card nobody holds, with room: (bus, its lock held open), else nothing."""
        for bus in ("65", "05"):
            d = Path(f"/sys/bus/pci/devices/0000:{bus}:00.0")
            try:
                free = int((d / "mem_info_vram_total").read_text()) - int((d / "mem_info_vram_used").read_text())
                f = open(f"/tmp/gpu-{bus}.lock", "a")
            except (OSError, ValueError):
                continue
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            if free >= CARD_FREE_GB << 30:
                return bus, f
            f.close()
        return None

    def config(self, bus):
        hip = [int(subprocess.check_output([H / "bin" / "hip-index", x])) for x in ([bus] if bus else []) + ["igpu"]]
        fast = {"MAYA_NC_BATCH_MAX": "8192", "MAYA_Q4_SNAPSHOT_EVERY": "16384",
                "MAYA_NC_DRAFT_HEAD": str(ENGINE / "head1.nc_draft")} if bus else {}
        return {"exe": str(ENGINE / "build" / "maya-nemochonk"), "backend": "hip", "gpu": hip, "cwd": str(ENGINE),
                "args": ["--serve", "--backend", "hip", "--model",
                         str(MODEL / "Maya-L-q8dense" / "NemoChonk-Nano-95B-A7B-Preview-MXFP4-q8dense.gguf"),
                         "--max-context", str(NANO_CONTEXT), "--kv", "auto", "--drafting", "auto", "--mmproj",
                         str(MODEL / "vision" / "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"),
                         *(["--prefill-chunk", "16384"] if bus else [])],
                "tokenizer": str(MODEL / "maya-nemochonk" / "tokenizer"),
                "chat_template": str(MODEL / "maya-nemochonk" / "tokenizer" / "chat_template.jinja"),
                "model_name": "nemochonk-nano", "port": NANO_PORT, "reasoning_effort": "medium",
                "thinking_budget": NANO_THINK,
                "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
                "lib_dirs": [str(H / "dev-nvme/therock_moved/therock/7.14.1-multi/lib")],
                "log": str(LOGS / "engine.log"),
                "env": {"MAYA_NC_PROFILE": str(LOGS / "usage.nc_eprof"), **fast}}

    def start(self):
        with self.lock:
            if self.p and self.p.poll() is None:
                return
            self._drop()
            t = time.monotonic()
            while (free := avail_gb()) < NEED_GB:       # (a step that is ending gives its memory back)
                if time.monotonic() - t > 600:
                    raise RuntimeError(f"no room for NemoChonk Nano: {free} GiB free, it needs {NEED_GB}")
                time.sleep(5)
            LOGS.mkdir(parents=True, exist_ok=True)
            prof = LOGS / "usage.nc_eprof"
            if not prof.exists() and (ENGINE / "gen1.nc_eprof").exists():
                prof.write_bytes((ENGINE / "gen1.nc_eprof").read_bytes())
            self.card = self._card()
            bus = self.card[0] if self.card else ""
            (LOGS / "config.json").write_text(json.dumps(self.config(bus), indent=1))
            say("loading NemoChonk Nano on " + (f"card {bus} and the iGPU" if bus else "the iGPU alone (no card is free)"))
            self.p = subprocess.Popen([ENGINE / ".venv/bin/python", ENGINE / "maya.py", "--config", LOGS / "config.json",
                                       "--port", str(NANO_PORT)], cwd=ENGINE, stdout=open(LOGS / "serve.log", "w"),
                                      stderr=subprocess.STDOUT, start_new_session=True)
            while time.monotonic() - t < 900:
                if self.p.poll() is not None:
                    break
                try:
                    c = http.client.HTTPConnection("127.0.0.1", NANO_PORT, timeout=5)
                    c.request("GET", "/health")
                    if json.loads(c.getresponse().read()).get("status") == "ok":
                        self.used = time.monotonic()
                        say(f"NemoChonk Nano is up ({time.monotonic() - t:.0f} s)")
                        return
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                time.sleep(1)
            self.stop("it did not come up")
            raise RuntimeError(f"NemoChonk Nano did not come up (see {LOGS}/serve.log)")

    def _drop(self):
        if self.card:
            self.card[1].close()
        self.p = self.card = None

    def stop(self, why):
        with self.lock:
            if self.p and self.p.poll() is None:
                say(f"stopping NemoChonk Nano ({why})")
                self.p.send_signal(signal.SIGTERM)
                try:
                    self.p.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(self.p.pid, signal.SIGKILL)
                    self.p.wait()
            self._drop()

    def idle(self):
        while True:
            time.sleep(5)
            with self.lock:
                if self.p and not self.busy and time.monotonic() - self.used > IDLE_S:
                    self.stop(f"no request for {IDLE_S:.0f} s")

    def __enter__(self):
        with self.lock:
            self.start()
            self.busy += 1

    def __exit__(self, *a):
        with self.lock:
            self.busy -= 1
            self.used = time.monotonic()


def avail_gb() -> int:
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >> 20


def tokens_of(body: dict) -> int:
    """A request's size with its answer, on the safe side. A picture is about a thousand tokens, not its base64."""
    n = 0
    for m in body.get("messages") or []:
        c = m.get("content") or ""
        for p in [{"type": "text", "text": c}] if isinstance(c, str) else c:
            n += len(p.get("text") or "") / CHARS_PER_TOKEN if p.get("type") == "text" else 1000
    return int(n) + int(body.get("max_tokens") or 0)


desktop, nano = Desktop(), Nano()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _relay(self, r):
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
        self.end_headers()
        while chunk := r.read1(65536):
            self.wfile.write(chunk)
            self.wfile.flush()

    def do_GET(self):
        if self.path == "/switch":
            return self._send(200, {"desktop": desktop.there(), "nano": bool(nano.p), "card": nano.card and nano.card[0]})
        if self.path not in ("/v1/models", "/health"):
            return self._send(404, {"error": {"message": "not here"}})
        who = "desktop"
        if not desktop.there():
            who = "nemochonk-nano"
            try:
                with nano:
                    pass
            except (RuntimeError, OSError) as e:
                return self._send(503, {"error": {"message": str(e)}})
        self._send(200, {"status": "ok", "object": "list", "data": [{"id": who, "object": "model"}]})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw)
            size = tokens_of(body)
        except (ValueError, AttributeError, TypeError):
            return self._send(400, {"error": {"message": "not a chat request"}})
        body.pop("model", None)                     # each server has one model; the callers' name is a cache key only
        if desktop.there():
            if size > DESKTOP_CONTEXT:
                say(f"a request of about {size} tokens is over the desktop's {DESKTOP_CONTEXT}: NemoChonk Nano's")
            else:
                try:
                    c = desktop.connect(1800)
                    c.request("POST", self.path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                    r = c.getresponse()
                    if r.status < 400 or r.status in (429, 503):
                        whole = None if body.get("stream") else r.read()     # (cut off midway: asked of the other)
                        if whole is None:
                            return self._relay(r)
                        self.send_response(r.status)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(whole)
                        return
                    say(f"the desktop refused a request ({r.status}: {r.read(200)!r}): NemoChonk Nano's")
                except BrokenPipeError:
                    return
                except (OSError, http.client.HTTPException) as e:
                    desktop.lost(f"{e.__class__.__name__}: {e}")
        if body.get("max_tokens"):
            body["max_tokens"] = nano_room(body["max_tokens"])      # (the answer's room, over its thinking's)
        try:
            with nano:
                c = http.client.HTTPConnection("127.0.0.1", NANO_PORT, timeout=3600)
                c.request("POST", self.path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                self._relay(c.getresponse())
        except BrokenPipeError:
            pass
        except (RuntimeError, OSError, http.client.HTTPException) as e:
            say(f"no answer: {e}")
            self._send(502, {"error": {"message": str(e)}})


def main():
    def end(*_):
        nano.stop("the unit stops")
        os._exit(0)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=end).start())
    signal.signal(signal.SIGINT, lambda *a: threading.Thread(target=end).start())
    threading.Thread(target=nano.idle, daemon=True).start()
    say(f"language model switch on :{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
