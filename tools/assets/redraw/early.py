"""A place's keys drawn while it is still being staged: one job on the drawing card the engine does not hold.

The staging gives each scene group here when it is final (a line of the inbox: {"scenes": [...], "run": the
group's run file, "out": its folder}); for each, in turn: its guides (guides.py), its drawing jobs (redraw.py), and
its pictures from an image server kept loaded for the whole staging. {"end": true} ends it: the group at work is
finished, the groups still waiting are left to the drawing phase, which draws them on every card.

    python -I tools/assets/redraw/early.py INBOX --set SET --guides-py PY --image-py PY --py PY
                                          [--check-inbox FILE --pose-model FILE]

With --check-inbox each group's check list is written too (accept.py checks) and named in that file, for the check
that runs beside this job on the iGPU.

Run from the checkout's root on its card (orbit/card.sh). The server's own lines go to this job's log, so the
drawing phase reads which pictures were drawn the way it reads a drawer's log.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

POLL_S = 1.0


def take(inbox: Path, pos: int) -> tuple:
    """The whole lines of the inbox from byte pos on -> ([their messages], the new pos). A line still being
    written (no newline yet) waits for the next read; a line that is not JSON is passed over."""
    data = inbox.read_bytes()[pos:] if inbox.exists() else b""
    end = data.rfind(b"\n") + 1
    msgs = []
    for ln in data[:end].splitlines():
        try:
            m = json.loads(ln)
        except ValueError:
            continue
        if isinstance(m, dict):
            msgs.append(m)
    return msgs, pos + end


def rows_for(m: dict, opt: dict) -> list:
    """A group's drawing jobs: its guides, then its job file. [] when a step failed (the drawing phase draws it)."""
    if subprocess.run([opt["--guides-py"], "-I", "tools/assets/redraw/guides.py", "--set", opt["--set"], *m["scenes"]]).returncode:
        print(f"early: guides failed for {m['out']}", flush=True)
        return []
    if subprocess.run([opt["--py"], "tools/assets/redraw/redraw.py", m["run"]]).returncode:
        print(f"early: jobs failed for {m['out']}", flush=True)
        return []
    f = Path(m["out"]) / "image_jobs.jsonl"
    rows = [x for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    if rows and opt.get("--check-inbox"):
        # what each picture is checked for, handed to the check that runs beside this job (keycheck.py --watch)
        cj = Path(m["out"]) / "check.json"
        if subprocess.run([opt["--py"], "tools/assets/redraw/accept.py", "checks", m["run"], str(cj), "--pose-model",
                           opt["--pose-model"]]).returncode == 0:
            with open(opt["--check-inbox"], "a") as h:
                h.write(json.dumps({"cfg": str(cj)}) + "\n")
    return rows


def main() -> int:
    a = sys.argv[1:]
    inbox, opt = Path(a[0]), dict(zip(a[1::2], a[2::2]))
    srv = subprocess.Popen([opt["--image-py"], "-I", "tools/qwen_image.py", "--serve"], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    seen = set()

    def pump():
        for ln in srv.stdout:
            print(ln, end="", flush=True)
            if ln.startswith('{"id"'):
                try:
                    seen.add(json.loads(ln).get("id"))
                except ValueError:
                    pass
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    pos, wait, queue, end = 0, set(), [], False
    while srv.poll() is None:
        msgs, pos = take(inbox, pos)
        end = end or any(m.get("end") for m in msgs)
        queue += [m for m in msgs if m.get("run")]
        if wait - seen:                       # the group at work is finished whatever comes
            time.sleep(POLL_S)
            continue
        if end:
            break
        if not queue:
            time.sleep(POLL_S)
            continue
        rows = rows_for(queue.pop(0), opt)
        wait = {json.loads(r).get("id") for r in rows}
        try:
            srv.stdin.write("".join(r + "\n" for r in rows))
            srv.stdin.flush()
        except OSError:
            break
    if queue:
        print(f"early: {len(queue)} group(s) left to the drawing phase", flush=True)
    try:
        srv.stdin.close()
    except OSError:
        pass
    rc = srv.wait()
    th.join(timeout=10)
    return rc


if __name__ == "__main__":
    sys.exit(main())
