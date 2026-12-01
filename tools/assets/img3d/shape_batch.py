"""Shapes for many props, on this line entry's card, the generator's weights loaded once: one of several such
entries (one a card) that share one list of jobs, each taking the next job nobody has taken.

    python shape_batch.py JOBS.json CLAIMS_DIR [LABEL] [--drawn FLAG]

JOBS.json: [{"id", "image", "out", "res", "seed", "atlas"}, ...] (img3d.py --serve rows). A job is taken by
creating CLAIMS_DIR/<id> (first come); a job whose OUT exists is passed over. The generator is started only once a
job is taken (an entry whose card came free after every job was taken loads nothing). With --drawn, the props'
pictures may still be being drawn: a job whose picture is not there yet waits for it, until FLAG says the drawing
is over (a picture still missing then was not drawn: its try draws it). A shape that fails leaves no
OUT: its prop's own try shapes it again on its own (places/generate.py). (Shaped one line entry each, a prop
started the generator anew, and the shapes went one after another on one card while the other stood idle: seven
props of one place took 25 minutes, 12-01.)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLL_S = 3.0               # how often a job whose picture is still being drawn is looked for again


def log(m):
    print(f"[shape_batch] {time.strftime('%H:%M:%S')} {m}", flush=True)


def take(claims: Path, jid: str, label: str = "") -> bool:
    """Take a job, first come: its claim names this entry (LABEL), for the one who waits on the entries."""
    try:
        fd = os.open(claims / jid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, (label or os.environ.get("ASSETS_LINE_STATION", "?")).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    jobs = json.loads(Path(a[0]).read_text())
    claims = Path(a[1])
    flag = Path(a[a.index("--drawn") + 1]) if "--drawn" in a else None
    a = [x for i, x in enumerate(a) if x != "--drawn" and (i == 0 or a[i - 1] != "--drawn")]
    label = a[2] if len(a) > 2 else ""
    claims.mkdir(parents=True, exist_ok=True)
    child, feed, fifo, done = None, None, None, 0
    def next_job():
        """The next job to take: one whose picture is there and nobody has taken; None when none is left."""
        while True:
            over = flag is None or flag.exists()
            waiting = False
            for j in jobs:
                if Path(j["out"]).exists() or (claims / str(j["id"])).exists():
                    continue
                if not Path(j["image"]).exists():
                    waiting = waiting or not over
                    continue
                if take(claims, str(j["id"]), label):
                    return j
            if not waiting:
                return None
            time.sleep(POLL_S)
    try:
        while True:
            j = next_job()
            if j is None:
                break
            if child is None:                # (the generator, its weights loaded once for every job taken here)
                fifo = Path(tempfile.mkdtemp(prefix="shape_batch_")) / "feed"
                os.mkfifo(fifo)
                child = subprocess.Popen([sys.executable, str(HERE / "img3d.py"), "--serve", str(fifo)],
                                         stdout=subprocess.PIPE, text=True, bufsize=1)
                feed = open(fifo, "w")
            feed.write(json.dumps(j) + "\n")
            feed.flush()
            t0, ans = time.time(), None
            for ln in child.stdout:
                print(ln, end="", flush=True)
                if ln.startswith("{"):
                    try:
                        ans = json.loads(ln)
                    except ValueError:
                        continue
                    if ans.get("id") == j["id"]:
                        break
            if ans is None:
                log(f"{j['id']}: the generator ended under it")
                break
            done += 1
            log(f"{j['id']}: rc {ans.get('rc')} in {time.time() - t0:.0f}s")
    finally:
        if feed:
            feed.close()
        if child:
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                child.kill()
        if fifo:
            fifo.unlink(missing_ok=True)
    log(f"{done} shape(s) on this card")
    return 0


if __name__ == "__main__":
    sys.exit(main())
