"""The 3D flow (11-25): a chapter's stretch from the director's shot plan, through keys staged in the 3D engine, to
video. One run() with the shots flow's contract, so `bookcaster video --flow 3d` is one background job:

  plan     shot_flow.run(until="plan"): wardrobe, the cast's LoRAs, the director's shots, the place sheets; the saved
           plan (shots/plan_*.json), no key drawn
  keys     tools/assets/story_keys.py on that plan: each person's figure from their sheet (picture to 3D), each
           place's set, every shot staged in the engine, the stills redrawn into keys and checked; all of its card
           work goes through the asset line, which this starts if it is not running
  [until="keys": the sheet of the keys, and stop]
  video    shot_flow.supplied_keys on those keys (the shots flow's own LTX render, judges and review cards), then
           the flow's cut of the stretch

The figures and sets are the book's (work/video/engine: cast.json, places.json and each place's folder), made once
and used by every chapter; a chapter's keys are in its shots/engine_keys/. Nothing here decides how anything looks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HOME = Path.home()
# what the engine tools read from the environment, where this box keeps them (used only when present and not set)
ENV_DEFAULTS = {
    "ASSETS_TRELLIS_OMP": HOME / "tts-ab" / ".venv-hyworld" / "lib" / "python3.12" / "site-packages" / "_rocm_sdk_core" / "lib" / "llvm" / "lib",
    "ASSETS_SHELL_PY": HOME / "tts-ab" / ".venv-hyworld" / "bin" / "python",
}
KEYS_JOBS = int(os.environ.get("BOOKCASTER_ENGINE_JOBS", "2"))     # places worked side by side (their card work queues)


def engine_env() -> dict:
    env = dict(os.environ)
    for k, p in ENV_DEFAULTS.items():
        if k not in env and Path(p).exists():
            env[k] = str(p)
    env.setdefault("MH_EXTRA_ARGS", "-NoMetaHumanAccountPortalLoginFallback")   # an unattended run never opens a sign-in
    env["PYTHONUNBUFFERED"] = "1"
    return env


def prefix_of(book: Path) -> str:
    """The short id the book's figures and sets are named with in the asset library: its words' first letters."""
    import re
    w = re.findall(r"[a-z0-9]+", Path(book).name.lower())
    return ("".join(x[0] for x in w) if len(w) > 1 else (w[0][:4] if w else "bk"))[:6]


def engine_dir(book: Path) -> Path:
    return Path(book) / "work" / "video" / "engine"


def keys_dir(shots: Path, plan: Path) -> Path:
    return Path(shots) / "engine_keys" / Path(plan).stem


def plan_shots(plan: Path) -> list:
    """The plan's shots, in story order."""
    by = json.loads(Path(plan).read_text())
    es = by.get("_es") or []
    order = [e["id"] for e in es] or [k for k in by if not k.startswith("_")]
    return [s for k in order for s in (by.get(k) or []) if isinstance(s, dict) and s.get("id")]


def keyed(shots: list, keys: Path) -> tuple:
    """(the shots with a key, the ids without one)"""
    have = [s for s in shots if (Path(keys) / f"{s['id']}.png").exists()]
    return have, [s["id"] for s in shots if s not in have]


def line_up(log=print) -> None:
    """The asset line runs (it owns the cards' locks for every engine, picture-to-3D and drawing job)."""
    ra = [sys.executable, str(HERE / "assets" / "run_asset.py")]
    st = subprocess.run(ra + ["--status"], capture_output=True, text=True)
    if "not running" in (st.stdout + st.stderr):
        log("3d: starting the asset line")
        r = subprocess.run(ra + ["--start"], capture_output=True, text=True, env=engine_env())
        if r.returncode:
            raise RuntimeError(f"the asset line did not start: {(r.stdout + r.stderr).strip()[-300:]}")


def engine_keys(book: Path, plan: Path, keys: Path, log=print, redo=(), stop=None, only=None) -> int:
    """story_keys.py on the plan, its lines told as they come (and kept in work/video/engine/keys.log). -> its exit code"""
    work = engine_dir(book)
    work.mkdir(parents=True, exist_ok=True)
    keys.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "assets" / "story_keys.py"), str(plan), str(book), str(work), str(keys),
           "--prefix", prefix_of(book), "--jobs", str(KEYS_JOBS)]
    if redo:                             # steps asked for again (`bookcaster video --flow 3d --rebuild`)
        # (all after one flag: story_keys reads the words after the first "--redo" only, and of "--redo spec --redo
        # sheet" the sheet was never asked for: `--rebuild sheet` kept every drawing, 12-07)
        cmd += ["--redo", *redo]
    if stop:                             # the places' steps as far as this one and no further
        cmd += ["--until", stop]
    if only:                             # the places whose name holds these words
        cmd += ["--only", *only]
    with open(work / "keys.log", "a") as f:
        f.write(f"\n=== {time.strftime('%m-%d %H:%M')} {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=str(HERE.parent), env=engine_env(), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for ln in p.stdout:
            f.write(ln)
            f.flush()
            if ln.strip():
                log("3d keys: " + ln.rstrip()[:300])
        return p.wait()


def places_named(book: Path, words: str) -> list:
    """The slugs of the engine's places whose name holds the words (any case)."""
    try:
        pl = json.loads((engine_dir(book) / "places.json").read_text())
    except (OSError, ValueError):
        return []
    w = words.lower().split()
    return [v["slug"] for k, v in pl.items() if all(x in k.lower() for x in w)]


def sets_sheet(book: Path, slugs, out: Path, w: int = 960) -> Path:
    """Every place's set as its own wide pictures, one row a place, on one picture."""
    from PIL import Image
    sys.path.insert(0, str(HERE / "assets"))
    import config as C
    pl = json.loads((engine_dir(book) / "places.json").read_text())
    rows = [sorted((C.LIBRARY / "set" / v["set"] / "ue").glob("*wide*.png")) for v in pl.values()
            if not slugs or v["slug"] in slugs]
    rows = [r for r in rows if r]
    if not rows:
        raise RuntimeError("3d: no set has its wide pictures (see work/video/engine/keys.log)")
    cols, h = max(len(r) for r in rows), w * 9 // 16
    cols2 = 2 if cols > 2 else cols                       # (two a row: each large enough to judge)
    lines = [r[i:i + cols2] for r in rows for i in range(0, len(r), cols2)]
    sh = Image.new("RGB", (cols2 * w, len(lines) * h), (16, 16, 16))
    for j, ln in enumerate(lines):
        for i, f in enumerate(ln):
            sh.paste(Image.open(f).convert("RGB").resize((w, h)), (i * w, j * h))
    out.parent.mkdir(parents=True, exist_ok=True)
    sh.save(out, quality=88)
    return out


def key_sheet(shots: list, keys: Path, out: Path, cols: int = 4, w: int = 480) -> Path:
    """The keys in story order on one picture, each with its shot id (a shot without a key: an empty tile)."""
    from PIL import Image, ImageDraw
    h = w * 9 // 16
    rows = max(1, -(-len(shots) // cols))
    sh = Image.new("RGB", (cols * w, rows * h), (16, 16, 16))
    d = ImageDraw.Draw(sh)
    for i, s in enumerate(shots):
        x, y = (i % cols) * w, (i // cols) * h
        f = Path(keys) / f"{s['id']}.png"
        if f.exists():
            sh.paste(Image.open(f).convert("RGB").resize((w, h)), (x, y))
        d.rectangle([x, y, x + 8 * len(s["id"]) + 8, y + 16], fill=(0, 0, 0))
        d.text((x + 4, y + 2), s["id"] + ("" if f.exists() else "  (no key)"), fill=(255, 220, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sh.save(out, quality=88)
    return out


def run(book: Path, stem: str, t0: float, t1: float, hero, mix: Path, log=print, until: str | None = None,
        render: tuple | None = None, review: str | None = None, redo=(),
        stop: str | None = None, only: str | None = None) -> Path:
    import shot_flow as SF
    # (a place the engine already knows by no such name is said now, not after the plan and the cast's LoRAs: the
    # knight's "The Forge Shed", no place of its chapter, failed after the better part of an hour, 12-04)
    known = engine_dir(book) / "places.json"
    if only and known.exists() and not places_named(book, only):
        try:
            have = ", ".join(json.loads(known.read_text()))
        except (OSError, ValueError):
            have = "?"
        raise RuntimeError(f"3d: no place of this book's engine is named like {only!r} (it has: {have})")
    plan = SF.run(book, stem, t0, t1, hero, mix, log, until="plan", render=render)
    shots = plan_shots(plan)
    keys = keys_dir(SF.shot_dir(book, stem), plan)
    SF._step(book, f"3d keys: figures, sets and staging in the engine ({len(shots)} shots)")
    line_up(log)
    # (on a book's first engine run its places are not listed yet: the words go to story_keys, which matches them
    # against the places it lists; the knight's first set build failed "no place named like 'The Old Forge'", 12-04)
    named = (places_named(book, only) if known.exists() else [only]) if only else None
    if only and not named:
        raise RuntimeError(f"3d: no place of this stretch is named like {only!r}")
    rc = engine_keys(book, plan, keys, log, redo, stop, named)
    if only and known.exists():
        named = places_named(book, only) or named
    if stop:                             # (as far as the sets: their own wide pictures on one sheet)
        op = SF.out_path(book, stem, *(render or (t0, t1)))
        return sets_sheet(book, named, op.with_name(op.stem.replace("_shots", "_3d") + "_sets.jpg"))
    have, lost = keyed(shots, keys)
    if lost:
        log(f"!!! 3d: {len(lost)} of {len(shots)} shots have no engine key: {lost[:12]}")
    if not have:
        raise RuntimeError(f"3d: the engine made no key (story_keys exit {rc}; see {engine_dir(book) / 'keys.log'})")
    op = SF.out_path(book, stem, *(render or (t0, t1)))
    op = op.with_name(op.name.replace("_shots", "_3d"))
    if until == "keys":
        return key_sheet(shots, keys, op.with_name(op.stem + "_keys.jpg"))
    if len(lost) > len(have):
        # (a film mostly without the engine's pictures is not the 3D flow's film: the one room of a poem failed to
        #  build, 88 of its 103 shots were drawn in its place, and after an hour and a half of clips the result took
        #  the place of a better film made before, 12-27. The run fails here and what stood before stays.)
        raise RuntimeError(f"3d: {len(lost)} of {len(shots)} shots have no engine key, more than have one: a place "
                           f"did not build (see {engine_dir(book) / 'keys.log'}); no film is made from the rest")
    # the engine's editor gives its card back before the video model takes both
    subprocess.run([sys.executable, str(HERE / "assets" / "run_asset.py"), "--stop-editor"], capture_output=True,
                   text=True, env=engine_env())
    SF._step(book, f"3d video: {len(have)} shots from their engine keys")
    vplan = directed_plan(book, plan, log)
    SF.supplied_keys(book, stem, vplan, keys, [s["id"] for s in have], log, review=review or "agent", hold=True,
                     key_people_=True, in_place=True, far_ok=True)
    return SF.assemble_stretch(book, stem, vplan, have[0]["id"], have[-1]["id"], op, log)


def directed_plan(book: Path, plan: Path, log=print) -> Path:
    """The plan the video is made from, with what the film's maker put and directed by hand written into it, as the
    keys were (assets/scenes/put.py; story_keys does the same before staging). Given the plan as the director wrote
    it, a close shot directed as a woman smiling down at the manger was animated from its old words, \"holding the
    boy\", and the video model walked a stranger carrying a child into it (12-01). -> the plan's path, or a copy's."""
    sys.path.insert(0, str(HERE / "assets" / "scenes"))
    import put as PUT
    puts, shots = PUT.read(book), PUT.read_shots(book)
    if not (puts or shots):
        return plan
    p = json.loads(Path(plan).read_text())
    PUT.apply_shots(p, shots)
    PUT.apply(p, puts)
    out = Path(plan).with_name(Path(plan).stem + "_directed.json")
    out.write_text(json.dumps(p, indent=1))
    log(f"3d video: {len(shots)} shot(s) directed and {len(puts)} person(s) put by hand, as in the keys")
    return out
