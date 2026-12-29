"""What the video flows share of a chapter's plan (any book; the book's files are the data): the chapter plan from
the text (plan: pictures, looks, wardrobe, moments, reference sheets and their checks), the art style and period read
from the story, the moments of a stretch (span / window helpers), the LoRAs a stretch needs (ensure_loras), the
asset approvals file, and the mix with sound effects. Cached per book under <book>/work/video/.
The staged "full-3D" flow of October that this file drove (assets | stage | review | video: rigged mannequin
models staged in Blender) was removed on 12-19; the flows are `bookcaster video --flow shots | 3d`
(tools/shot_flow.py, tools/engine_flow.py).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
POSE_PY = Path.home() / "tts-ab" / ".venv-pose" / "bin" / "python"
LTX_PY = Path.home() / "tts-ab" / ".venv-ltx" / "bin" / "python"


MIN_FREE_GB = float(os.environ.get("BOOKCASTER_MIN_FREE_GB", "40"))


def disk_check(book, log=print) -> None:
    """Stop BEFORE a step on a nearly full disk (10-22 knight_forged_v3: the drive filled at 01:56 mid-assets, every
    LoRA died on 'No space left on device' and half-written files had to be hunted down)."""
    free = shutil.disk_usage(Path(book) if Path(book).exists() else Path.home()).free / 2**30
    if free < MIN_FREE_GB:
        raise SystemExit(f"!!! only {free:.0f} GB free on the book's drive (need {MIN_FREE_GB:.0f}): free space first")


def _log(msg, log=print):
    log(f"  [3d] {msg}")


JOB_LOG = [None]          # the running job's log (assets / stage / video set it): run() reports there AT ONCE
HEARTBEAT_S = 600


def _step_name(cmd) -> str:
    c = [str(x) for x in cmd]
    i = next((k for k, x in enumerate(c) if x.endswith(".py")), 0)
    return Path(c[i]).name + (f" {c[i + 1]}" if i + 1 < len(c) and not c[i + 1].startswith("/") else "")


def run(cmd: list, logf: Path | None = None, env: dict | None = None, timeout: float | None = None) -> int:
    """Every tool call goes through here (the tests replace it). A failed step is reported to the job log the moment
    it fails, with its last lines, and a long one says it is still running every HEARTBEAT_S (user 10-21: a failed
    LoRA ran unseen for 80 min, its failure only in the step summary at the end)."""
    logf = Path(logf) if logf else None
    if logf:
        logf.parent.mkdir(parents=True, exist_ok=True)
    jl = JOB_LOG[0]
    t0 = time.time()
    with open(logf, "a") if logf else open(os.devnull, "w") as fh:
        fh.write(f"\n$ {' '.join(map(str, cmd))}  [{time.strftime('%H:%M:%S')}]\n") if logf else None
        fh.flush()
        p = subprocess.Popen([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env)
        nxt = HEARTBEAT_S
        while True:
            try:
                p.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                el = time.time() - t0
                if timeout and el > timeout:
                    p.kill()
                    p.wait()
                    raise subprocess.TimeoutExpired(cmd, timeout)
                if jl and el >= nxt:
                    jl(f"  [3d] still running: {_step_name(cmd)} for {el / 60:.0f} min (log {logf})")
                    nxt += HEARTBEAT_S
    if p.returncode and jl:
        tail = ""
        if logf and logf.exists():
            with open(logf, "rb") as fh:
                fh.seek(max(0, logf.stat().st_size - 1500))
                tail = " | ".join(ln.strip() for ln in fh.read().decode("utf-8", "replace").splitlines()[-4:] if ln.strip())
        jl(f"  [3d] !!! step FAILED (rc {p.returncode}, {(time.time() - t0) / 60:.1f} min): {_step_name(cmd)}: {tail[-400:]}")
    return p.returncode


def vdir(book: Path) -> Path:
    return Path(book) / "work" / "video"


def chapter_stem(book: Path, chapter) -> str:
    """'1' / '01' / '01_chapter_1' -> the chapter file stem."""
    files = sorted((Path(book) / "chapters").glob("[0-9][0-9]_*.txt"))
    c = str(chapter)
    for f in files:
        if f.stem == c or f.stem.startswith(c.zfill(2) + "_"):
            return f.stem
    raise SystemExit(f"no chapter {chapter} in {book}/chapters")


# ------------------------------------------------------------------------------------------------- approvals

def approvals_path(book) -> Path:
    return vdir(book) / "stage" / "approvals.json"


def load_approvals(book) -> dict:
    p = approvals_path(book)
    return json.loads(p.read_text()) if p.exists() else {"items": {}}


def save_approvals(book, ap: dict) -> None:
    p = approvals_path(book)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ap, indent=1, ensure_ascii=False))
    tmp.replace(p)


def inventory(book) -> dict:
    """Every asset the flow uses, with its QA sheet and automated verdict: {"<kind>:<name>": {...}}."""
    vd = vdir(book)
    out = {}
    idx = vd / "stage" / "characters" / "index.json"
    if idx.exists():
        for name, ent in json.loads(idx.read_text()).get("characters", {}).items():
            for oid, o in (ent.get("outfits") or {}).items():
                d = Path(o.get("dir", ""))
                key = f"{'creature' if ent.get('kind') == 'creature' else 'character'}:{o.get('key') or d.name}"
                qa = d / "qa.json"
                q = json.loads(qa.read_text()) if qa.exists() else {}
                model = o.get("model") or (str(d / "rigged.blend") if (d / "rigged.blend").exists() else None)
                out[key] = {"kind": key.split(":")[0], "name": name, "outfit": oid or None, "model": model,
                            "qa": str(d / "qa.jpg") if (d / "qa.jpg").exists() else None,
                            "auto": {"built": bool(model and Path(model).exists()),
                                     "pass": False if q.get("blocking") else q.get("pass"),
                                     **({"blocking": q["blocking"]} if q.get("blocking") else {})}}
    pj = vd / "stage" / "props" / "props.json"
    if pj.exists():
        reg = json.loads(pj.read_text())
        reg = reg.get("props", reg) if isinstance(reg, dict) else {}
        for name, e in reg.items():
            if not isinstance(e, dict):
                continue
            out[f"prop:{name}"] = {"kind": "prop", "name": name, "mesh": e.get("mesh"),
                                   "qa": str(vd / "stage" / "props" / "qa.jpg") if (vd / "stage" / "props" / "qa.jpg").exists() else None,
                                   "auto": {"built": bool(e.get("mesh")), "pass": e.get("qa_pass")},
                                   "flag": e.get("approved") is True}
    aj = vd / "stage" / "assets.json"
    if aj.exists():
        for s in json.loads(aj.read_text()).get("sets", []):
            wd = Path(s.get("world_dir", ""))
            sheets = sorted(wd.glob("*sheet*.jpg")) + sorted(wd.glob("qa*.jpg")) if wd.exists() else []
            out[f"set:{s['where']}"] = {"kind": "set", "name": s["where"], "world_dir": str(wd),
                                        "qa": str(sheets[0]) if sheets else None,
                                        "auto": {"built": bool(s.get("built")), "pass": s.get("usable", True)}}
    for n in cast_names(book):
        cd = vd / "charlora" / _reg(book).slug(n)
        lo = sorted((cd / "lora").glob("*.safetensors")) if (cd / "lora").exists() else []
        sheet = cd / "data" / "sheet.jpg"
        out[f"lora:{n}"] = {"kind": "lora", "name": n, "lora": str(lo[-1]) if lo else None,
                            "qa": str(sheet) if sheet.exists() else None, "auto": {"built": bool(lo), "pass": None}}
    return out


def _reg(book):
    """The book's registry (tools/registry.py): the one owner of who and where (10-27)."""
    sys.path.insert(0, str(HERE))
    import registry as RG
    return RG.Book(Path(book))


def person_key(n: str) -> str:
    """One key per person, whatever the spelling ('Dr. Watson' = 'Doctor Watson'): registry.person_key."""
    sys.path.insert(0, str(HERE))
    import registry as RG
    return RG.person_key(n)


def cast_names(book) -> list:
    """look.json's characters, one per person ('Dr. Watson' = 'Doctor Watson': the first-stored key wins)."""
    return _reg(book).people()


CHARLORA_PY = Path.home() / "tts-ab" / ".venv-charlora-igpu" / "bin" / "python"


CONDITION_WORDS = {"torn", "ripped", "ragged", "tattered", "burnt", "burned", "scorched", "singed", "ash", "ashen",
                   "stained", "bloody", "bloodied", "muddy", "dirty", "filthy", "wet", "soaked", "dented", "melted",
                   "broken", "cracked", "grey", "gray", "sooty", "charred", "frayed", "worn"}
# a sheet drawn as a cartoon face (12-11: Elsie, "a girl of about 12, rosy face, blue eyes" in a "festive
# watercolor", came out a picture-book doll with huge eyes; her LoRA, figure and every key followed it, beside a
# captain drawn as a real man). The book's style stays: only the face's proportions are asked about.
CARTOON_ASK = ("Which describes how this face is drawn: (a) realistic, a real person's proportions, as in a portrait "
               "painting; (b) stylised cute, as in a children's picture book, anime or a doll. Answer a or b.")
# (12-11, 95 sheets of four books: "is this a cartoon face... yes or no" answered no for Elsie too; this asks the
# judge to choose, and only Elsie read b)
CARTOON_FIX = ("{name} is drawn with a real person's face and proportions, natural-sized eyes, as in a realistic "
               "portrait painted in this style: not a cartoon, anime or doll face")
SHEET_CHECK_V = 2       # a sheet passed under an older set of questions is asked again (once)
AGE_TOL = (5, 10)        # |read - look| under 25 / older (10-21 calibration: the judge reads young adults as ~25;
                         # Edric "about 19" -> 25 fails, Maren "about 20" -> 25 passes)


def _sheet_facts(plan, style, refs):
    """-> [(job, facts)] for every character sheet: facts = {"name", "age", "gender", "dress" (outfit sheets),
    "base" (the base sheet path, outfit sheets)}. Creatures and places are not checked here."""
    from tts_reader import video
    import remake_chapter as R
    reg = video.registry_at(refs)
    chars, _ = video.looks(plan, reg)
    out = []

    def age(n, desc):       # someone drawn from photographs looks the age the photographs show (11-24), unless the
        if video.face_photos(reg, n) and video.younger_dir(reg, n) is None:   # look is younger: then the look's age
            return None
        return R.age_of(desc)
    by_id = {j["id"]: j for j in video.reference_jobs(plan, style, refs)}
    for n, desc in chars.items():
        j = by_id.get(f"ref_{video.slug(n)}")
        if j and not R.is_creature(desc):
            out.append((j, {"name": n, "age": age(n, desc), "gender": R.gender_of(desc),
                            **({"infant": True} if video.is_infant(desc) else {})}))
    base = {f["name"]: j["path"] for j, f in out}
    oj = {j["id"]: j for j in video.outfit_jobs(plan, style, refs)}
    for n, rows in (plan.get("wardrobe") or {}).items():
        if n not in chars or R.is_creature(chars[n]):
            continue
        for row in rows:
            j = oj.get(f"ref_{video.slug(n)}_{video.slug(row['id'])}")
            if j:
                out.append((j, {"name": n, "age": age(n, chars[n]), "gender": R.gender_of(chars[n]),
                                "dress": row.get("dress") or row["id"], "outfit": row["id"], "base": base.get(n),
                                "look": chars[n]}))
    return out


def _sheet_verdicts(items) -> dict:
    """VL on the headshot half (age, gender) and the full-length half (outfit); numeric outfit-vs-base difference.
    -> {job id: [failing facts]}"""
    import remake_chapter as R
    q, fails = [], {}
    for j, f in items:
        ask_h = {"age": "How old does this person look, judging by the face and skin? Answer with one number.",
                 "gender": "Is this person a man or a woman? Answer man or woman."}
        if f.get("infant"):       # a baby: a number of years is no answer, and nobody reads a baby's sex
            ask_h = {"infant": "Is this a tiny baby, an infant under two years old? Answer yes or no."}
        else:                     # (a baby's face is round and large-eyed: not asked)
            ask_h["cartoon"] = CARTOON_ASK
        if f.get("style_only"):
            ask_h = {"cartoon": CARTOON_ASK} if "cartoon" in ask_h else {}
            if not ask_h:
                continue
        q.append({"id": j["id"] + "|h", "image": j["path"], "crop": [0, 0, 0.5, 1], "ask": ask_h})
        if f.get("dress") and not f.get("style_only"):
            # the outfit's SHORT name (10-21: the planner's long "...worn over his original jerkin" text made the judge
            # answer no to a correct armour sheet; pose/background swamp a pixel diff vs the base sheet)
            # what DISTINGUISHES the outfit from the base look (10-21: "is she wearing a dress?" passed Maren's
            # untorn "torn dress"): its new garments in plain words (the judge doesn't know "star-iron"), else its
            # condition words (torn, ash, stained...)
            gw = [g for g in R.outfit_words(f["dress"])["garment"] if g not in R.outfit_words(f.get("look", ""))["garment"]]
            cw = sorted(set(re.findall(r"[a-z]+", f["dress"].lower())) & CONDITION_WORDS)
            ask_b = {"dress": f"Is this person wearing {f['outfit']}? Answer yes or no."}
            if gw:
                ask_b["dress2"] = f"Is this person wearing {', '.join(gw[:3])}? Answer yes or no."
            elif cw:
                ask_b["dress2"] = f"Are this person's clothes {' and '.join(cw[:3])}? Answer yes or no."
            q.append({"id": j["id"] + "|b", "image": j["path"], "crop": [0.5, 0, 1, 1], "ask": ask_b})
    ans = R.vl_batch(q)
    if q and not ans:                             # the judge did not run (memory, crash): never a silent pass
        raise SystemExit("sheet check: the vision judge gave no answers (see the vl_batch line above)")
    for j, f in items:
        fl, h, b = [], ans.get(j["id"] + "|h", {}), ans.get(j["id"] + "|b", {})
        if j["id"] + "|h" not in {x["id"] for x in q}:      # (nothing to ask of it)
            continue
        if not h:
            fails[j["id"]] = ["not checked: no judge answer"]
            continue
        m = re.search(r"\d+", str(h.get("age", "")))
        if f.get("infant"):
            if not str(h.get("infant", "")).lower().startswith("yes"):
                fl.append("age: reads older, look a tiny baby")
        elif f.get("age") is not None and m:
            tol = AGE_TOL[0] if f["age"] < 25 else AGE_TOL[1]
            if abs(int(m.group()) - f["age"]) > tol:
                fl.append(f"age: reads {m.group()}, look {f['age']:.0f}")
        if not f.get("infant") and f.get("gender") in ("man", "woman") and h.get("gender") and f["gender"] not in str(h["gender"]).lower():
            fl.append(f"gender: reads {h['gender']}, look {f['gender']}")
        if str(h.get("cartoon", "")).strip(" (").lower().startswith("b"):
            fl.append("style: a cartoon face")
        if f.get("dress"):
            key_ = "dress2" if b.get("dress2") else "dress"      # the distinguishing question decides when asked
            if b.get(key_) and not str(b[key_]).lower().startswith("yes"):
                fl.append(f"outfit: not {f['outfit']}")
        if fl:
            fails[j["id"]] = fl
    return fails


def photo_ages(plan, style, refs, log=print, ask=None) -> list:
    """Before the sheets are drawn: the age each photograph of a person reads is asked once (faces/<person>/
    ages.json). Where the look is younger than the photographs by more than video.PHOTO_AGE_GAP and they are not
    yet shown at that age, the person's sheets drawn from them as photographed are removed, so the sheet is drawn
    again from the younger ones (the 3D model and the LoRA follow the sheet). ask: the vision judge
    (remake_chapter.vl_batch). -> the people whose sheets were removed"""
    from tts_reader import video
    reg = video.registry_at(refs)
    chars, _ = video.looks(plan, reg)
    if ask is None:
        import remake_chapter as R
        ask = R.vl_batch
    dirs = {}
    for n in chars:
        ps = video.photos_by_view(reg, n)
        if ps:
            dirs.setdefault(reg.vd / "faces" / video.slug(reg.person(n) or n), []).append(n)
    q = []
    for d in dirs:
        have = video.photo_ages(d)
        q += [{"id": str(f), "image": str(f), "ask": {"age": video.PHOTO_AGE_ASK}}
              for f in sorted(d.glob("*.png"))[:video.PHOTO_MAX] if f.name not in have]
    ans = ask(q) if q else {}
    for d in dirs:
        have = video.photo_ages(d)
        for f in sorted(d.glob("*.png")):
            m = re.search(r"\d+", str((ans.get(str(f)) or {}).get("age", "")))
            if m:
                have[f.name] = int(m.group())
        if have:
            (d / "ages.json").write_text(json.dumps(have, indent=1))
    out = []
    for d, names in dirs.items():
        yd = video.younger_dir(reg, names[0])
        if yd is None or all((yd / f.name).exists() for f in sorted(d.glob("*.png"))[:video.PHOTO_MAX]):
            continue
        base = [j for j in video.reference_jobs(plan, style, refs) if j["id"] in {f"ref_{video.slug(n)}" for n in names}]
        own = {j["path"] for j in base}       # ... and the outfit sheets drawn from those
        gone = base + [j for j in video.outfit_jobs(plan, style, refs) if own & set(j.get("refs") or [])]
        for j in gone:
            Path(j["path"]).unlink(missing_ok=True)
        _log(f"plan: {names[0]} is drawn younger than photographed (the photographs read "
             f"{min(video.photo_ages(d).values()):.0f}): each is shown at the look's age first, and "
             f"{len(gone)} sheet(s) are drawn again from those", log)
        out += names
    return out


def check_sheets(plan, style, refs, log=print, tries: int = 2) -> dict:
    """The look contract at the source (user 10-21: "bookcaster should catch and fix these"): every character sheet
    reads the look's age (headshot) and gender, and an outfit sheet shows its outfit and differs from the base
    sheet. A failing sheet is redrawn IN PLACE (the same file: everything finds it by its prompt hash) with a new
    seed and the failing facts stated, up to `tries` times; the attempt with the fewest failures is kept.
    -> {job id: still failing facts} (also refs/sheet_checks.json)."""
    from tts_reader import video
    ck = refs / "sheet_checks.json"
    try:
        passed = json.loads(ck.read_text()).get("passed") or {}
    except (OSError, ValueError):
        passed = {}
    try:            # (a book's sheets checked before the pass record: those that passed are asked the new question
        old_fail = None if passed else set(json.loads(ck.read_text()).get("failing") or {})    # only, not their
    except (OSError, ValueError):                 # age again - a judge's age wobbles, and a redrawn sheet retrains
        old_fail = None                           # its LoRA and figure)
    items = [(j, {**f, **({"style_only": True} if old_fail is not None and j["id"] not in old_fail else {})})
             for j, f in _sheet_facts(plan, style, refs)
             if Path(j["path"]).exists() and passed.get(j["id"]) != _sheet_sig(j["path"])]
    if not items:                                 # every sheet passed these questions as it stands now
        return {}
    fails = _sheet_verdicts(items)
    items = [(j, {k: v for k, v in f.items() if k != "style_only"}) for j, f in items]   # a redraw: all asked
    path_of = {j["id"]: j["path"] for j, _ in items}
    hist = {i: [(len(v), Path(path_of[i]).read_bytes())] for i, v in fails.items()}
    born = {i: Path(path_of[i]).stat().st_mtime for i in fails}     # (the sheet's time, kept if it is kept)
    for k in range(1, tries + 1):
        if not fails:
            break
        _log(f"plan: sheet check: {len(fails)} sheet(s) redrawn (try {k}): {fails}", log)
        redo = []
        for j, f in items:
            if j["id"] in fails:
                fix = []
                for x in fails[j["id"]]:
                    if x.startswith("age"):        # the image model needs age WORDS (10-20: "a youth of 18, smooth
                        a_ = f["age"]               # beardless boyish face, barely grown" fixed Edric; a number did not)
                        fix.append(f"{f['name']} is a tiny baby only weeks old, lying down, with a round soft face "
                                   "and a large head for its small body: not a child, not standing"
                                   if f.get("infant") else f"{f['name']} is {a_:.0f} years old: " + (
                            "a teenage youth, smooth beardless boyish face, soft young features, barely grown"
                            if a_ < 21 else "a young adult, smooth youthful skin, no lines" if a_ < 30 else
                            "an elderly person, deeply lined face, white or grey hair" if a_ >= 60 else
                            f"clearly {a_:.0f}, neither younger nor older"))
                    elif x.startswith("style"):
                        fix.append(CARTOON_FIX.format(name=f["name"]))
                    elif x.startswith("gender"):
                        fix.append(f"{f['name']} is clearly a {f['gender']}")
                    elif x.startswith("outfit"):
                        fix.append(f"clearly visible on the full-length view: {f['dress']}; the clothes look "
                                   "visibly different from image 1")
                redo.append({**j, "seed": j["seed"] + 101 * k, "prompt": j["prompt"] + " IMPORTANT: " + "; ".join(fix) + "."})
        for j in redo:                            # draw_jobs skips existing files: the attempt is kept in hist
            Path(j["path"]).unlink(missing_ok=True)
        # base sheets first, then outfit sheets (drawn from the base: 10-21 one batch = "prompt not encoded")
        is_outfit = {j["id"] for j, f in items if f.get("outfit")}
        for part in ([j for j in redo if j["id"] not in is_outfit], [j for j in redo if j["id"] in is_outfit]):
            if part:
                video.draw_jobs(part, refs, log)
        for j in redo:
            if not Path(j["path"]).exists():      # a failed redraw: put the previous attempt back
                Path(j["path"]).write_bytes(hist[j["id"]][-1][1])
        now = _sheet_verdicts([(j, f) for j, f in items if j["id"] in fails])
        for j, f in items:
            if j["id"] in fails:
                hist[j["id"]].append((len(now.get(j["id"], [])), Path(j["path"]).read_bytes()))
        fails = now
    for i, h in hist.items():                     # keep the best attempt in place (rewritten only when it is not
        best = min(h, key=lambda t: t[0])         # the one there: the LoRA and figure follow the sheet's file)
        if Path(path_of[i]).read_bytes() != best[1]:
            Path(path_of[i]).write_bytes(best[1])
        if best[1] == h[0][1]:                    # the sheet as it was: its time too (a failed redraw put it back)
            os.utime(path_of[i], (born[i], born[i]))
        fails = {k: v for k, v in fails.items() if k != i} if best[0] == 0 else fails
    for j, _ in items:
        if j["id"] not in fails:
            passed[j["id"]] = _sheet_sig(j["path"])
    ck.write_text(json.dumps({"failing": fails, "checked": len(items), "redrawn": sorted(hist),
                              "passed": passed}, indent=1))
    return fails


def _sheet_sig(path) -> str:
    """The question set and the sheet's own bytes: a sheet passed under these questions as it stands now."""
    import hashlib
    return f"{SHEET_CHECK_V}:{hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]}"


PLACE_FITTINGS_FROM = 1880          # a period before this year has none of these fitted to its buildings
PLACE_FITTINGS = {"heating radiators": "a heating radiator (a ribbed or flat metal panel on a wall or under a window)",
                  "electric lights": "an electric light, lamp or light bulb",
                  "light switches or wall sockets": "a light switch or an electric wall socket",
                  "cables or pipes on the walls": "an electric cable or a metal pipe running along a wall"}
# what the redraw is told to show INSTEAD (11-24: "shows none of these: heating radiators" drew them again twice;
# a drawing model draws the words it reads)
PLACE_INSTEAD = {"heating radiators": "the wall below every window is bare wood panelling down to the floor",
                 "electric lights": "lit only by daylight, candles and firelight",
                 "light switches or wall sockets": "every wall surface is plain and unbroken",
                 "cables or pipes on the walls": "every wall surface is plain and unbroken"}
PLACE_CHECK_V = 3                   # a picture judged by an older set of questions is judged again


def _place_verdicts(jobs, per) -> dict:
    """What the vision judge names in each place picture that is out of its period. -> {job id: [things]}"""
    import remake_chapter as R
    ask = (f"This picture should show a place in {per}. List the things in it that could not have existed then "
           f"(look at what is fitted to the walls, floor and ceiling, the lighting, the heating, any writing). "
           f"Answer with a short comma-separated list, or the one word none.")
    # asked to list, the judge answered "none" of a room with heating radiators under its windows (11-24): before
    # those fittings existed it is also asked about each, yes or no
    yr = re.search(r"\b(\d{3,4})\b", per)
    fit = PLACE_FITTINGS if yr and int(yr.group(1)) < PLACE_FITTINGS_FROM else {}
    asks = {"modern": ask, **{k: f"Answer yes or no: does this picture show {q}?" for k, q in fit.items()}}
    ans = R.vl_batch([{"id": j["id"], "image": j["path"], "ask": asks} for j in jobs])
    out = {}
    for j in jobs:
        an = ans.get(j["id"]) or {}
        a = str(an.get("modern", "")).strip().strip(".").lower()
        things = [t.strip() for t in re.split(r"[,;\n]", a) if t.strip()]
        if things and re.match(r"(none|nothing|no)\b", things[0]):
            things = []
        things += [k for k in fit if str(an.get(k, "")).strip().lower().startswith("yes") and k not in things]
        if things:
            out[j["id"]] = things[:6]
    return out


def place_fix(things) -> str:
    """The redraw's extra words: what to show instead of each known fitting; anything else named as absent."""
    pos = list(dict.fromkeys(PLACE_INSTEAD[t] for t in things if t in PLACE_INSTEAD))
    neg = [t for t in things if t not in PLACE_INSTEAD]
    return "; ".join(pos + ([f"the picture shows none of these: {', '.join(neg)}"] if neg else [])) + "."


def check_places(plan, style, refs, log=print, tries: int = 2) -> dict:
    """The period at the source for PLACES (11-24: a room of two hundred years ago came out with today's fittings
    under its windows, and the set built from the picture kept them): when the book has a period, the judge lists
    what in each place picture is out of it; such a picture is redrawn in place with a new seed and those things
    named as absent, up to `tries` times, the attempt with the fewest kept. A picture is judged once (by its
    content: refs/place_checks.json), so a place whose set is built is not redrawn again.
    -> {job id: things still out of period}"""
    import hashlib
    from tts_reader import video
    per = video.period_of(str(Path(refs).parent))
    if not per:
        return {}
    jobs = [j for j in video.reference_jobs(plan, style, refs) if j["size"] == [1024, 576] and Path(j["path"]).exists()]
    memo_p = Path(refs) / "place_checks.json"
    try:
        memo = json.loads(memo_p.read_text())
    except (OSError, ValueError):
        memo = {}
    sig = lambda j: hashlib.sha1(Path(j["path"]).read_bytes()).hexdigest()[:16]
    jobs = [j for j in jobs if (memo.get(j["id"]) or {}).get("sig") != sig(j) or memo[j["id"]].get("v") != PLACE_CHECK_V]
    if not jobs:
        return {i: v["out"] for i, v in memo.items() if v.get("out")}
    fails = _place_verdicts(jobs, per)
    hist = {j["id"]: [(len(fails.get(j["id"], [])), Path(j["path"]).read_bytes(), fails.get(j["id"], []))] for j in jobs}
    for k in range(1, tries + 1):
        redo = [{**j, "seed": j["seed"] + 101 * k, "prompt": j["prompt"] + " IMPORTANT: " + place_fix(fails[j["id"]])}
                for j in jobs if j["id"] in fails]
        if not redo:
            break
        _log(f"plan: place check: {len(redo)} place picture(s) redrawn (try {k}): {fails}", log)
        for j in redo:
            Path(j["path"]).unlink(missing_ok=True)
        video.draw_jobs(redo, refs, log)
        for j in redo:
            if not Path(j["path"]).exists():      # a failed redraw: the previous attempt back
                Path(j["path"]).write_bytes(hist[j["id"]][-1][1])
        now = _place_verdicts(redo, per)
        for j in redo:
            hist[j["id"]].append((len(now.get(j["id"], [])), Path(j["path"]).read_bytes(), now.get(j["id"], [])))
            td = Path(refs) / "place_tries"         # every attempt kept to look at
            td.mkdir(exist_ok=True)
            (td / f"{j['id']}_try{k}.png").write_bytes(hist[j["id"]][-1][1])
        fails = now
    for j in jobs:                                # the best attempt stays in place
        best = min(hist[j["id"]], key=lambda t: t[0])
        Path(j["path"]).write_bytes(best[1])
        memo[j["id"]] = {"sig": sig(j), "out": best[2], "tries": len(hist[j["id"]]) - 1, "v": PLACE_CHECK_V}
    memo_p.write_text(json.dumps(memo, indent=1))
    return {i: v["out"] for i, v in memo.items() if v.get("out")}


LOOK_SEX = (("man", re.compile(r"^\W*(?:an?\s+)?(?:\w+\s+){0,2}(man|boy|gentleman|youth|king|prince|lord)\b", re.I)),
            ("woman", re.compile(r"^\W*(?:an?\s+)?(?:\w+\s+){0,2}(woman|girl|lady|queen|princess)\b", re.I)))


def look_sex(desc) -> str | None:
    """The sex a look opens with ("a man of about 35, ..." -> "man"), or None (a creature, an unclear look)."""
    for sx, rx in LOOK_SEX:
        if rx.search(str(desc or "")):
            return sx
    return None


def voice_cast(book, RG, name) -> dict:
    """What the voice cast step chose for this person (book.cast.json, matched as the registry matches a voice
    label): {"sex": "man"|"woman"|None, "role": its role sentence}."""
    try:
        cast = json.loads((Path(book) / "book.cast.json").read_text())["characters"]
    except (OSError, ValueError, KeyError):
        return {"sex": None, "role": ""}
    for lab, c in cast.items():
        if lab == name or RG.person(lab, narrator=False) == name:
            g = str(c.get("gender") or "").strip()[:1].upper()
            return {"sex": {"M": "man", "F": "woman"}.get(g), "role": str(c.get("role") or "").strip()}
    return {"sex": None, "role": ""}


def looks_of_many(book, plan: dict) -> list:
    """The people of a chapter plan whose look speaks of several people (audit_looks
    asks such a look again): a plan kept from an earlier run still has them, and is planned again for it."""
    from tts_reader import video
    RG = _reg(book)
    try:
        chars, _ = video.looks(plan, RG)
    except Exception:                            # noqa: BLE001 - a plan that cannot be read is not this fault
        return []
    return sorted(n for n, d in chars.items() if look_many(d))


MANY_RX = re.compile(r"\b(men|women|boys|girls|youths|children|people|persons)\b", re.I)


def look_many(desc) -> bool:
    """Whether a look's opening words (before its first comma or what is worn) speak of several people: "a diverse
    group of men of varying ages" - where one person's say "a man of about 40"."""
    from tts_reader import video
    return bool(MANY_RX.search(video.look_head(str(desc or ""))))


def audit_looks(book, text, plan, log=print) -> dict:
    """Every planned look against what the text says about that character (user 10-21: the Knight's look was a
    linen tunic, no armour; the story: the king's knights "rode out in silver armor", one came back "his shield
    melted to a lump on his arm"). Per character the language model reads the passages naming them (their name or
    its last word: "knight(s)", "princess") and corrects a look that contradicts the text at their FIRST appearance
    (later changes belong to the wardrobe; held items stay props). Corrections go through bookcaster.set_look and
    into the chapter plan, so their sheets are redrawn. -> {name: {"was", "now", "why"}} (refs/look_audit.json)"""
    from tts_reader import bookcaster as BC, video
    from tts_reader.score import _chat
    RG = _reg(book)
    chars, _ = video.looks(plan, RG)             # the plan's cast, each with the registry's one look (10-27)
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    fixed = {}
    import hashlib
    lj = vdir(book) / "look.json"
    pinned = (json.loads(lj.read_text()).get("_pinned") or {}) if lj.exists() else {}
    plan_chars = plan.setdefault("look", {}).setdefault("characters", {})
    ck = vdir(book) / "refs" / "look_audit_checked.json"
    checked = json.loads(ck.read_text()) if ck.exists() else {}

    def sig(d):
        return hashlib.sha1((d or "").encode()).hexdigest()[:12]
    for n, desc in chars.items():
        pk = RG.key_in(n, list(pinned))              # a pin under any spelling of them (10-27: exact names only)
        if pk is not None:                           # a look set by hand: kept, and the chapter plan follows it
            if plan_chars.get(n) != pinned[pk]:      # (only a real change is a fix: 10-27 no-op "fixes" were logged)
                was = plan_chars.get(n, desc)
                plan_chars[n] = pinned[pk]
                fixed[n] = {"was": was, "now": pinned[pk], "why": "pinned (bookcaster look)"}
                _log(f"look audit: {n}: the pinned look (set by hand) restored", log)
            continue
        # 11-05: a wife drawn as "a man of about 32": the look's sex against the voice the cast step chose for them
        vc = voice_cast(book, RG, n)
        clash = vc["sex"] and look_sex(desc) and vc["sex"] != look_sex(desc)
        # 12-28: a look is ONE person's. An audit answered that the passages speak of "devout men from every nation"
        # and wrote the look as "a diverse group of men ... standing in a crowd": every training picture of him
        # showed six to nine people, none passed, and the chapter had no video. A look that opens with
        # several people is asked again, whatever was audited before
        many = look_many(desc)
        if checked.get(n) == sig(desc) and not clash and not many:   # audited before with this very look: not asked
            continue                                 # again (10-22: the same look audited each run flipped the
                                                     # Knight's armor off)
        # the passages naming THIS person: the full name, or a word of it that names only them (10-27: the last word
        # "Stoner" audited Julia's look on Helen's passages)
        words = {n.lower()} | {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", n)
                               if len(w) > 2 and RG.person(w, narrator=False) is not None and RG.same(w, n)}
        rx = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")s?\b", re.I)
        hits = [p.strip() for p in paras if rx.search(p)][:14]
        if not hits and not clash and not many:
            continue
        wk = video.wardrobe_key(plan, n, RG)
        later = [f"- {w['id']}: {w.get('dress', '')}" for w in (plan.get("wardrobe") or {}).get(wk, [])] if wk else []
        later_txt = ("\n\nLater outfit changes are ALREADY handled separately (do NOT put these into the look):\n"
                     + "\n".join(later)) if later else ""
        role = (f"\n\nThe voice cast describes {n} as: {vc['role']}" if vc["role"] else "")
        conflict = (f"\n\nCONFLICT: the voice cast gave {n} a {'female' if vc['sex'] == 'woman' else 'male'} voice, "
                    f"but this look makes {n} a {look_sex(desc)}. Decide from the passages and the cast's words which "
                    "is right, and correct the look if it is wrong." if clash else "")
        one = (f"\n\nThe look is of ONE person, also where the passages speak of {n} as many (a crowd, a people, "
               f"'they'): then it is one of them, an ordinary member, and that the passages name many or describe "
               f"nobody is no contradiction." +
               (f" THIS look describes no one person: write it again as one of them, opening 'a man of about N,' "
                f"or 'a woman of about N,' (N an age as a number), then hair, build, face and clothes."
                if many else ""))
        dr = RG.direction() if hasattr(RG, "direction") else ""
        dr = (f"\n\n{dr}What the author's direction adds to a look (its style, its colours, its costume) is no "
              "contradiction; only what the passages themselves say is." if dr else "")
        prompt = (f"A story character, {n}, will be drawn with this look:\n{desc}{later_txt}{dr}\n\nEvery passage of the story that "
                  f"mentions {n}:\n\n" + ("\n\n".join(f"- {h}" for h in hits) or "(none)") + role + conflict + one +
                  f"\n\nDoes the look CONTRADICT what the passages say about {n} when they first appear: whether {n} "
                  f"is a man or a woman, a boy or a girl (by the pronouns and the words for their role the passages use "
                  "for them), their body, age, hair, face, or what they wear? Ignore later changes of clothes and "
                  'anything they hold or carry. Answer only JSON: {"ok": true} or {"ok": false, "why": "<the '
                  'contradiction>", "look": "<the corrected full look, same style and length as the planned one, held '
                  'items left out>"}. The corrected look must STATE what the passages say instead, not just drop the '
                  "contradicted words.")

        def ask_(q):
            try:
                a = _chat(BC.LLM_URL, BC.LLM_MODEL, q, max_tokens=600)
                m = re.search(r"\{.*\}", a, re.S)
                return json.loads(m.group()) if m else {}
            except (OSError, ValueError) as ex:
                raise SystemExit(f"look audit: the language model failed for {n}: {ex}")
        v = ask_(prompt)
        if many and (not v.get("look") or look_many(v["look"])):       # still no one person: asked once more
            v = ask_(prompt + "\n\nAnswer {\"ok\": false, \"why\": ..., \"look\": ...} with the look of ONE of "
                     "them, opening 'a man of about N,' or 'a woman of about N,'.")
        if v.get("look") and look_many(v["look"]):
            _log(f"look audit: {n}: a corrected look that describes no one person is not taken "
                 f"({str(v['look'])[:80]})", log)
            v = {"ok": True}
        now = v["look"] if v.get("ok") is False and v.get("look") else desc
        if clash and look_sex(now) and look_sex(now) != vc["sex"]:     # still disagrees: asked once more, the
            v2 = ask_(prompt + f"\n\nYour answer keeps {n} a {look_sex(now)}. Check again: what do the passages "  # conflict
                      f"call {n} (he or she, and the words for their role)? Answer the same JSON.")      # named
            if v2.get("ok") is False and v2.get("look"):
                v = v2
            elif v2.get("ok") is True:
                _problem_line = f"!!! look audit: {n}: the look says a {look_sex(now)}, the voice is {vc['sex']}: kept"
                _log(_problem_line, log)
        if v.get("ok") is False and v.get("look") and video.literal_safe(v["look"]) != desc:
            key = BC.set_look(Path(book), n, v["look"])
            plan_chars[n] = video.literal_safe(v["look"])
            fixed[n] = {"was": desc, "now": v["look"], "why": v.get("why", "")}
            _log(f"!!! look audit: {key}: {v.get('why', '')} -> {v['look'][:160]}", log)
            checked[n] = sig(video.literal_safe(v["look"]))
        else:
            checked[n] = sig(desc)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_text(json.dumps(checked, indent=1))
    (vdir(book) / "refs").mkdir(parents=True, exist_ok=True)
    (vdir(book) / "refs" / "look_audit.json").write_text(json.dumps(fixed, indent=1, ensure_ascii=False))
    return fixed


def infer_period(book, text: str, log=print) -> str:
    """<book>/period.txt from the text when not set (`bookcaster period` sets it by hand): every drawing prompt
    carries it and the vision judge checks it (user 10-21: "add a specific time period to all descriptions so we
    don't end up with anachronisms")."""
    from tts_reader import bookcaster as BC
    from tts_reader import video
    from tts_reader.score import _chat
    f = Path(book) / "period.txt"
    if f.exists() and f.read_text().strip():
        return f.read_text().strip()
    prompt = ("In what time period and region is this story set? Answer with ONE short phrase: the period's name, "
              "the region, and an approximate year. For a fantasy, future or invented world, name the real or "
              "imagined period whose technology, clothing and buildings it matches. Only the phrase.\n\n"
              + text[:12000])
    a = (_chat(BC.LLM_URL, BC.LLM_MODEL, prompt, max_tokens=60) or "").strip().strip('"').splitlines()[0][:120]
    if a:
        f.write_text(a + "\n")
        _log(f"plan: time period = {a!r} (period.txt; `bookcaster period` changes it)", log)
    return video.period_of(book)


ART_STYLE_ASK = ("Choose the picture style for illustrating this story: one short phrase naming the medium, the "
                 "technique and the look an illustrator would use, suited to the story's genre, era and mood. Only "
                 "the phrase.\n\n")


def infer_art_style(book, text: str, log=print, force: bool = False) -> str:
    """<book>/art_style.txt from the story when the book has no picture style yet (11-05 user: "choose the style from
    the story": a sci-fi book was drawn in the default 19th-century ink-and-watercolour), the way the period is
    (infer_period). A book with art_style.txt, or already planned in a style (a chapter's style.txt), keeps it;
    `bookcaster art` changes it; `bookcaster art --auto` (force) asks again whatever the book has. Asked while the
    planner's language model is up, before the sheets are drawn. -> the style written, or "" (the default stays)."""
    from tts_reader import bookcaster as BC
    from tts_reader.score import _chat
    book = Path(book)
    f = book / "art_style.txt"
    if not force and ((f.exists() and f.read_text().strip()) or any(
            x.read_text().strip() for x in (book / "work" / "video").glob("*/style.txt") if x.is_file())):
        return ""
    try:
        dr = _reg(book).direction() if hasattr(_reg(book), "direction") else ""     # (a song's author's direction:
        a = (_chat(BC.LLM_URL, BC.LLM_MODEL, ART_STYLE_ASK + (f"{dr}\n" if dr else "") + text[:12000],   # its colours)
                   max_tokens=80) or "").strip()
    except Exception as exc:                              # noqa: BLE001 - the default style is the fallback
        _log(f"plan: art style not chosen ({type(exc).__name__}: {exc}): the default style", log)
        return ""
    a = (a.splitlines() or [""])[0].strip().strip('"\'').rstrip(".")[:200]
    if not a:
        _log("plan: art style not chosen (no answer): the default style", log)
        return ""
    f.write_text(a + "\n")
    _log(f"plan: art style = {a!r} (art_style.txt; `bookcaster art` changes it)", log)
    return a


def plan_lint(book, stems, log=print) -> list:
    """The plan's TEXT checked before any GPU time (user 10-21: the day's set/prop rebuilds all came from the plan's
    words): the period is set; every place is one side (its description not both inside and outside); no place
    description paints a staged prop; every moment's `where` is a place; no bare, period-less prop. Fixable ones are
    fixed in code downstream (world.clean_description, normalize_wheres, context prompts); this lists them early.
    -> [lines] (also refs/plan_lint.json)."""
    sys.path.insert(0, str(HERE))
    import world as Wd
    from tts_reader import video
    vd = vdir(book)
    look = json.loads((vd / "look.json").read_text())
    places = look.get("places") or {}
    props = Wd.prop_names(look, vd)
    out = []
    if not video.period_of(book):
        out.append("no time period (`bookcaster period`; the plan reads it from the text)")
    for n, d in places.items():
        cl = [c.strip() for c in re.split(r",|;|\band\b", d or "") if c.strip()]
        sc = [Wd._cue_score(c) for c in cl]
        if any(v > 0 for v in sc) and any(v < 0 for v in sc) and not Wd.VARIANT_RX.search(n):
            out.append(f"place {n!r} mixes inside and outside: the set is drawn as one side, the other clauses dropped")
        hit = [p_ for p_ in props if re.search(rf"\b{re.escape(p_.lower())}s?\b(?!\s+[a-z]{{3,}}\b(?<!\bin)(?<!\bon))", (d or "").lower())]
        if hit:
            out.append(f"place {n!r} names staged prop(s) {sorted(set(hit))[:4]}: left out of the set picture")
    ap = vd / "stage" / "assets.json"
    built = {x["where"] for x in (json.loads(ap.read_text()).get("sets") or [])} if ap.exists() else set()
    for st in stems:
        kp = vd / st / "anim" / "keyframes.json"
        if not kp.exists():
            continue
        RG = _reg(book)                              # any spelling of a described place is that place (10-27)
        bad = sorted({f.get("where") for f in json.loads(kp.read_text()).get("frames", [])
                      if f.get("where") and f["where"] not in set(places) | built
                      and not RG.place_look(f["where"])})
        if bad:
            out.append(f"{st}: moments set in unknown places {[b[:40] for b in bad]}: re-homed by the stage step")
    for ln in out:
        _log("plan check: " + ln, log)
    (vd / "refs").mkdir(exist_ok=True)
    (vd / "refs" / "plan_lint.json").write_text(json.dumps(out, indent=1))
    return out


def normalize_wheres(book, work: Path, log=print, sets: set | None = None, only: set | None = None) -> list:
    """Every keyframe's `where` is a real place of the book, one side of it (10-21 knight ch1): the planner wrote
    "The Forge: a stone building at the edge of ..." (a place's DESCRIPTION as a name) for the river quench and
    the walk to the mountain, and the forge's inside work and its doorway/yard shared one `where` (one set
    drawn from outside). A name with a description is resolved to the place its own prompt names (name words
    x3, description words x1); a place whose moments are both inside and outside gets a "<place> (outside)" /
    "(inside)" variant for the minority side. -> [(index, old, new)], logged; anim/keyframes.json rewritten.
    only: the moment ids to look at (11-24, a staged time window: with only ITS sets built, a stray place outside
    it would be re-homed to one of them)."""
    sys.path.insert(0, str(HERE))
    import world as Wd
    kp = work / "anim" / "keyframes.json"
    if not kp.exists():
        return []
    kf = json.loads(kp.read_text())
    frames = kf.get("frames") or []
    look = json.loads((vdir(book) / "look.json").read_text())
    places = dict(look.get("places") or {})
    RG = _reg(book)                                  # a place under any spelling: the registry's (10-27)
    clean = {f.get("where") for f in frames if f.get("where") and ":" not in f["where"]}
    known = {**{w: "" for w in clean}, **places}
    if sets is not None:
        # the stage step: ONLY the built sets (user 10-21: "only state places in keyframes that have been rendered")
        known = {w: places.get(w) or RG.place_look(w) for w in sets}
    stop = {"the", "a", "an", "of", "below", "above", "behind", "near", "edge", "with", "and", "in", "on", "at"}

    def words(t):
        return {w for w in re.findall(r"[a-z]{4,}", (t or "").lower()) if w not in stop}
    changed = []
    for i, f in enumerate(frames):
        w = f.get("where") or ""
        if only is not None and f.get("shot") not in only:
            continue
        if not w or w in known or (sets is None and (Wd.VARIANT_RX.sub("", w) in known or RG.place_look(w))):
            continue
        if sets is not None and (w in places or RG.place_look(w)):
            continue                                 # a real place whose set is missing: build it, never re-home
        txt = words(f.get("prompt", "") + " " + f.get("motion", ""))
        best = max(known, key=lambda k: 3 * len(words(k) & txt) + len(words(known[k]) & txt))
        changed.append((i, w, best))
        f["where_text"], f["where"] = w, best
    by = {}
    for i, f in enumerate(frames):
        if f.get("where"):
            by.setdefault(Wd.VARIANT_RX.sub("", f["where"]), []).append(i)
    for w, idx in (by.items() if sets is None else ()):
        sc = {i: Wd._cue_score(frames[i].get("prompt", "")) for i in idx}
        n_in, n_out = sum(v > 0 for v in sc.values()), sum(v < 0 for v in sc.values())
        if not (n_in and n_out):
            continue
        minority = "outside" if n_in >= n_out else "inside"
        for i, v in sc.items():
            if (v < 0 if minority == "outside" else v > 0) and frames[i]["where"] == w:
                changed.append((i, w, f"{w} ({minority})"))
                frames[i]["where"] = f"{w} ({minority})"
    if changed:
        kp.write_text(json.dumps(kf, indent=1, ensure_ascii=False))
        for i, a_, b_ in changed:
            _log(f"plan: moment {i} where {a_[:40]!r} -> {b_!r}", log)
    return changed


def plan_scenes(book, f, work: Path, log=print) -> list:
    """The chapter's scenes, once, from the text (user 10-22: "the script processor at the very beginning should
    tell you where each scene change is"): place + side + who is present + props per scene, in plan.json; every
    still picture takes its scene's place. Printed with the time and the first words of each change."""
    from tts_reader import video
    from tts_reader import bookcaster as BC
    pj = work / "plan.json"
    plan = json.loads(pj.read_text())
    text = BC._chapter_text(f)
    ap = vdir(book) / "stage" / "assets.json"          # the sets the book already built are places too
    known = {x["where"]: "" for x in (json.loads(ap.read_text()).get("sets") or []) if x.get("where")} if ap.exists() else {}
    scenes = video.scenes_for(plan, text, BC.LLM_URL, BC.LLM_MODEL, log, known=known)
    pj.write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    lk = vdir(book) / "look.json"
    look = json.loads(lk.read_text()) if lk.exists() else {}
    sys.path.insert(0, str(HERE))
    import registry as RGm
    new = False
    for n, d in ((plan.get("look") or {}).get("places") or {}).items():   # (10-27: stored under each new spelling)
        k, known = RGm.place_slot(look.setdefault("places", {}), n, d)
        if not known and str(d or "").strip():
            look["places"][k], new = d, True
    if new:
        lk.write_text(json.dumps(look, indent=1, ensure_ascii=False))
    tl = Path(book) / "work" / f"{f.stem}.timeline.json"
    starts = {id(s_): t for t, s_ in video.scene_starts(plan, text, json.loads(tl.read_text()))} if tl.exists() else {}
    _log(f"plan: {len(scenes)} scene(s)", log)
    for sc in scenes:
        t = starts.get(id(sc))
        sc["t0"] = round(t, 2) if t is not None else None
        ts = f"{int(t) // 60}:{int(t) % 60:02d}" if t is not None else "?"
        _log(f"  {sc['id']} {ts} P{sc['from']}-{sc['to']} {sc['where']} ({sc['side']}) present {sc['present']}"
             f" props {sc['props']} | \"{sc['first_words'][:60]}\" ({sc['why']})", log)
        if not sc["where"]:
            _log(f"  !!! {sc['id']}: no place", log)
    pj.write_text(json.dumps(plan, indent=1, ensure_ascii=False))      # with each scene's start time (t0)
    return scenes


def known_places(book) -> dict:
    """The places the book has built sets for ({name: "Inside:" / "Outside:" from the set's world.json kind, else ""}:
    the side is known for a set the looks never described)."""
    ap = vdir(book) / "stage" / "assets.json"
    out = {}
    for x in (json.loads(ap.read_text()).get("sets") or []) if ap.exists() else []:
        if not x.get("where"):
            continue
        wj = Path(x.get("world_dir") or "") / "world.json"
        k = json.loads(wj.read_text()).get("kind") if wj.exists() else None
        out[x["where"]] = {"interior": "Inside:", "exterior": "Outside:"}.get(k, "")
    return out


def scene_frames(book, f, work: Path, shots: list, log=print) -> int:
    """Every moment's keyframe facts agree with its scene (video.apply_scene: the scene's place, its id, who is
    present, a creature the text names as a figure); anim/keyframes.json rewritten. -> frames changed."""
    from tts_reader import video
    from tts_reader import bookcaster as BC
    plan = json.loads((work / "plan.json").read_text())
    tl = Path(book) / "work" / f"{f.stem}.timeline.json"
    kp = work / "anim" / "keyframes.json"
    if not plan.get("scenes") or not tl.exists() or not kp.exists():
        return 0
    starts = video.scene_starts(plan, BC._chapter_text(f), json.loads(tl.read_text()))
    tof = {s_["id"]: s_["t"] + 0.5 * float(s_.get("dur") or 0) for s_ in shots}     # the MIDDLE of the moment
    kf = json.loads(kp.read_text())
    chars, _ = video.looks(plan, _reg(book))
    n = 0
    for fr in kf.get("frames") or []:
        t = tof.get(fr.get("shot"))
        sc = video.scene_at_t(starts, t) if t is not None else None
        if not sc:
            continue
        ch = video.apply_scene(fr, sc, chars, {**known_places(book), **((plan.get("look") or {}).get("places") or {})})
        if ch:
            n += 1
            _log(f"  scene {sc['id']}: {fr.get('shot')}: " + "; ".join(ch), log)
    kp.write_text(json.dumps(kf, indent=1, ensure_ascii=False))
    _log(f"plan: {n} moment(s) brought into their scene", log)
    return n


def plan(book, chapter, log=print, shot_flow: bool = False) -> dict:
    """Stage 0 of the full-3D flow, from the text (10-21: the flow could only REMAKE a 2D-animated chapter - its
    moment list was the 2D clips that existed - so a fresh book had no moments and old runs leaked in).
    The language model plans the pictures + looks + wardrobe (bookcaster's picture planner) and the moments +
    their frame facts (who / where / motion: the animator's plan-only phase, anim/keyframes.json); every planned
    moment goes into anim/manifest.json (no clip yet); the reference sheets (portraits, outfits) and the chapter's
    still pictures (the gaps between moments) are drawn. Nothing is animated here.
    shot_flow: the chapter goes on to the shot flow (bookcaster.shots_ready): no acts pass in the review (it never
    reads them) and the language model is left up after the stills (its wardrobe asks next; 11-06: stopped here and
    started again 22 s later, a ~40 s cold start)."""
    JOB_LOG[0] = log
    disk_check(book, log)
    from tts_reader import animate, video
    from tts_reader import bookcaster as BC
    book = Path(book)
    stem = chapter_stem(book, chapter)
    f = next(x for x in BC.chapter_files(book) if x.stem == stem)
    work = BC._video_work(book, f)
    animate.igpu("strata", log)                       # the planner's language model (iGPU)
    infer_art_style(book, BC._chapter_text(f), log)   # (before the plan: its pictures and sheets are drawn in it)
    _log("plan: pictures, looks, wardrobe", log)
    BC.plan_pictures_for(book, f, log)
    plan_scenes(book, f, work, log)
    _log("plan: moments + keyframe facts (no drawing)", log)
    r = BC.animate_for(book, f, "animated", log, phase="plan-only")
    normalize_wheres(book, work, log)
    scene_frames(book, f, work, r["shots"], log)
    import plan_review                           # the plan checked for agreement BEFORE any drawing (user 10-22)
    _log("plan: review (rules + the language model, scene by scene, two passes)", log)
    plan_review.review(book, f, work, r["shots"], log, acts=not shot_flow)
    plan_lint(book, [stem], log)
    animate.igpu("strata", log)                   # "active" is not "answering" (10-21: a starting unit refused)
    from urllib.request import urlopen
    for _ in range(60):
        try:
            urlopen(BC.LLM_URL.rsplit("/chat/", 1)[0] + "/models", timeout=5)
            break
        except OSError:
            time.sleep(5)
    infer_period(book, BC._chapter_text(f), log)
    fx = audit_looks(book, BC._chapter_text(f), r["plan"], log)
    # every cast member gets a sheet, not only those in a still picture: assets builds each one's model + LoRA
    # from it (10-22: the King, only in moments, had none and his LoRA failed after 50 min of drawing)
    # (in the PLAN's spelling of each person: 10-27, look.json's "Doctor Watson" was never `in` the plan's "Dr. Watson")
    chars = (r["plan"].get("look") or {}).get("characters") or {}
    RG = _reg(book)
    r["plan"]["sheet_cast"] = [k for k in (RG.key_in(n, list(chars)) for n in RG.people()) if k]
    pj = work / "plan.json"
    saved = json.loads(pj.read_text())
    saved["sheet_cast"] = r["plan"]["sheet_cast"]
    for n, v in (fx or {}).items():           # the corrected looks into the chapter plan (sheet prompts follow)
        saved.setdefault("look", {}).setdefault("characters", {})[n] = r["plan"]["look"]["characters"][n]
    pj.write_text(json.dumps(saved, indent=1, ensure_ascii=False))
    # the planning is done: hand the iGPU's ~77 GB back (10-21: the language model stayed up and the sheet judge
    # was skipped for memory); the 3D flow never starts the 2D VAE server, so stop it here
    if subprocess.run(["systemctl", "--user", "is-active", "-q", animate.STRATA_UNIT]).returncode == 0:
        _log("plan: stopping the language model (planning done)", log)
        subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
        time.sleep(5)
        animate._flush()
    man = [{**{k: s[k] for k in ("id", "kind", "t", "dur", "pic")},
            "out": s.get("out") or str(work / "anim" / f"{s['id']}.mp4")} for s in r["shots"]]   # (the animator's name)
    (work / "anim").mkdir(parents=True, exist_ok=True)
    (work / "anim" / "manifest.json").write_text(json.dumps(man, indent=1))
    _log(f"plan: {len(man)} moments ({sum(1 for m in man if m['kind'] == 'talk')} talk) -> anim/manifest.json", log)
    refs = vdir(book) / "refs"
    miss = 0
    # ONE drawing session for the sheets, their redraws and the stills: the model stays loaded on BOTH cards (10-21
    # plan items 3/4: 11 stills took ~11 min on one card after the sheets' own separate loads)
    with video.drawing_session(work / "anim" / "draw.log", log):
        return _plan_draw(book, f, r, refs, man, work, log, shot_flow)


def _plan_draw(book, f, r, refs, man, work, log, shot_flow: bool = False) -> dict:
    from urllib.request import urlopen
    from tts_reader import animate, video
    from tts_reader import bookcaster as BC
    miss = 0
    # the sheets' style is the registry's REFERENCE style (the chapter's own; photographic when nobody chose one),
    # the same words charlora and the keys look the sheets up by (11-24: it was the planner's picture style)
    st = _reg(book).ref_style(Path(work).name)
    # base sheets FIRST: an outfit sheet is drawn from its character's base sheet (10-21: one batch = 3 outfit
    # sheets failed, their reference not drawn yet)
    photo_ages(r["plan"], st, refs, log)
    for kind, jobs in (("reference", video.reference_jobs), ("outfit", video.outfit_jobs)):
        todo = [j for j in jobs(r["plan"], st, refs) if not Path(j["path"]).exists()]
        if todo:
            _log(f"plan: drawing {len(todo)} {kind} sheet(s)", log)
            video.draw_jobs(todo, refs, log)
            miss += len(todo)
        left = [j["id"] for j in jobs(r["plan"], st, refs) if not Path(j["path"]).exists()]
        if left:
            raise SystemExit(f"plan: {kind} sheet(s) not drawn: {left}")
    bad = check_sheets(r["plan"], st, refs, log)
    if bad:
        _log(f"!!! plan: {len(bad)} sheet(s) still fail after their redraws (refs/sheet_checks.json): {bad}", log)
    out_ = check_places(r["plan"], st, refs, log)
    if out_:
        _log(f"!!! plan: {len(out_)} place picture(s) still show things out of period (refs/place_checks.json): {out_}", log)
    _log("plan: the chapter's still pictures (the stretches between moments)", log)
    # the stills' picture check asks the language model (10-22: it was stopped for the sheet judge's memory, so
    # every still went unchecked - "picture check skipped"): up again for the stills only, then down
    animate.igpu("strata", log)
    for _ in range(60):
        try:
            urlopen(BC.LLM_URL.rsplit("/chat/", 1)[0] + "/models", timeout=5)
            break
        except OSError:
            time.sleep(5)
    ok = False
    try:
        BC.draw_pictures_for(book, f, log)
        ok = True
    finally:
        if not (ok and shot_flow):
            subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
    return {"moments": len(man), "refs_drawn": miss, "manifest": str(work / "anim" / "manifest.json")}


FAILED_BEFORE = "failed before on these very inputs: not tried again until its look or sheet changes"


PICK_AGAIN = "its checkpoints were never compared (picked again, no training)"


def lora_todo(book, only=None) -> dict:
    """The cast (look.json characters, creatures included) whose LoRA is missing -> {name: why}. charlora's own
    input hash decides a retrain when the look/refs change; this is the cheap plan-time listing."""
    vd = vdir(book)
    out = {}
    RG = _reg(book)
    lj = vd / "look.json"
    props = (json.loads(lj.read_text()).get("props") or {}) if lj.exists() else {}
    for n in RG.people():
        # 11-05 user: props are drawn from words - a cast member the plan also lists as a prop never gets a LoRA
        if person_key(n) in {person_key(p) for p in props}:
            continue
        if only is not None and not any(RG.same(n, o) for o in only):
            continue
        if _failed_current(book, n):    # a non-person whose build failed on these very inputs: listed, not trained
            out[n] = FAILED_BEFORE
            continue
        # one chapter's cast (10-25: Acts 2 would retrain Acts 1's Jesus), matched PER PERSON (10-27: look.json keeps
        # "Doctor Watson" first, the chapter says "Dr. Watson": Watson never got a LoRA and was drawn from words alone)
        if only is not None and not any(RG.same(n, o) for o in only):
            continue
        d = vd / "charlora" / RG.slug(n) / "lora"
        if not any(d.glob("*.safetensors")) if d.exists() else True:
            out[n] = "no LoRA yet"
            continue
        # a LoRA from an old sheet / model / look is stale too (10-21: the Knight's tunic LoRA after armour)
        bj = d.parent / "build.json"
        if not bj.exists():          # build.json = a finished build (10-22: Hulda's stopped at step 100 by a full
            out[n] = "unfinished (its build stopped part-way)"     # disk, and her step-100 file passed as done)
            continue
        try:
            sys.path.insert(0, str(HERE))
            import charlora as L
            bjd = json.loads(bj.read_text()) if bj.exists() else {}
            prev = bjd.get("hash")
            if prev and not L.hash_current(L.Char(str(book), n), prev, None, bjd.get("shape_hash")):
                out[n] = "stale (its look, sheet or model changed)"
            elif L.pick_stale(d.parent):       # trained, but the best checkpoint was chosen from an older LoRA's
                out[n] = PICK_AGAIN            # test pictures: charlora picks again, without training
        except Exception as exc:                          # noqa: BLE001 - the listing must not stop the job
            out[n] = f"unknown ({type(exc).__name__}: {exc})"
    return out


def register(book) -> dict:
    """Add every asset of the inventory to approvals.json (new ones pending; flags already set in the tools'
    files count as approved)."""
    ap = load_approvals(book)
    items = ap.setdefault("items", {})
    inv = inventory(book)
    for k, v in inv.items():
        e = items.setdefault(k, {"status": "pending", "since": time.strftime("%Y-%m-%d %H:%M")})
        e.update({x: v.get(x) for x in ("kind", "name", "qa", "auto")})
        if e["status"] == "dropped":                 # back in the plan: to be reviewed again
            e["status"] = "pending"
        if v.get("flag") and e["status"] == "pending":
            e["status"], e["by"] = "approved", "tool flag"
    # an item the plan no longer has is not waiting for anyone (10-21: rejected and dropped items kept the review
    # list at "38 pending"); decisions already made are kept as they are
    for k, e in items.items():
        if k not in inv and e["status"] == "pending":
            e.update(status="dropped", at=time.strftime("%Y-%m-%d %H:%M"))
    save_approvals(book, ap)
    return ap


def approve(book, keys: list, status: str = "approved", by: str = "user") -> list:
    """Approve (or reject) items; propagate to the tools' own flags (props.json, rig.json) the planner reads."""
    ap = register(book)
    items, done = ap["items"], []
    vd = vdir(book)
    for k in keys:
        hits = [x for x in items if x == k or x.split(":", 1)[-1].lower() == k.lower()]
        for x in hits:
            items[x].update(status=status, by=by, at=time.strftime("%Y-%m-%d %H:%M"))
            done.append(x)
            kind, name = x.split(":", 1)
            if kind == "prop":
                pj = vd / "stage" / "props" / "props.json"
                reg = json.loads(pj.read_text())
                tgt = reg.get("props", reg)
                if isinstance(tgt.get(name), dict):
                    tgt[name]["approved"] = status == "approved"
                    pj.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
            if kind == "creature":
                inv = inventory(book).get(x, {})
                m = inv.get("model")
                if m and (Path(m).parent / "rig.json").exists():
                    rj = Path(m).parent / "rig.json"
                    d = json.loads(rj.read_text())
                    d["approved"] = status == "approved"
                    rj.write_text(json.dumps(d, indent=1))
    save_approvals(book, ap)
    return done


def auto_approve(book) -> list:
    """The automated checks gate: an item whose tool QA passed (built + pass true; sets: built + usable) is approved
    'auto'; an item without a verdict stays pending (listed)."""
    ap = register(book)
    keys = [k for k, e in ap["items"].items() if e["status"] == "pending" and (e.get("auto") or {}).get("built")
            and (e.get("auto") or {}).get("pass") is True]
    return approve(book, keys, by="auto")


def pending(book) -> list:
    return [k for k, e in register(book)["items"].items() if e["status"] == "pending"]


# ------------------------------------------------------------------------------------------------- a time window
# (11-24: `assets`, `stage` and `video --flow 3d` take --from/--to as the shots flow does. One span "t0:t1" -> the ids
# of the moments that START in it -> each step works on those ids; no span = None = everything, as before.)

def parse_span(span) -> tuple | None:
    """bookcaster's span "t0:t1" (seconds) -> (t0, t1); None / "" = the whole chapter."""
    if not span:
        return None
    t0, t1 = span.split(":") if isinstance(span, str) else span
    return float(t0), float(t1)


def span_ids(moments: list, span) -> set | None:
    """The ids of the moments whose start is in [t0, t1) (mannequin_flow.entries' rule); None = no window."""
    sp = parse_span(span)
    return None if sp is None else {m["id"] for m in moments if sp[0] <= float(m["t"]) < sp[1]}


def span_use(moments: list, ids: set | None, frames: dict, plan: dict, tl=()) -> dict:
    """Who, where and which props the moments *ids* (None = all) show, each in first-seen order, + "wear" [(who, t)]:
    an action moment's keyframe; a talk moment's picture and the speaker of its quote (scene_stage.moment_frame);
    the place also as the plan's scene at the moment's middle has it (the scene layer rules every moment by it)."""
    pics = {p["id"]: p for p in plan.get("pictures") or []}
    scenes = sorted((s for s in plan.get("scenes") or [] if s.get("t0") is not None), key=lambda s: s["t0"])
    who, where, props, wear = {}, {}, {}, []
    for m in sorted(moments, key=lambda m: m["t"]):
        if ids is not None and m["id"] not in ids:
            continue
        f, p = frames.get(m["id"]), pics.get(m.get("pic")) or {}
        people = list((p if f is None else f).get("who") or [])
        if f is None:
            q = [x for x in tl if float(x["t"]) <= float(m["t"]) + 0.05]
            spk = m.get("speaker") or (q[-1].get("speaker") if q and q[-1].get("kind") == "quote" else None)
            if spk and spk != "narrator" and spk not in people:
                people.insert(0, spk)
        mid = float(m["t"]) + 0.5 * float(m.get("dur") or 0)
        sc = [s for s in scenes if s["t0"] <= mid + 0.05]
        for w in people:
            who[w] = 1
            wear.append((w, float(m["t"])))
        for w in ((f or {}).get("where") or p.get("where"), sc[-1].get("where") if sc else None):
            if w:
                where[w] = 1
        props.update(dict.fromkeys((f or {}).get("props") or []))
    return {"who": list(who), "where": list(where), "props": list(props), "wear": wear}


def chapter_moments(book, stem) -> list:
    """The chapter's moments in time order: anim/manifest.json + the ones the scene layer added (as
    remake_chapter.Ctx reads them)."""
    cd = vdir(book) / stem
    man = json.loads((cd / "anim" / "manifest.json").read_text())
    xm = cd / "stage" / "extra_moments.json"
    have = {m["id"] for m in man}
    return sorted(man + [m for m in (json.loads(xm.read_text()) if xm.exists() else []) if m["id"] not in have],
                  key=lambda m: m["t"])


def window(book, stem, span) -> dict | None:
    """What the moments of a chapter's time window use: {"ids", "who", "where", "props", "wear", "cast" (the
    registry's name of each person), "bases" (the prop families)}; None without a span."""
    sp = parse_span(span)
    if sp is None:
        return None
    book = Path(book)
    cd = vdir(book) / stem
    ms = chapter_moments(book, stem)
    ids = span_ids(ms, sp)
    if not ids:
        raise SystemExit(f"no moment of {stem} starts in {sp[0]:g}-{min(sp[1], 99999):g} s (its moments run "
                         f"{ms[0]['t']:g}-{ms[-1]['t'] + ms[-1]['dur']:g} s)" if ms else f"{stem} has no moments yet")
    kp, tl = cd / "anim" / "keyframes.json", book / "work" / f"{stem}.timeline.json"
    frames = {f["shot"]: f for f in (json.loads(kp.read_text()).get("frames") or [])} if kp.exists() else {}
    use = span_use(ms, ids, frames, json.loads((cd / "plan.json").read_text()),
                   json.loads(tl.read_text()) if tl.exists() else ())
    RG = _reg(book)
    import props_build as PB
    return {**use, "ids": ids, "span": sp, "cast": list(dict.fromkeys(RG.person(w) or w for w in use["who"])),
            "bases": PB.moment_bases(cd, ids)}


# ------------------------------------------------------------------------------------------------- stages


def _ctx(book, stem, full3d=True):
    if full3d:
        os.environ["REMAKE_FULL3D"] = "1"
    import remake_chapter as R
    R.ALERT = JOB_LOG[0]
    out = vdir(book) / stem / "flow3d"
    out.mkdir(parents=True, exist_ok=True)
    return R, R.Ctx(Path(book), stem, out)


def blocked_lines(R, P) -> list:
    """The preflight as status lines: 'blocked: 12 moments wait on prop sword (pending review)'."""
    from collections import defaultdict
    by = defaultdict(list)
    for e in P["entries"]:
        for u in (e.get("unready") or []) + (["no staged shot"] if e.get("route") == "missing" and not e.get("unready") else []):
            by[u].append(e["id"])
    lines = []
    for u, ids in sorted(by.items(), key=lambda kv: -len(kv[1])):
        m = re.match(r"prop '(.+)' has no approved mesh", u)
        reason = (f"prop {m.group(1)} (pending review)" if m else
                  u.replace("has no approved rig", "rig pending review").replace("no own model for", "no model yet for"))
        lines.append(f"blocked: {len(ids)} moment(s) wait on {reason}")
    return lines


def lora_lines(book, only=None) -> list:
    """Status lines for the cast still without a LoRA (their keys would be drawn without one)."""
    return [f"no LoRA: {n} ({why}): `bookcaster assets` trains it" for n, why in lora_todo(book, only).items()]


def ensure_loras(book, log=print, status_cb=None, only=None, rank=None, landed=None) -> list:
    """Train every missing LoRA before any key is drawn (iGPU, cached); returns the names still missing (loud).
    rank: {name: how many of the chapter's moments they are in}: the most first (11-08 user: "the LoRAs in the most
    shots are made first"). landed(name=, ok=) as each build ends, landed(card=) as a card has no more to train."""
    todo = sorted((n for n, w in lora_todo(book, only).items() if w != FAILED_BEFORE),
                  key=lambda n: (-(rank or {}).get(n, 0), n))
    landed = landed or (lambda **k: None)
    if todo and not os.environ.get("BOOKCASTER_SKIP_LORA"):
        # nothing else runs yet: one character per card, all in parallel (user 10-20: XTXs for speed); a card's
        # later characters queue behind its flock
        cards = os.environ.get("BOOKCASTER_LORA_CARDS", "05,65").split(",")    # the iGPU (~3x slower) only by choice
        _log(f"LoRAs: training {todo} on {cards[:len(todo)]} before the keys", log)
        def one(nc):
            """One character: a failure is reported in the JOB log at once and retried once straight away with
            twice the pose drawings (10-21: King's LoRA failed at 12:24, 'only 3 pictures passed', and sat unseen
            for 80 min inside a running job)."""
            n, c = nc
            lg_ = vdir(book) / f"charlora_build_{c}.log"
            for k, n_pose in enumerate((40, 80)):
                rc_ = run(["flock", f"/tmp/gpu-{c}.lock", CHARLORA_PY, "-I", HERE / "charlora.py", "build", book, n,
                           "--card", c, "--n-pose", str(n_pose)], lg_)
                if rc_ == 0 and n not in lora_todo(book, only):
                    _log(f"LoRA {n}: done (card {c})", log)
                    return True
                why = ""
                try:
                    why = [ln for ln in lg_.read_text().splitlines() if f"charlora {n}: FAILED" in ln][-1]
                except (OSError, IndexError):
                    pass
                _log(f"!!! LoRA {n} FAILED on card {c}{' (retrying with 80 pose drawings)' if k == 0 else ''}: "
                     f"{why[-160:]}", log)
                if status_cb:
                    status_cb(step=f"3d assets: LoRA {n} failed{', retrying' if k == 0 else ''}: {why[-100:]}")
            if not _is_person(book, n):        # recorded with its inputs: not tried again until they change
                fp = _failed_path(book, n)
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(json.dumps({"hash": _input_hash(book, n), "why": why[-300:],
                                          "at": time.strftime("%F %T")}, indent=1))
        # one worker per CARD taking the next character as soon as it is free (10-22: the fixed i % 2 split queued
        # Edric behind the Knight on card 05 while card 65 sat idle ~30 min)
        import queue
        q = queue.Queue()
        for n in todo:
            q.put(n)

        def worker(c):
            while True:
                try:
                    n = q.get_nowait()
                except queue.Empty:
                    return landed(card=c)
                landed(name=n, ok=bool(one((n, c))))
        busy = cards[:max(1, min(len(cards), len(todo)))]
        for c in cards[len(busy):]:
            landed(card=c)                  # (more cards than LoRAs: free from the start)
        with ThreadPoolExecutor(len(cards)) as ex:
            list(ex.map(worker, busy))
    # 11-05: a LoRA that failed for a cast member who is not a person (a creature, a craft, an object: charlora's own
    # kind) is said and left out - its keys use its sheet, as without a LoRA; only a person's missing LoRA stops the
    # run (a spacecraft in the cast passed 2-3 of 80 pictures through the face checks and stopped the whole job)
    left, other = [], []
    for n, why in lora_todo(book, only).items():
        (left if _is_person(book, n) else other).append(f"no LoRA: {n} ({why}): `bookcaster assets` trains it")
    for ln in other:
        _log(f"!!! {ln} - not a person: going on without it (its keys use its sheet)", log)
    for ln in left:
        _log("!!! " + ln, log)
    return left


def _input_hash(book, name):
    """charlora's input hash of the cast member now (look, outfits, sheets, models, style), or None."""
    try:
        sys.path.insert(0, str(HERE))
        import charlora as L
        return L.input_hash(L.Char(str(book), name), L.STEPS)
    except Exception:                                   # noqa: BLE001
        return None


def _failed_path(book, name) -> Path:
    return vdir(book) / "charlora" / _reg(book).slug(name) / "failed.json"


def _failed_current(book, name) -> bool:
    """A non-person's LoRA failed before with the inputs it has now (11-05: a spacecraft failed twice for 80 minutes
    every run): its look or sheet must change before it is tried again."""
    f = _failed_path(book, name)
    if not f.exists():
        return False
    try:
        h = json.loads(f.read_text()).get("hash")
    except (OSError, ValueError):
        return False
    return bool(h) and h == _input_hash(book, name) and not _is_person(book, name)


def _is_person(book, name) -> bool:
    """charlora's own kind for the cast member (the asset index's kind, else the look's words): human or not."""
    try:
        sys.path.insert(0, str(HERE))
        import charlora as L
        return L.Char(str(book), name).kind == "human"
    except Exception:                                   # noqa: BLE001 - unknown: treated as a person (the run stops)
        return True


OLD_DRAWINGS = "drawings older than the render"


def thin_lines(R, cx, P) -> list:
    """Moments staged from the moment TEXT alone (no scene-layer shot: no props/states, contacts, fx, recipe) - loud
    (10-21: the whole knight ch1 rendered this way while the scene layer existed; the forge lost its recipe)."""
    thin = [e["id"] for e in P["entries"] if e.get("route") in ("stage", "missing") and e.get("shot")
            and Path(e["shot"]).parent != cx.V / "stage" / "shots"]
    return [f"thin text staging (no scene-layer shot) for {len(thin)} moment(s): {thin[:6]}"] if thin else []


def preflight(book, chapter) -> list:
    R, cx = _ctx(Path(book), chapter_stem(Path(book), chapter))
    P = R.plan(cx)
    return blocked_lines(R, P) + thin_lines(R, cx, P) + lora_lines(book)


EVEN_SPLIT = 24     # 48 DiT blocks, half on each card


def _pp_split(out: Path, route: str, default: int) -> int:
    """The split pp_fit suggests for a route from this chapter's own timing (pp_timing.jsonl), else from the book's
    other chapters (10-26: a fresh chapter's first quiet batch ran at the default), else the default.
    10-31 user: with paired decode (--decode-pair, the default) the split is EVEN for every route: the cards run a
    block in the same time (timeline: 0.040 vs 0.041 s) and share the decodes, so the old uneven splits (talk 25,
    quiet 17) only compensated for every decode sitting on card B."""
    import remake_chapter as R
    if "--decode-pair" in os.environ.get("REMAKE_LTX_PP_ARGS", R.LTX_PP_ARGS).split():
        return EVEN_SPLIT
    tj = out / "ltx" / "out" / "pp_timing.jsonl"
    best = _pp_fit([tj]) if tj.exists() else {}
    if route not in best:                   # newest chapter first: today's links/clocks beat a bigger old sample
        for f in sorted(out.parent.parent.glob(f"*/{out.name}/ltx/out/pp_timing.jsonl"),
                        key=lambda f: f.stat().st_mtime, reverse=True):
            best = _pp_fit([f])
            if route in best:
                break
    return best.get(route, default)


def _pp_fit(files: list) -> dict:
    """pp_fit's BEST --split per route over these timing files, decode on card B (the default for every route)."""
    if not files:
        return {}
    r = subprocess.run([str(LTX_PY), str(HERE / "ltx_runner" / "pp_fit.py"), "--decode-b", *map(str, files)],
                       capture_output=True, text=True)
    best, cur = {}, None
    for ln in r.stdout.splitlines():
        m = re.match(r"\[(\w+)\]", ln)
        if m:
            cur = m.group(1)
        m = re.search(r"BEST --split (\d+)", ln)
        if m and cur:
            best[cur] = int(m.group(1))
    return best


def estimate_minutes(P: dict) -> float:
    """Box minutes of the 3D render of a planned chapter (staging + keys + LTX), measured 10-20 on knight ch1."""
    E = P["entries"]
    n_stage = sum(1 for e in E if e["route"] == "stage")
    n_talk_chunks = sum(len(e.get("chunks") or [1]) for e in E if e["route"] == "talk")
    return round(5 + n_stage * 4.0 + len(E) * 0.6 + n_talk_chunks * 3.0 + n_stage * 1.3 + 25, 0)


def holds(book, stem) -> dict:
    """stage/holds.json {"scenes": [...], "moments": [...], "why": {...}}: moments the reviewer holds back (pending a
    re-stage review); they render on a later pass once removed."""
    p = vdir(book) / "stage" / "holds.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    return d.get(stem, d) if isinstance(d, dict) else {}


def audit(R, cx, P, files: dict) -> list:
    """The CPU audit before any GPU second (user 10-20): read every LTX job + prompt + key input. -> problems
    (hard ones block the hold: quoted words, a missing first image, a chained chunk pinned at both ends)."""
    from PIL import Image
    probs = []
    jobs = json.loads(files["talk_jobs"].read_text()) + json.loads(files["act_jobs"].read_text())
    for j in jobs:
        p = j.get("prompt", "")
        if re.search(r"[\"“”]", p):
            probs.append(("HARD", j["name"], "quoted words in the prompt"))
        if j.get("audio") is not None or j["name"].startswith("r_talk"):
            m_ = re.search(R.PROP_WORDS, p, re.I)
            if m_:              # LTX draws described props that the key doesn't show (382's floating plaque)
                probs.append(("HARD", j["name"], f"prop words in a talk prompt: '{m_.group(0)}'"))
        if "stormy" in p.lower() and "inside" in p.lower():
            probs.append(("HARD", j["name"], "sky words in an interior prompt"))
        if j.get("chain_from") and j.get("lock_end"):
            probs.append(("HARD", j["name"], "chained chunk with an end lock (frozen lips)"))
        if j.get("chain_from") and j.get("chain_strength", 1.0) > 0.85 and "a2v" not in j["name"] and j.get("audio"):
            probs.append(("HARD", j["name"], f"chained talk chunk at strength {j.get('chain_strength', 1.0)}"))
        for im in j.get("images", []):
            if not Path(im["path"]).exists():
                probs.append(("HARD", j["name"], f"missing image {im['path']}"))
            else:
                l = sum(Image.open(im["path"]).convert("L").resize((64, 36)).getdata()) / (64 * 36)
                if l < 35:
                    probs.append(("soft", j["name"], f"very dark first image (luma {l:.0f})"))
        if j.get("control") and not Path(j["control"]["path"]).exists():
            probs.append(("HARD", j["name"], "missing control video"))
    for e in P["entries"]:
        for w in R.moment_who(cx, e):
            mo = re.search(r"wearing ([^.;]*)", cx.look(w, e["t"]) or "")
            prm = R.talk_prompt(cx, e) if e["route"] == "talk" else R.i2v_prompt(cx, e, True)
            if mo and mo.group(1).split(",")[0][:25].lower() not in prm.lower() and not R.is_creature(cx.chars.get(w, "")):
                probs.append(("soft", e["id"], f"{w}'s outfit words not in the prompt"))
    return probs


# what a redraw can fix at key strength 0.375. Outfit/prop readings follow the 3D model + staging (Hulda's model reads
# as a leather jacket in 19 of 19 keys, 10-20): they are logged as ASSET findings, never redraw loops
HARD_KEY = ("facial hair", "speaker ", "location", "text", "white:", "back-turned:", "period:")


def _mix_with_sfx(book: Path, stem: str, outdir: Path, log=print) -> Path:
    """work/final/<stem>.mp3 + the chapter's planned sound effects -> a copy in outdir (generation runs only for
    effects not made yet; the score must already be in the final mix)."""
    from tts_reader import sfx
    outdir.mkdir(parents=True, exist_ok=True)
    W = book / "work"
    base = outdir / "score.mp3"
    nosfx = W / "final" / f"{stem}.nosfx.mp3"           # a book mixed with --sfx: start from the mix without them
    shutil.copy(nosfx if nosfx.exists() else W / "final" / f"{stem}.mp3", base)
    sd = W / "sfx" / stem
    out = outdir / "score_sfx.mp3"
    if not (sd / "plan.json").exists():
        _log("no sound-effect plan for this chapter: the score mix is used as is", log)
        shutil.copy(base, out)
        return out
    plan = json.loads((sd / "plan.json").read_text())
    sfx.generate(plan, sd, log)
    sfx.mix(base, W / f"{stem}.mp3", plan, out)
    return out

