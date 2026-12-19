"""The book's character index and the helpers the flows share (any book; the book's look.json is the data).

The index (<book>/work/video/stage/characters/index.json, plan()): per character the kind and height, and per outfit
(the usual look plus every wardrobe row of the book's plans) its entry; per chapter the wardrobe rows (from which
picture an outfit is worn): model_for / outfit_at / model_at read it. Also here: the card locks of the GPU steps
(gpu_turn: /tmp/gpu-<card>.lock per call, after yielding to a waiting LTX gaprun), rembg cut-outs, the Qwen-Image
runner and the vision-model question helper (vl_ask), and a creature's reference sheet (creature_sheet).
The rigged mannequin models that were built here (image-to-3D shape, Blender rig; the 3D flow of October) were
removed on 12-19 with that flow: figures are made in the 3D engine flow (tools/assets/img3d/cast_char.py).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import numpy as np
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
POSE_PY = os.path.expanduser("~/tts-ab/.venv-pose/bin/python")
QWEN_PY = os.environ.get("QWEN_IMAGE_PY", os.path.expanduser("~/tts-ab/.venv-qwenimage/bin/python"))
CREATURE_RX = r"\b(dragon|wyrm|beast|creature|monster|serpent|wolf|horse|bird|no human features|clawed legs|wings)\b"

def log(msg):
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    sys.stderr.flush()


# ------------------------------------------------------------------------------------------------ the cast
def vdir_of(book: str) -> Path:
    p = Path(book).expanduser()
    root = p if p.exists() else Path.home() / "audiobooks" / book
    return root / "work" / "video" if (root / "work" / "video").exists() else root


def height_of(desc: str) -> float:
    """Standing height (m) from the look's words: woman 1.65, man 1.8, child by age, the old a little shorter."""
    d = desc.lower()
    m = re.search(r"\b(?:of|aged)\s+(?:about\s+|around\s+)?(\d{1,3})\b", d)
    age = int(m.group(1)) if m else None
    female = bool(re.search(r"\b(woman|girl|lady|queen|princess|she|her|maid|mother|grandmother|old woman)\b", d))
    h = 1.65 if female else 1.8
    if age is not None and age < 16:
        h = min(h, 0.75 + 0.06 * age)
    if age is not None and age >= 65:
        h -= 0.05
    if re.search(r"\b(tall|towering)\b(?!\s+(hat|boots|collar|helm))", d):
        h += 0.08
    if re.search(r"\b(short|small|slight)\s+(man|woman|stature|build|frame|figure)\b|\b(stooped|hunched)\b", d):
        h -= 0.08
    return round(h, 2)


def key_of(slug: str, oid) -> str:
    return slug if not oid else f"{slug}__{re.sub(r'[^a-z0-9]+', '_', oid.lower()).strip('_')}"


def plan(book: str, models: dict | None = None) -> dict:
    import charlora as L
    vd = vdir_of(book)
    look = json.loads((vd / "look.json").read_text())
    out_root = vd / "stage" / "characters"
    out_root.mkdir(parents=True, exist_ok=True)
    ip = out_root / "index.json"
    old = json.loads(ip.read_text()) if ip.exists() else {}
    idx = {"book": str(vd), "characters": {}}
    for name, desc in (look.get("characters") or {}).items():
        c = L.Char(book, name)
        creature = bool(re.search(CREATURE_RX, desc.lower()))
        ent = {"kind": "creature" if creature else "human", "slug": c.slug, "age": c.age,
               "height": None if creature else height_of(desc), "outfits": {}, "wardrobe": {}}
        prev = (old.get("characters") or {}).get(name, {})
        seen_txt = {}
        for oid in c.outfits:
            k = key_of(c.slug, oid)
            st = strip_held(c.text(oid)).lower().split("wearing", 1)[-1].strip()
            if oid and st in seen_txt:                 # the same body once the held items are props: alias
                ent["outfits"][oid] = dict(ent["outfits"][seen_txt[st]], id=oid, alias_of=seen_txt[st])
                continue
            seen_txt[st] = oid or ""
            sheet = c.sheet(oid)
            mk = out_root / k / "creature_sheet.json"          # a creature's own head sheet wins
            if not oid and mk.exists() and Path(json.loads(mk.read_text())["sheet"]).exists():
                sheet = Path(json.loads(mk.read_text())["sheet"])
            o = {"key": k, "id": oid, "dir": str(out_root / k), "sheet": str(sheet) if sheet else None,
                 "text": c.text(oid)}
            pm = (prev.get("outfits") or {}).get(oid or "", {}).get("model")
            if pm:
                o["model"] = pm
            ent["outfits"][oid or ""] = o
        for ch, pl in c.plans.items():
            rows = (pl.get("wardrobe") or {}).get(name)
            if rows:
                ent["wardrobe"][ch] = [{"from": r["from"], "id": r["id"]} for r in rows]
        if models and name in models:
            for o in ent["outfits"].values():
                o["model"] = models[name]
        idx["characters"][name] = ent
    ip.write_text(json.dumps(idx, indent=1))
    return idx


_PARA = {}


def outfit_at(vd, chapter: str, name: str, t: float):
    """The wardrobe id a character wears at time t (s) of a chapter's recording (None = the usual look):
    the paragraph read at t (the chapter's text + timeline, as tts_reader.video times its pictures) and the
    plan's wardrobe row in force at that paragraph."""
    from tts_reader import video as V
    vd = Path(vd)
    key = (str(vd), chapter)
    if key not in _PARA:
        root = vd.parent.parent
        text = (root / "chapters" / f"{chapter}.txt").read_text()
        tl = json.loads((root / "work" / f"{chapter}.timeline.json").read_text())
        paras = V.paragraphs(text)
        plan = json.loads((vd / chapter / "plan.json").read_text())
        plan = made_outfits_shift(plan, paras)
        _PARA[key] = (V.paragraph_times(paras, tl), plan)
    starts, plan = _PARA[key]
    r = V.outfit(plan, name, V.para_at(starts, float(t)))
    return r["id"] if r else None


MAKE_RX = r"\b(made|makes|making|forged|forges|forging|hammered|crafted|sewed|sewn|wove|woven|built|stitched)\b"
LEAVE_RX = r"\b(walked|rode|set out|set off|left|departed|journeyed|travell?ed|marched|went (north|south|east|west|out|away))\b"


def made_outfits_shift(plan, paras):
    """A wardrobe row that starts where the story MAKES that outfit ("He made the breastplate first ... then the
    helm") is a timing slip: the maker wears it only once it is done; the start moves to the next paragraph where
    the character sets out (walked / rode / left ...), within 15 paragraphs. Returns a corrected copy."""
    import copy as _copy
    plan = _copy.deepcopy(plan)
    for name, rows in (plan.get("wardrobe") or {}).items():
        for r in rows:
            f0 = int(r["from"])
            if f0 >= len(paras):
                continue
            dress_words = [w for w in re.findall(r"[a-z]{4,}", r.get("dress", "").lower())
                           if w not in ("with", "full", "dark", "plain", "faint", "shimmer", "covering", "from", "neck")]
            if re.search(MAKE_RX, paras[f0].lower()) and any(w in paras[f0].lower() for w in dress_words):
                for k in range(f0 + 1, min(f0 + 16, len(paras))):
                    if re.search(LEAVE_RX, paras[k].lower()):
                        r["from_planned"], r["from"] = f0, k
                        r["why"] = f"made in paragraph {f0}; worn from paragraph {k} (sets out)"
                        break
    return plan


def model_at(index: dict, name: str, chapter: str, t: float) -> dict | None:
    """The character's model (index entry + kind/height) for a moment at time t of a chapter."""
    ent = (index.get("characters") or {}).get(name)
    if not ent:
        return None
    oid = outfit_at(index["book"], chapter, name, t) or ""
    o = ent["outfits"].get(oid) or ent["outfits"].get("")
    return dict(o, kind=ent["kind"], height=ent.get("height"), outfit=oid or None) if o else None


# ------------------------------------------------------------------------------------------------ GPU turn
CARDS = ("05", "65")          # the GPU cards (~/bin/hip-index names); "any" = whichever lock is free first
_CARD_OF = {}


def card_of(fd) -> str:
    """The card a gpu_turn() lock belongs to."""
    return _CARD_OF.get(id(fd))


def gpu_turn(card: str = "any"):
    """Yield to a waiting LTX two-card run (gaprun.sh: let it start and finish, <= 15 min), take the card's
    lock, wait for MemAvailable > 15 GB. Returns the open lock file (close it to release)."""
    def pg(pat):
        """PIDs whose PROGRAM (argv[0], or argv[1] for an interpreter: bash x.sh, python x.py) is pat: a
        plain `pgrep -f` also matches every shell whose command line merely mentions the name."""
        r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        out = []
        for x in r.stdout.split():
            pid = int(x)
            if pid == os.getpid():
                continue
            try:
                argv_ = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            except OSError:
                continue
            progs = [a.decode(errors="ignore") for a in argv_[:3] if a and not a.startswith(b"-")]
            if any(os.path.basename(a) == pat for a in progs):
                out.append(pid)
        return out

    def ltx():
        for pid in pg("ltx_split.py"):
            try:
                if "python" in open(f"/proc/{pid}/comm").read():
                    return True
            except OSError:
                pass
        return False
    if pg("gaprun.sh"):
        t0, started = time.time(), False
        while time.time() - t0 < 900:
            if ltx():
                started = True
            elif started or not pg("gaprun.sh"):
                break
            time.sleep(10)
    cards = CARDS if card in (None, "any") else ([card] if isinstance(card, str) else list(card))
    fd = None
    while fd is None:                                  # the FIRST free card's lock (try-lock each), else wait
        for c in cards:
            f_ = open(f"/tmp/gpu-{c}.lock", "w")
            try:
                fcntl.flock(f_, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f_.close()
                continue
            fd = f_
            break
        if fd is None:
            if len(cards) == 1:
                fd = open(f"/tmp/gpu-{cards[0]}.lock", "w")
                fcntl.flock(fd, fcntl.LOCK_EX)
                c = cards[0]
            else:
                time.sleep(5)
    _CARD_OF[id(fd)] = c
    while True:
        av = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 1048576
        if av >= 15:
            break
        time.sleep(10)
    return fd


def hip_env(card: str) -> dict:
    idx = subprocess.run([os.path.expanduser("~/bin/hip-index"), card], capture_output=True, text=True).stdout.strip()
    return dict(os.environ, HIP_VISIBLE_DEVICES=idx)


# ------------------------------------------------------------------------------------------------ steps
def step_refs(o):
    """Figure half of the sheet (right half) + its cut-out on transparent (the drawer's reference)."""
    d = Path(o["dir"])
    d.mkdir(parents=True, exist_ok=True)
    half, cut = d / "ref_figure.png", d / "ref_cut.png"
    if not half.exists():
        from PIL import Image
        im = Image.open(o["sheet"]).convert("RGB")
        w, h = im.size
        im.crop((w // 2, 0, w, h)).save(half) if w > h * 1.2 else im.save(half)
    if not cut.exists():
        rembg_rgba(half, cut, grey=True)
    return half, cut


def rembg_rgba(src, dst, grey=False):
    """rembg isnet cut-out; grey=True composites onto mid-grey (a reference), else keeps RGBA (for Hunyuan)."""
    code = ("import sys; from rembg import remove, new_session; from PIL import Image\n"
            "s=new_session('isnet-general-use'); im=Image.open(sys.argv[1]).convert('RGB'); o=remove(im, session=s)\n"
            "if sys.argv[3]=='1':\n  bg=Image.new('RGBA', o.size, (128,128,128,255)); bg.alpha_composite(o); o=bg.convert('RGB')\n"
            "o.save(sys.argv[2])")
    subprocess.run([POSE_PY, "-I", "-c", code, str(src), str(dst), "1" if grey else "0"], check=True,
                   capture_output=True, text=True)


HELD_RX = (r"[;,.]?\s*(?:and\s+)?(?:(?:strapped|tied|slung|hanging)\s+(?:to|from|over|on)\s+(?:his|her|their)\s+[\w ]+?"
           r"(?:\s+is|\s+are)?\b[^;.]*|(?:holding|holds|carrying|carries|clutching|gripping|wielding)\b[^;.]*|"
           r"(?:a|an|the)?\s*[\w -]*\b(?:in|under) (?:his|her|their) (?:left |right )?(?:hand|hands|arm)\b[^;.]*)")


def strip_held(text: str) -> str:
    """The person WITHOUT held / strapped items (a shield strapped to the forearm, a sword in hand, a helm
    under the arm): those are props (movable, can be dropped or handed over), never baked into the body mesh."""
    t = re.sub(HELD_RX, "", text, flags=re.I)
    t = re.sub(r"\s*,\s*(?=[;.]|$)", "", t)
    t = re.sub(r"\s{2,}", " ", t).strip().rstrip(";,")
    return t


def run_qwen(jobs, wdir, card):
    todo = [j for j in jobs if not os.path.exists(j["path"])]
    if not todo:
        return
    import threading
    jp = Path(wdir) / f"jobs_{int(time.time())}_{os.getpid()}_{threading.get_ident() % 100000}.json"   # 2 cards at once
    jp.write_text(json.dumps(todo, indent=1))
    fd = gpu_turn(card)
    card = card_of(fd) or card
    try:
        log(f"qwen: {len(todo)} pictures on card {card}")
        r = subprocess.run([QWEN_PY, "-I", str(HERE / "qwen_image.py"), str(jp), str(wdir)], capture_output=True,
                           text=True, env=hip_env(card), timeout=840)
        if r.returncode:
            sys.stderr.write(r.stderr[-2000:])
    finally:
        fd.close()


HEAD_HD = os.environ.get("BOOKCASTER_HEAD_HD", "1") == "1"


PAINT_VERSION = "clean-rim-1125"      # bump when the texture projection changes: older models are re-painted + re-rigged


RIG_ROOM_GB = 24     # less memory free than this: one paint + rig at a time (11-25: two at once, about 4.5 GB each,
                     # beside the language model on a box with 12 GB free -> the kernel killed the job)
_RIG_TURN = __import__("threading").Lock()


VL_PY = os.path.expanduser("~/tts-ab/.venv-charlora-igpu/bin/python")


_VL = {"p": None}
_VL_LOCK = __import__("threading").Lock()


def igpu_room() -> None:
    """The iGPU's memory for the vision judge: the language model, if it is up, is stopped first (they cannot share
    it; whoever needs the language model next starts it again). Not where a vision server answers (VL_URL, or
    the language model itself as VL_FALLBACK_URL): the judge then asks it and loads nothing here, and the model
    started for a picture job was stopped under it (12-05)."""
    sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None
    import vl_judge
    if any(vl_judge.sees(u) for u in vl_judge.servers()):
        return
    sys.path.insert(0, str(HERE.parent)) if str(HERE.parent) not in sys.path else None
    from tts_reader import animate
    animate.strata_down(log, "the vision judge needs the iGPU's memory")


def vl_close() -> None:
    """Stop the loaded vision judge (its ~17 GB on the iGPU): before the language model takes the iGPU."""
    p = _VL["p"]
    _VL["p"] = None
    if p is not None and p.poll() is None:
        p.stdin.close()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()


def vl_ask(items):
    """tools/vl_judge.py on the iGPU (Qwen3-VL-8B): items [{"id", "image", "ask": {k: question}}] -> {id: answers}.
    One judge stays loaded for the whole job (10-24: a new process per call reloaded the model for every clip the
    take judge looked at and every batch of the seed pick); vl_close() frees it."""
    import select
    import time
    out = {}
    if not items:
        return out
    with _VL_LOCK:
        for attempt in range(2):
            p = _VL["p"]
            if p is None or p.poll() is not None:
                igpu_room()
                ig = subprocess.run([os.path.expanduser("~/bin/hip-index"), "igpu"], capture_output=True,
                                    text=True).stdout.strip()
                env = dict(os.environ, HIP_VISIBLE_DEVICES=ig, HSA_CU_MASK=f"{ig}:0-38")
                p = _VL["p"] = subprocess.Popen([VL_PY, "-I", str(HERE / "vl_judge.py")], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                                env=env, bufsize=1)
            try:
                for x in items:
                    p.stdin.write(json.dumps(x) + "\n")
                p.stdin.flush()
                end = time.time() + 300 + 30 * len(items)
                while len(out) < len(items) and time.time() < end:
                    if not select.select([p.stdout], [], [], 5)[0]:
                        if p.poll() is not None:
                            break
                        continue
                    ln = p.stdout.readline()
                    if not ln:
                        break
                    try:
                        d = json.loads(ln)
                        out[d["id"]] = d.get("answers", {})
                    except Exception:                                # noqa: BLE001
                        pass
            except (BrokenPipeError, OSError):
                pass
            if len(out) == len(items):
                break
            vl_close()                      # died or stuck: a fresh judge for what is left
            items = [x for x in items if x.get("id") not in out]
    return out


def _yes(a):
    return str(a or "").strip().lower().startswith("yes")


HEAD_OK_Q = ("Look at this picture. Answer yes or no: is it a close-up of ONLY a creature's head with at most a short "
             "piece of neck, on a plain light background, with NO wings, NO body, NO sky or smoke clouds behind it?")


def creature_sheet(name, ent, vd, card, style, force=False):
    """A creature's reference sheet with a HEAD-ONLY headshot panel (the sheet generator draws a human headshot
    beside every figure, and a head+wing crop is not a headshot either): the head is located in the figure with
    the vision model, cut out onto a plain background, drawn as two head views (3/4 front + side profile; seeds
    retried until the vision check says: only the head and a little neck, no wings or body, plain background),
    and the two views are stacked in the left panel. Saved as the NEWEST refs/<slug>-<hash>.png."""
    import hashlib
    from PIL import Image
    o = ent["outfits"][""]
    if not o.get("sheet"):
        return None
    d = Path(o["dir"])
    d.mkdir(parents=True, exist_ok=True)
    marker = d / "creature_sheet.json"
    if marker.exists() and not force:
        return json.loads(marker.read_text())["sheet"]
    base_sheet = json.loads(marker.read_text()).get("from") if marker.exists() else o["sheet"]
    base_sheet = base_sheet if base_sheet and Path(base_sheet).exists() else o["sheet"]
    half, cut = step_refs(o)
    look = json.loads((vd / "look.json").read_text())["characters"][name]
    # 1. where is the head in the figure?
    ans = vl_ask([{"id": "box", "image": str(half), "max_new_tokens": 40, "ask": {
        "box": "Give the bounding box of the creature's HEAD only (from the horn tips to the jaw, no neck) as four "
               "integers x0 y0 x1 y1 on a 0-1000 scale of this image. Reply with the four numbers only."}}])
    nums = [int(x) for x in re.findall(r"\d+", str(ans.get("box", {}).get("box", "")))][:4]
    fh = Image.open(half).convert("RGB")
    W_, H_ = fh.size
    if len(nums) == 4 and nums[2] > nums[0] and nums[3] > nums[1]:
        x0, y0, x1, y1 = (nums[0] * W_ // 1000, nums[1] * H_ // 1000, nums[2] * W_ // 1000, nums[3] * H_ // 1000)
    else:                                               # fallback: the top of an upright figure
        x0, y0, x1, y1 = W_ // 3, 0, 2 * W_ // 3, H_ // 4
    # ONLY the head box survives (everything else -> plain grey: a wing beside the head must not leak in)
    from PIL import ImageDraw, ImageFilter
    pad = int(0.08 * max(x1 - x0, y1 - y0))
    mask = Image.new("L", (W_, H_), 0)
    ImageDraw.Draw(mask).rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + int(pad * 2.5)), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(pad // 2 + 1))
    grey = Image.new("RGB", (W_, H_), (128, 128, 128))
    only = Image.composite(fh, grey, mask)
    cx, cy, side = (x0 + x1) // 2, (y0 + y1) // 2 + pad, int(max(x1 - x0, y1 - y0) * 1.35)
    hc = only.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)).resize((1024, 1024))
    hraw = d / "head_crop.png"
    hc.save(hraw)
    head_ref = d / "head_ref.png"
    rembg_rgba(hraw, head_ref, grey=True)                # the head alone on plain grey
    log(f"{name}: head box {nums} -> {head_ref}")
    views = {"q34": "three-quarter front view of the head", "side": "exact SIDE PROFILE of the head, facing left"}
    chosen = {}
    for rnd in range(2):
        jobs = []
        for v, vt in views.items():
            if v in chosen:
                continue
            for k in range(3):
                seed = 11 + 7 * k + 100 * rnd
                j = {"id": f"{o['key']}_head_{v}_s{seed}", "seed": seed, "path": str(d / f"head_{v}_s{seed}.png"),
                     "size": [1024, 1024], "refs": [str(head_ref)],
                     "prompt": (f"A close-up of ONLY the HEAD of {name} ({look}), {vt}: the head fills the picture "
                                f"from the horn tips to the jaw, with only a short stub of neck; the mouth closed, a "
                                f"thin wisp of smoke from the nostrils, the eyes, horns and scales exactly as in image "
                                f"1. NO wings, NO body, NO sky, NO clouds: a plain flat light grey background. "
                                f"{style}No text, no lettering, no signature.")}
                j["init"] = {"image": str(head_ref), "strength": 0.72 if v == "q34" else 0.9}
                jobs.append(j)
        run_qwen(jobs, vd / "stage" / "characters" / "_qwen", card)
        items = [{"id": j["id"], "image": j["path"], "ask": {"ok": HEAD_OK_Q,
                  "side": "Answer yes or no: is the head seen exactly from the side (a profile)?"}}
                 for j in jobs if Path(j["path"]).exists()]
        res = vl_ask(items)
        for j in jobs:
            v = "q34" if "_head_q34_" in j["id"] else "side"
            a = res.get(j["id"], {})
            good = _yes(a.get("ok")) and (v != "side" or _yes(a.get("side")))
            log(f"{name}: {Path(j['path']).name} head-only={a.get('ok')} profile={a.get('side')} -> {good}")
            if good and v not in chosen:
                chosen[v] = j["path"]
        if len(chosen) == len(views):
            break
    if not chosen:
        log(f"{name}: no head drawing passed the head-only check")
        return None
    pw, ph = W_, H_
    sh = Image.open(base_sheet).convert("RGB")
    SW, SH = sh.size
    figp = sh.crop((SW // 2, 0, SW, SH))
    ims = [Image.open(chosen[v]).convert("RGB") for v in ("q34", "side") if v in chosen]
    bgc = tuple(int(c) for c in np.mean([np.asarray(im)[:12, :12].reshape(-1, 3).mean(0) for im in ims], 0))
    panel = Image.new("RGB", (SW // 2, SH), bgc)       # the drawings' own plain background (no card edges)
    cell = SH // len(ims)
    for i, im in enumerate(ims):
        sc_ = min((SW // 2) / im.width, cell / im.height)
        im = im.resize((int(im.width * sc_), int(im.height * sc_)))
        panel.paste(im, ((SW // 2 - im.width) // 2, i * cell + (cell - im.height) // 2))
    canvas = Image.new("RGB", (SW, SH), (232, 231, 228))
    canvas.paste(panel, (0, 0))
    canvas.paste(figp, (SW // 2, 0))
    hsh = hashlib.sha1(canvas.tobytes()).hexdigest()[:8]
    dst = vd / "refs" / f"{ent['slug']}-{hsh}.png"
    canvas.save(dst)
    marker.write_text(json.dumps({"sheet": str(dst), "heads": chosen, "from": base_sheet}))
    log(f"{name}: creature sheet {dst} (head views {list(chosen)})")
    return str(dst)


QA_POSES = ("sword_raised_overhead", "sword_thrust_lunge", "crouching", "kneel_with_sword", "pointing",
            "sitting_chair")      # extremes: shoulders overhead, deep knees, a lunge, kneeling, a reach, seated


# ------------------------------------------------------------------------------------------------ main
# ------------------------------------------------------------------------------------------------ creature build

