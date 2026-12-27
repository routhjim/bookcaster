"""What the shots flow and the 3D engine flow share (tools/shot_flow.py imports this as MF): a chapter's paths and
moments (paths, entries, cover), the wardrobe and looks of a moment's people (_dress, _appearance, _lora), the
places' hero images (heroes_for), the key and clip prompts' common parts, the fight checks, the LTX runner and the
final assembly (assemble, mux).
The name is from the mannequin flow of 10-22 (rigged mannequins staged in Blender as pose / depth control maps),
whose own run was removed on 12-19: the flows are `bookcaster video --flow shots | 3d`.
Resolution: 1152x640 everywhere (the LTX IC-LoRA's half-size control needs multiples of 128).
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POSE_PY = os.path.expanduser("~/tts-ab/.venv-pose/bin/python")
QWEN_PY = os.path.expanduser("~/tts-ab/.venv-qwenimage/bin/python")
W, H = 1152, 640
LAYERS = "bg=set+creature+prop,people=figure,creature=creature"     # creature alone: its region in the key (10-23)


_REG: list = [None]     # the registry of the book last opened here (paths/_reg): _cast_name's looks


def _reg(book: Path):
    """The book's registry (tools/registry.py, cached until look.json changes): the one owner of who and where."""
    sys.path.insert(0, str(HERE))
    import registry as RG
    R = RG.at(book) or RG.Book(book)
    _REG[0] = R
    return R


def paths(book: Path, stem: str):
    vd = book / "work" / "video" / stem
    try:
        _reg(book)
    except (OSError, ValueError):
        pass
    return vd, vd / "flow3d" / "stage", vd / "mannequin"


def style_of(book: Path, stem: str | None = None) -> str:
    """The book's one art style (registry.style: art_style.txt > the chapter's chosen style.txt > photographic;
    10-27: the keys read art_style.txt only, '' for a book without one, while its sheets and LoRAs were pen-and-ink)."""
    return _reg(book).style(stem)


def direct(book: Path, stem: str, ids: list, log=print) -> None:
    """The DIRECTOR (the language model, plan_review.direct): every scene of the stretch whose moments are not yet
    directed gets its acts (both hands of everyone handling anything; strike, block, operate...) and its beats (the
    mechanics of the action, in order), from the story and the book's director's notes. Staging compiles the acts;
    the clip prompts follow the beats. The language model is stopped after (staging needs the RAM)."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    import plan_review as PRV
    animate.igpu("strata", log)
    try:
        rep = PRV.direct(book, stem, ids, log)
    finally:
        subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
    if rep.get("undirected"):
        log(f"!!! direction: {len(rep['undirected'])} hand(s) left undirected: {rep['undirected'][:6]}")


STAGE_WORKERS = int(os.environ.get("MANNEQUIN_STAGE_WORKERS", "6"))
MAPS_VERSION = "2"                          # 2 (10-23): face points only where the face turns to the camera
CLOSE_FRAC = 0.12                           # people covering this share of the frame = a close framing (keys)
COVER_MIN_S = 4.0                           # a narrated stretch this long with no moment gets its own moments


def cover(book: Path, stem: str, t0: float, t1: float, log=print) -> list:
    """Moments for every narrated stretch of [t0, t1) that has none (10-23: the opening's 29 s held one frame - the
    shot planner gives a picture without people ONE moving shot and lets "its still pan for the rest", and this flow
    has no stills - and nobody showed the knights riding out or burned). One action moment per 5 s of the stretch,
    their keyframes planned by bookcaster's keyframe planner from the narration under them (events it only implies
    included), added as the scene layer's extra moments so staging, the director and the keys treat them as any
    other. -> the new moment ids."""
    import math
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate, video
    from tts_reader import bookcaster as BC
    vd, _, _ = paths(book, stem)
    f = next(x for x in BC.chapter_files(book) if x.stem == stem)
    text = BC._chapter_text(f)
    tl = json.loads((book / "work" / f"{stem}.timeline.json").read_text())
    total = video.audio_seconds(book / "work" / "final" / f"{stem}.mp3")
    plan = json.loads((vd / "plan.json").read_text())
    xp = vd / "stage" / "extra_moments.json"
    extra = json.loads(xp.read_text()) if xp.exists() else []
    moments = sorted(json.loads((vd / "anim" / "manifest.json").read_text()) + extra, key=lambda m: m["t"])
    have = {m["id"] for m in moments}
    edges = [(0.0, 0.0)] + [(float(m["t"]), float(m["t"]) + float(m["dur"])) for m in moments] + [(total, total)]
    holes, end = [], 0.0
    for a_, b_ in edges:
        if a_ - end >= COVER_MIN_S and a_ > t0 and end < t1:
            holes.append((max(end, t0), min(a_, t1)))
        end = max(end, b_)
    pics = video.timed(plan, text, tl, total)
    new = []
    for a_, b_ in holes:
        n = max(1, round((b_ - a_) / animate.ACTION_S))
        d = (b_ - a_) / n
        for k in range(n):
            t = round(a_ + k * d, 2)
            mid = f"action-{int(round(t * 10)):06d}"
            p = animate.picture_at(pics, t) or (pics[0] if pics else None)
            if mid in have or p is None:
                continue
            new.append({"id": mid, "kind": "action", "t": t, "dur": round(d, 2), "pic": p["id"], "extra": True})
    if not new:
        return []
    log(f"cover: {len(new)} moment(s) for {len(holes)} stretch(es) without one: "
        + ", ".join(f"{a_:.0f}-{b_:.0f}s" for a_, b_ in holes))
    animate.igpu("strata", log)
    starts = video.paragraph_times(video.paragraphs(text), tl)
    kf_new = animate.plan_keyframes(new, pics, tl, total, plan, style_of(book, stem),
                                    BC.LLM_URL, BC.LLM_MODEL, log, starts)
    for fr in kf_new["frames"]:             # a stretch of its own: every one a new picture
        fr["mode"] = "key"
    animate.apply_wardrobe(kf_new, plan, starts)
    kp = vd / "anim" / "keyframes.json"
    kf = _keyframes(vd)                     # (10-29: a pace change deletes anim/ - the moments kept, this file not)
    kf["frames"] = sorted([x for x in kf["frames"] if x.get("shot") not in {m["id"] for m in new}] + kf_new["frames"],
                          key=lambda x: animate._shot_t(x.get("shot", "")))
    kf.setdefault("props", {}).update({k: v for k, v in (kf_new.get("props") or {}).items() if k not in kf["props"]})
    kp.write_text(json.dumps(kf, indent=1, ensure_ascii=False))
    xp.parent.mkdir(parents=True, exist_ok=True)
    xp.write_text(json.dumps(extra + new, indent=1))
    import flow3d as F
    F.scene_frames(book, f, vd, moments + new, log)          # each new moment into its scene (place, who is there)
    return [m["id"] for m in new]


def _keyframes(vd: Path) -> dict:
    """The planner's anim/keyframes.json, or an empty one when it is gone (a pace change deletes anim/)."""
    kp = vd / "anim" / "keyframes.json"
    try:
        kf = json.loads(kp.read_text())
    except (OSError, ValueError):
        kf = {}
    kf.setdefault("frames", [])
    kf.setdefault("props", {})
    return kf


def _frame(book: Path, stem: str, mid: str) -> dict:
    vd, _, _ = paths(book, stem)
    kf = _keyframes(vd)
    return next((f for f in kf["frames"] if f.get("shot") == mid), {})


def _who(book: Path, stem: str, mid: str) -> list:
    vd, sd, _ = paths(book, stem)
    for p in (vd / "stage" / "shots" / f"{mid}.json", sd / mid / "shot_talk.json"):
        if p.exists():
            return [f["who"] for f in json.loads(p.read_text()).get("figures", [])]
    return []


def _view(md: Path, mid: str, who: str):
    """How the staged camera sees `who` at frame 0 -> (words, lora weight factor): "seen from behind, facing
    Vorgrath" etc. (10-23: an over-the-shoulder from behind Edric was drawn with him facing the viewer - the skeleton
    hardly says front from back, and his LoRA learned his face from front views - so the words say it and the LoRA
    is lighter when his face is away)."""
    import numpy as np
    jp, sj = md / mid / "motion" / f"joints_{who}.npz", md / mid / "maps" / "scene.json"
    if not (jp.exists() and sj.exists()):
        return "", 1.0
    try:
        z = np.load(jp)
        names = [str(n) for n in z["names"]]
        P = z["pos"][0]
        hip = P[names.index("l_hip")] - P[names.index("r_hip")]
        fwd = np.array([hip[1], -hip[0]])                          # left hip to the left: forward (the toes' way)
        cam = json.loads(sj.read_text())["frames"][0]["camera"]
        to = np.asarray(cam["pos"][:2], float) - P[names.index("pelvis")][:2]
        right = np.asarray(cam["R"], float)[:2, 0]
    except (OSError, ValueError, KeyError, IndexError):
        return "", 1.0
    c = float(np.dot(fwd, to) / (np.linalg.norm(fwd) * np.linalg.norm(to) + 1e-9))
    ang = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
    face = ""
    try:
        f = next((g for g in json.loads((md / mid / "motion" / "shot.json").read_text())["figures"] if g["who"] == who), {})
        face = f" facing {f['facing']}" if isinstance(f.get("facing"), str) else ""
    except (OSError, ValueError, KeyError, StopIteration):
        pass
    if ang < 55:
        return (f"facing the viewer{face.replace(' facing', ', toward') if face else ''}", 1.0)
    if ang > 125:
        return (f"seen from behind, back to the viewer{face and ','}{face}", 0.6)
    side = "right" if float(np.dot(fwd, right)) > 0 else "left"
    return (f"seen in profile, facing screen {side}{face and ','}{face}", 0.8)


def _guide(md: Path, mid: str):
    """The control video that steers a moment's clip, or None (prompt + key only): a staged action that LANDS -
    a hammer landing (impacts) or a contact of a blow, block or claw on a figure (10-23: the fight's block, tail
    sweep and thrust went prompt-only and never connected). The skeleton video carries only the people, so a shot
    with a creature is steered by the DEPTH video (both bodies; the union IC-LoRA reads either)."""
    maps = md / mid / "maps"
    pose, depth = maps / "pose.mp4", maps / "depth.mp4"
    try:
        sh = json.loads((md / mid / "motion" / "shot.json").read_text())
    except (OSError, ValueError):
        sh = {}
    figs = {f["who"]: f for f in sh.get("figures") or []}
    creature = any(f.get("kind") == "creature" for f in figs.values())
    import interaction as IA
    beats = []
    try:                                    # the director's beats: a blow, block or sweep that LANDS on someone
        kf = json.loads((md.parent / "anim" / "keyframes.json").read_text())
        beats = next((f.get("beats") or [] for f in kf["frames"] if f.get("shot") == mid), [])
    except (OSError, ValueError, KeyError):
        pass
    lands = bool(impacts(maps / "anchors.json")) or any(
        str(c.get("to", "")).split(":")[0] in figs or c.get("kind") in ("block", "strike")
        for c in sh.get("contacts") or []) or (len(figs) > 1 and any(IA.RESULT.search(str(b_)) for b_ in beats))
    if not lands:
        return None
    if creature and depth.exists():
        return depth
    return pose if pose.exists() else None


GUIDE = "depth"                             # how a landing action's staging steers its clip (run(guide=...))
GUIDE_ATTN = {"depth": 0.35, "full": 1.0}   # the depth video's attention strength
PIN_S = 0.9                                 # a pin key's strength at its frame


# FIGHTS (10-23, the user watched every route side by side): a moment with a creature is drawn from an OPENING
# layout key (both whole, apart, facing) and the director's one action sentence on the two-stage LTX (dev + CFG/STG +
# a negative prompt), with no staging guide. The staged guide, the pins and the depth video fused the bodies and lost
# the action; the fast model melted the dragon's head at the contact; "magic"/"enchanted" words and an unsourced
# "fire breathing" put the fire in the knight's hands.
FIGHT_RULES = """You direct one shot of a fight in a video made from a book. The shot lasts about {sec:.0f} seconds. A video
model starts from ONE painted picture of the shot's opening and animates it from your ACTION words alone, with no other
guide, so the action must be complete and unambiguous.

The narration over this shot: {text}
The director's beats for this moment: {beats}
Who is in the shot: {people}
The place: {place}
The previous fight shot's action: {prev}

Write:
- "left" and "right": exactly one of these names each - {names} - for who is on the left and who is on the right of
  the opening picture (only one in the shot: that name in "left", "right" empty). Names go ONLY here.
- "framing": "wide" or "medium" ("wide" when a whole body or a long limb acts).
- "layout": one sentence for the OPENING picture only: where each one is, which way each faces, how far apart they are,
  what each holds, and each body's posture: a fighter is in a READY fighting stance (weight forward, weapon raised
  toward the opponent, leaning in), never standing at rest with arms down; a four-legged creature crouches, stands or
  lies on all four legs; anyone knocked down but alive is on the ground propped on an elbow, eyes open, still holding
  the weapon; anyone dead lies flat on the ground, eyes closed, motionless. Every body part the action will use is in
  the picture (every limb or part that will strike, sweep or be struck). Both bodies whole and clearly
  apart, no contact yet, nothing in mid-action.
- "action": what happens in the shot, in order, in plain physical verbs, each action played through to its result
  (each blow lands, each effect reaches what it hits) - the narration's result happens in THIS shot when the narration
  says it: what it says is done is done in full, not only aimed or begun. Every effect names its source and where it
  comes out of; say what each person's hands hold, and only that; call each one by a plain description (their kind,
  age and what they wear, as their look gives it), never by name; no magic words (magic, enchanted, spell, glowing)
  and no camera directions. At most 70 words.
{fix}Reply with JSON only: {{"left": "...", "right": "...", "framing": "...", "layout": "...", "action": "..."}}"""
FIGHT_NEG = (", deformed anatomy, melting, morphing, bloated swollen body, egg-shaped head, distorted creature, extra "
             "limbs, fused bodies, fire from hands, magic spell, energy blast, glowing hands, explosion from a sword")
MAGIC = re.compile(r"\b(magic\w*|enchant\w*|spell\w*|sorcer\w*|glow\w*)\b", re.I)
EFFECT = re.compile(r"\b(fire|flames?|smoke|sparks?|lightning|embers?)\b", re.I)
LEFT_BOX, RIGHT_BOX = [0.02, 0.1, 0.5, 1.0], [0.42, 0.0, 1.0, 1.0]


MALE = re.compile(r"\b(man|boy|youth|lad|gentleman)\b", re.I)
FEMALE = re.compile(r"\b(woman|girl|lady)\b", re.I)


def _cast_name(v, cast: list, crs: list, R=None):
    """The director's left/right (or a speaker, a listener) as a cast name, or None (never a guess). Any spelling of a
    cast member's name (the registry: Dr./Doctor, a unique surname, a voice label), or the full name inside a longer
    phrase; else a DESCRIPTION that fits exactly one cast member's look (10-23: it wrote "the young man" there too, all
    three tries): the creature kind their look names ("the dragon"), or a man / a woman. 10-27: substring matching and
    story words (knight, princess, smith, king) gave "a woman" to the first person of the cast, whoever it was."""
    v = str(v or "").strip()
    if not v or v.lower() in ("none", "null", "empty"):
        return None
    R = R or _REG[0]
    cast = list(cast or [])
    if v in cast:
        return v
    if R is not None and (k := R.key_in(v, cast)) is not None:
        return k
    sys.path.insert(0, str(HERE))
    import registry as RG
    vw = {x.lower() for x in RG._words(v)}       # "Holmes", "Miss Stoner": the one cast member with those words
    for k in ([w for w in cast if RG.person_key(w) == RG.person_key(v)],
              [w for w in cast if vw and vw <= {x.lower() for x in RG._words(w)}],
              [w for w in cast if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", v, re.I)]):
        if len(k) == 1:
            return k[0]
        if k:
            return None
    if R is None:
        return None
    from tts_reader import video
    lk = {w: R.look(w) for w in cast}
    kinds = video.creature_kinds(lk)
    named = [w for w, kd in kinds.items() if re.search(rf"\b{kd}s?\b", v, re.I)]
    if named:
        return named[0] if len(named) == 1 else None
    head = {w: " ".join(re.findall(r"[a-z]+", (d or "").lower())[:6]) for w, d in lk.items() if w not in kinds}
    for rx in (MALE, FEMALE):
        if rx.search(v):
            fit = [w for w, h in head.items() if rx.search(h)]
            return fit[0] if len(fit) == 1 else None
    return None


DOWN = re.compile(r"\b(lies|lying|lie|sprawled|collapsed|knocked (down|flat)|propped on|on his back|on her back)\b", re.I)


def _fight_prompt(book: Path, stem: str, mid: str, lay: dict) -> str:
    """The opening key's words: the layout, both looks (wardrobe in force), the place, period and style."""
    vd, _, _ = paths(book, stem)
    RG = _reg(book)
    style = style_of(book, stem)
    L, Rt = lay["left"], lay["right"]
    dress = _dress(book, stem, mid, [L, Rt])

    _, _, md = paths(book, stem)
    crs = _creatures(md, mid)

    def one(w, side, other):
        lk = _look(book, w)
        if w in dress:
            lk = re.split(r",?\s*\bwearing\b", lk)[0] + ", wearing " + dress[w]
        # (10-23: "seen in profile, not facing the viewer" was ignored and no checker can tell the difference; the good
        # fight key had Edric in a fighting stance, sword raised toward the dragon, and LTX turned him in the action)
        # (10-23: a layout with the knight knocked flat + this stance = TWO Edrics, one lying, one standing)
        turn = (f"in a fighting stance, weapon raised toward {other}, leaning in" if w not in crs and not
                DOWN.search(lay.get("layout") or "") else f"facing {other}") if other else ""
        return (f"{_lora(book, w)[1] or ''} {w}, {'on the ' + side + ', ' if other else ''}whole body visible"
                f"{', ' + turn if turn else ''}: {lk}").strip()
    place = RG.place(_place_of(book, stem, mid) or "") or ""
    who_ = f"{one(L, 'left', Rt)}. {one(Rt, 'right', L)}. Both bodies whole and clearly apart." if Rt else f"{one(L, '', None)}."
    return (f"{str(lay.get('framing') or 'wide').capitalize()} shot{' in ' + place if place else ''}. {lay['layout']} "
            f"{who_} {period_line(book)} {style} "
            f"No text.").replace("..", ".").replace("  ", " ")


def fight_clip_ok(mp4: Path, people: int | None = None) -> list:
    """The clip's faults from frames across it (the vision judge): a melted/swollen/merged body, and with `people`
    more people than the shot has (10-27: a second Watson grew in the bed; the "fire from hands" question was the
    forge's alone and is gone, user: "these checks seem to be too context specific").
    The head count is held against the clip's own first frame, its opening picture, as well: nobody is in a clip who
    is not in its opening picture. So a place with a crowd, or a shot of no one, is counted too (12-27: in a room
    whose shots have a crowd behind them no count was made, and men walked into three of them from the side), and a
    lone man whose shadow on the wall is counted a second person from the first frame on is not taken again four
    times for it."""
    import characters as CH
    items = []
    try:                                    # a short clip (a ~2.5 s quiet shot) is sampled at 30% and 75% of it, not
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(mp4)], capture_output=True, text=True).stdout.strip())   # once at 1.5 s (10-26)
    except ValueError:
        dur = 5.0
    # 10-30: with a head count, 4 points to the clip's end (a second Helen walked through between 2.3 s and the end)
    pts = (tuple(round(dur * f, 1) for f in (0.2, 0.45, 0.7, 0.95)) if people else
           (1.5, 3.0, 4.5) if dur >= 3.2 else (round(dur * 0.3, 1), round(dur * 0.75, 1)))
    for t in (0.0,) + pts:
        png = mp4.with_name(f"{mp4.stem}_chk{int(t * 10)}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(mp4), "-frames:v", "1", str(png)])
        if png.exists():
            ask = {"whole": "Answer yes or no: is every person and creature in this picture whole and natural, with a "
                            "normal head and body, each person with two arms and two hands (no extra limbs or hands; "
                            "nothing melted, swollen, merged or deformed)?"}
            ask["count"] = "How many people are in this picture? Answer with a number."
            if t == 0.0:
                ask = {"count": ask["count"]}       # (the opening picture is the key: only who is in it is asked)
            items.append({"id": f"{t}", "image": str(png), "ask": ask})
    ans = CH.vl_ask(items) if items else {}
    most = clip_people_most(people, (ans.get("0.0") or {}).get("count"))
    bad = []
    for it in items:
        if it["id"] == "0.0":
            continue
        a_ = ans.get(it["id"]) or {}
        if not CH._yes(a_.get("whole")):
            bad.append(f"deformed body at {it['id']} s")
        m_ = re.search(r"\d+", str(a_.get("count") or ""))
        if most is not None and m_ and int(m_.group()) > most:
            bad.append(f"{m_.group()} people, not {most}, at {it['id']} s")
    return bad


MANY_FROM = 4            # an opening picture with this many people or more is counted to within one


def clip_people_most(people: int | None, first) -> int | None:
    """The most people a clip may show: those the shot lists or, where its opening picture is counted to hold more
    (a crowd behind them, a shadow read as a person), those it holds; a picture of many is counted to within one.
    None: neither is known, nothing is held."""
    m_ = re.search(r"\d+", str(first or ""))
    seen = int(m_.group()) if m_ else None
    if seen is None:
        return people or None
    if seen >= MANY_FROM and seen > (people or 0):
        seen += 1
    return max(people or 0, seen)


def new_thing_faults(mp4: Path) -> list:
    """A clip in which nobody takes anything up (a talk clip): a thing in someone's hands or arms at its end that its
    start does not have (the vision judge, the first frame beside one near the end). 12-18: a singer with empty hands
    in the key held a coil of rope by the end of the clip, and no check said so."""
    import characters as CH
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(mp4)], capture_output=True, text=True).stdout.strip())
    except ValueError:
        return []
    pair = []
    for tag, t in (("a", 0.0), ("z", round(dur * 0.95, 2))):
        png = mp4.with_name(f"{mp4.stem}_new{tag}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(mp4), "-frames:v", "1", str(png)])
        if not png.exists():
            return []
        pair.append(str(png))
    ans = CH.vl_ask([{"id": "new", "images": pair, "ask": {"new": NEW_THING_ASK}}]).get("new") or {}
    return ["a thing in the hands at the end that the start does not have"] if CH._yes(ans.get("new")) else []


NEW_THING_ASK = ("The first picture is the start of a film clip and the second is its end. Answer yes or no: in the "
                 "second picture, does anyone hold or carry a thing that they do not have in the first picture?")


def pins(md: Path, mid: str) -> list:
    """[(frame, pin key)] drawn for a moment (pin_<frame>.png)."""
    return sorted(((int(k.stem.split("_")[1]), k) for k in (md / mid).glob("pin_*.png") if len(k.stem.split("_")) == 2),
                  key=lambda x: x[0])


def _overlap_factor(shot: list, who: str) -> float:
    """0.65 when `who`'s region is mostly inside another's (10-23: Edric's and the dragon's boxes overlapped at 5:26
    and the two LoRAs fused them into one armoured creature), else 1."""
    me = next((b for w, b in shot if w == who), None)
    if not me:
        return 1.0
    area = max((me[2] - me[0]) * (me[3] - me[1]), 1e-6)
    for w, b in shot:
        if w == who or not b:
            continue
        ix = max(0.0, min(me[2], b[2]) - max(me[0], b[0])) * max(0.0, min(me[3], b[3]) - max(me[1], b[1]))
        if ix / min(area, max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)) > 0.5:
            return 0.65
    return 1.0


def _creatures(md: Path, mid: str) -> list:
    """The shot's creatures (kind creature in its shot file)."""
    for p in (md.parent / "stage" / "shots" / f"{mid}.json", md.parent / "flow3d" / "stage" / mid / "shot_talk.json"):
        if p.exists():
            return [f["who"] for f in json.loads(p.read_text()).get("figures", []) if f.get("kind") == "creature"]
    return []


def _in_shot(md: Path, mid: str, fi: int = 0) -> list:
    """[(who, box)] for the people the staged camera actually frames (frame 0 of anchors.json), box = their 0-1 region
    when two or more share the picture, else None. 10-22: the talk shots frame ONE speaker while the shot lists both,
    and the listener's LoRA and look went onto the speaker. Regions: the people-depth mask split into vertical bands
    at the midpoints between the figures' hands, each band's mask bbox padded 6 %."""
    import numpy as np
    a = md / mid / "maps" / "anchors.json"
    if not a.exists():
        return []
    fr_ = json.loads(a.read_text())["frames"]
    figs = fr_[min(fi, len(fr_) - 1)]["figures"]
    # the creature from its own depth layer (10-23: the keys left Vorgrath out - no name, look or LoRA - and he
    # showed up only when the moment's words happened to name him)
    cp = md / mid / "maps" / "frames" / f"depth_{fi:04d}_creature.npy"
    cm = np.load(cp) < 1e9 if cp.exists() else None
    cr = [w for w in _creatures(md, mid)] if cm is not None and cm.mean() > 0.005 else []

    def box(m):
        ys, xs_ = np.nonzero(m)
        bx = [xs_.min() / W, ys.min() / H, xs_.max() / W, ys.max() / H]
        return [round(float(v), 3) for v in (max(0.0, bx[0] - .06), max(0.0, bx[1] - .06), min(1.0, bx[2] + .06),
                                             min(1.0, bx[3] + .06))]
    if cr:
        dp = md / mid / "maps" / "frames" / f"depth_{fi:04d}_people.npy"
        pm = np.load(dp) < 1e9 if dp.exists() else None
        if len(figs) == 1 and pm is not None and pm.any():
            return [(figs[0]["who"], box(pm))] + [(w, box(cm)) for w in cr]
        if not figs:
            return [(w, None) for w in cr]
    if len(figs) < 2:
        return [(f["who"], None) for f in figs]
    def hx(f):                              # a hand off-screen is None (10-23 overnight: action-000744)
        hs = [h[0] for h in (f.get("hands") or {}).values() if h]
        return float(np.mean(hs)) if hs else W / 2
    xs = [hx(f) for f in figs]
    order = sorted(range(len(figs)), key=lambda i: xs[i])
    cuts = [0.0] + [(xs[order[k]] + xs[order[k + 1]]) / 2 for k in range(len(order) - 1)] + [float(W)]
    dp = md / mid / "maps" / "frames" / f"depth_{fi:04d}_people.npy"
    mask = np.load(dp) < 1e9 if dp.exists() else np.ones((H, W), bool)
    out = {}
    for k, i in enumerate(order):
        x0, x1 = int(cuts[k]), int(cuts[k + 1])
        ys, xs_ = np.nonzero(mask[:, x0:x1])
        if len(ys):
            bx = [(x0 + xs_.min()) / W, ys.min() / H, (x0 + xs_.max()) / W, ys.max() / H]
        else:
            bx = [x0 / W, 0.0, x1 / W, 1.0]
        bx = [max(0.0, bx[0] - .06), max(0.0, bx[1] - .06), min(1.0, bx[2] + .06), min(1.0, bx[3] + .06)]
        out[i] = (figs[i]["who"], [round(float(v), 3) for v in bx])
    return [out[i] for i in range(len(figs))] + [(w, box(cm)) for w in cr]


def _lora(book: Path, who: str):
    """(LoRA path, trigger) of the person under any spelling (registry.lora), or (None, None)."""
    lo, trig, _ = _reg(book).lora(who)
    return lo, trig


_SAID: set = set()


def _say_once(msg: str, log=print) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        log(msg)


def _look(book: Path, who: str, log=print) -> str:
    """The person's one look (registry.look), said LOUDLY once when there is none (10-27: looks.get(w, '') drew
    every other spelling of a person from no words at all)."""
    lk = _reg(book).look(who)
    if not lk and who:
        _say_once(f"!!! no look for {who!r} in look.json: drawn from the shot's words alone", log)
    return lk


def period_line(book: Path, what: str = "every object, tool and garment") -> str:
    """The drawing prompts' period sentence from <book>/period.txt (10-26: "early medieval Northern Europe, around
    1000 AD" was hardcoded from the knight book, so Acts (Roman Judea, around 30 AD) was drawn as medieval)."""
    f = Path(book) / "period.txt"
    per = f.read_text().strip().rstrip(".") if f.exists() else ""
    if not per:                                # (10-27: a missing period was silent: modern objects in every key)
        _say_once(f"!!! no period for {Path(book).name} ({f} missing): prompts carry no time period "
                  f"(`bookcaster period` sets it)")
    return f"Set in {per}: {what} as it was then, nothing from a later time." if per else ""


def _place_of(book: Path, stem: str, mid: str) -> str:
    """The moment's place: its own, else the scene it sits in (a talk moment has none of its own)."""
    vd, _, _ = paths(book, stem)
    here = ""
    for e in sorted(json.loads((vd / "flow3d" / "plan.json").read_text())["entries"], key=lambda e: e["t"]):
        here = e.get("where") or here
        if e["id"] == mid:
            return here
    return here


def _prompt(book: Path, stem: str, mid: str, who: list, setting_line: bool = False) -> str:
    """The keyframe's words: the moment's own prompt (framing, action, light), each person's look, the period and the
    book's art style. Never a description of the render (there is none to describe)."""
    vd, _, _ = paths(book, stem)
    f = _frame(book, stem, mid)
    style = style_of(book, stem)
    base = f.get("prompt") or (f"Medium close-up of {who[0]} speaking." if who else "")
    import re
    dress = _dress(book, stem, mid, who)
    # the outfit in force at the moment replaces the look's own clothes (10-23: Edric fought the dragon in his
    # leather jerkin - the keys used the base look and never the wardrobe's star-iron armor)
    _, _, md_ = paths(book, stem)
    view = {w: _view(md_, mid, w)[0] for w in who}
    # a fallen / slain figure is drawn so (10-23: the dragon, dead at 6:11, stood alive beside Edric at 6:16)
    down = re.compile(r"\b(lies|lying) (dead|still|motionless|unmoving|flat)\b|\bunmoving\b|\blifeless\b|\bdead\b|"
                      r"\bcollapses?\b|\bslumps?\b", re.I)
    for w in who:
        if any(str(b_).lower().startswith(w.lower() + ":") and down.search(str(b_)) for b_ in f.get("beats") or []):
            view[w] = ", ".join(x for x in (view.get(w), "lying collapsed and motionless on the ground") if x)
    looks = {w: _appearance(_look(book, w)) for w in who}
    people = " ".join(f"{_lora(book, w)[1] or ''} {w}{', ' + view[w] if view.get(w) else ''}: "
                      f"{re.split(r',?\s*\bwearing\b', looks.get(w, ''))[0] + ', wearing ' + dress[w] if w in dress else looks.get(w, '')}.".strip()
                      for w in who).replace("..", ".")
    place = _reg(book).place(_place_of(book, stem, mid) or f.get("where") or "") or ""
    # the SETTING always: a talk moment's words were only "Medium close-up of Hulda speaking." and 7 of 8 such keys
    # came out as white-background character sheets in every seed (10-23 overnight)
    setting = "" if not setting_line else (f" The scene takes place in {place}, which fills the whole picture behind them to its edges: a "
               f"single painted scene, never a character sheet, never a plain or white background.") if place else \
        " A single painted scene filling the picture to its edges, never a plain or white background."
    # (only on the retry of a moment whose seeds were all sheets: the first draw keeps its cached keys)
    return (f"{base}{setting} {people} {period_line(book)} {style} No text.").replace("  ", " ")


POSTURE = re.compile(r"\b(stand(s|ing)?|sit(s|ting)?|seated|kneel\w*|lying|lies|stance|posture|stooped|upright|"
                     r"wings? (folded|spread|open)|tail (extended|curled|raised)|on (four|two|all) (legs|fours))\b", re.I)


def _appearance(desc: str) -> str:
    """A look without its posture clauses (10-23: "Vorgrath: ... standing on four legs, tail extended, wings folded"
    in every key overrode "lying collapsed" - the slain dragon was drawn standing): what they look like, not how
    they stand; the shot says that."""
    parts = [x.strip() for x in re.split(r",", (desc or "").rstrip("."))]
    # ... and a stance clause's body part stays (11-01: "wings folded" dropped whole: every Vorgrath key since 10-23
    # was a wingless lizard, and his LoRA at 0.5 could not add what the words left out)
    keep = [x if not POSTURE.search(x) else "great wings" if re.search(r"\bwings?\b", x, re.I)
            else "a long tail" if re.search(r"\btail\b", x, re.I) else "" for x in parts if x]
    keep = [x for x in keep if x]
    # ... but the BODY PLAN stays (10-23: with "on four legs" stripped, the fight keys drew the dragon upright on two
    # legs like a man): four-legged is what it is, not how it stands
    legs = re.search(r"\bon (four|all four|4) legs\b|\bon all fours\b", desc or "", re.I)
    if legs and keep and "four-legged" not in keep[0]:
        keep[0] = re.sub(r"^(an?|the)\s+", lambda m_: m_.group(0) + "four-legged ", keep[0], count=1) \
            if re.match(r"^(an?|the)\s+", keep[0]) else "four-legged " + keep[0]
    return ", ".join(keep) + "." if keep else desc


def _dress(book: Path, stem: str, mid: str, who: list) -> dict:
    """{who: the dress the plan's wardrobe has them in at this moment} (video.outfit at the moment's paragraph)."""
    from tts_reader import video
    vd, _, _ = paths(book, stem)
    plan = json.loads((vd / "plan.json").read_text())
    if not plan.get("wardrobe"):
        return {}
    e = next((x for x in json.loads((vd / "flow3d" / "plan.json").read_text())["entries"] if x["id"] == mid), None)
    if e is None and re.fullmatch(r"[a-z]+-(?:\d\dm\d\ds-)?\d{6}", mid):    # a director's own moment: its time is in its id (tenths)
        e = {"t": int(mid.rsplit("-", 1)[1]) / 10}
    tl = book / "work" / f"{stem}.timeline.json"
    if e is None or not tl.exists():
        return {}
    paras = video.paragraphs((book / "chapters" / f"{stem}.txt").read_text())
    starts = video.paragraph_times(paras, json.loads(tl.read_text()))
    para = video.para_at(starts, float(e["t"]))
    # an outfit worn from where the story MAKES it is worn once it's done, as characters.outfit_at has it (11-01:
    # Edric forged in his finished star-iron armour - the keys read the wardrobe row unshifted)
    import characters as CH
    plan = CH.made_outfits_shift(plan, paras)
    R = _reg(book)                              # a wardrobe row under any spelling of the person (10-27)
    return {w: d for w in who if (row := video.outfit(plan, w, para, R)) and (d := video.worn_only(row["dress"]))}


def _bg_init(md: Path, mid: str, hero: Path, strength_bg: float) -> dict | None:
    """Start the key from the PLACE's hero image (10-23: with no set behind them - an empty depth map - Hulda's and
    the King's keys came out as white character sheets in every seed, with or without their LoRAs): the people's
    region (staged people mask, grown) drawn fresh, the rest repainted at `strength_bg` so the place stays."""
    import numpy as np
    from PIL import Image, ImageFilter
    if not Path(hero).exists():
        return None
    d = md / mid
    Image.open(hero).convert("RGB").resize((W, H)).save(d / "init_bg.png")
    dp = d / "maps" / "frames" / "depth_0000_people.npy"
    m = (np.load(dp) < 1e9) if dp.exists() else np.zeros((H, W), bool)
    if not m.any():                         # no people mask: the pose map's drawn pixels
        a = np.asarray(Image.open(d / "maps" / "frames" / "p_0000.png").convert("L"))
        m = a > 20
    mk = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(61)).filter(ImageFilter.GaussianBlur(12))
    mk.save(d / "init_mask.png")
    return {"image": str(d / "init_bg.png"), "strength": 1.0, "mask": str(d / "init_mask.png"),
            "strength_bg": strength_bg}


def keys(book: Path, stem: str, ids: list, hero: Path, card: str = "05", seeds=(7, 11), pose_s=0.85, depth_s=0.6,
         end=0.5, log=print, setting_line: bool = False, lora_w: float = 0.9, bg_init: float = 0.0, at: int = 0,
         refs: dict | None = None, fights: dict | None = None) -> dict:
    """One keyframe per moment (best of the seeds kept as key_<seed>.png; key.png = the first, to be judged):
    pose + set-depth control ending at `end` of the steps, the people's LoRAs, the hero image as the only reference.
    at > 0: a PIN key (pin_<at>_<seed>.png) from the staging's frame `at`, refs[mid] (the moment's own key) first."""
    import numpy as np
    vd, sd, md = paths(book, stem)
    jobs = []
    for mid in ids:
        fr = md / mid / "maps" / "frames"
        lay = (fights or {}).get(mid)
        if lay:                             # a fight: the opening layout alone, no pose or depth (FIGHT_RULES)
            for s in seeds:
                jobs.append({"id": f"{mid}_key_{s}", "seed": s, "size": [W, H], "path": str(md / mid / f"key_{s}.png"),
                             "prompt": _fight_prompt(book, stem, mid, lay), "refs": [str(hero)],
                             "loras": [[_lora(book, w)[0], lora_w * 0.7, bx] for w, bx in
                                       (((lay["left"], LEFT_BOX), (lay["right"], RIGHT_BOX)) if lay.get("right")
                                        else ((lay["left"], [0.0, 0.0, 1.0, 1.0]),)) if _lora(book, w)[0]]})
            continue
        if not (fr / f"p_{at:04d}.png").exists():
            log(f"{mid}: not staged" + (f" at frame {at}" if at else ""))
            continue
        try:
            shot = _in_shot(md, mid, at) or [(w, None) for w in _who(book, stem, mid)]
        except Exception as exc:            # noqa: BLE001 - one moment's regions never stop the keys
            log(f"!!! {mid}: people regions failed ({exc}): the shot's cast, whole picture")
            shot = [(w, None) for w in _who(book, stem, mid)]
        who = [w for w, _ in shot]
        loras = [[_lora(book, w)[0], round(lora_w * _view(md, mid, w)[1] * _overlap_factor(shot, w), 2)]
                 + ([bx] if bx else []) for w, bx in shot if _lora(book, w)[0]] \
            if lora_w > 0 else []
        init = _bg_init(md, mid, hero, bg_init) if bg_init > 0 else None
        dimg = fr / f"dbg_{at:04d}.png"
        try:                                # a close framing: the people's depth too, so they're drawn their staged
            pm = np.load(fr / f"depth_{at:04d}_people.npy") < 1e9     # size (10-23: Maren's close-up drawn as a
            if pm.mean() > CLOSE_FRAC or at:    # small figure lying on the rocks - the set-only depth and a head-
                dimg = fr / f"d_{at:04d}.png"   # and-shoulders skeleton never fixed her scale); a pin: both bodies
        except OSError:
            pass
        for s in seeds:
            name = f"pin_{at}_{s}" if at else f"key_{s}"
            jobs.append({"id": f"{mid}_{name}", "seed": s, "size": [W, H], "path": str(md / mid / f"{name}.png"),
                         **({"init": init} if init else {}),
                         "prompt": _prompt(book, stem, mid, who, setting_line),
                         "refs": ([str((refs or {})[mid])] if (refs or {}).get(mid) else []) + [str(hero)],
                         "control": [{"image": str(fr / f"p_{at:04d}.png"), "type": "pose", "scale": pose_s, "end": end}] +
                                    ([{"image": str(dimg), "type": "depth", "scale": depth_s, "end": end}]
                                     if depth_s > 0 else []),
                         "loras": loras})
    def sig_of(j, content=True):            # content: the control maps' and refs' bytes (a re-staged moment keeps
        d = {k: j.get(k) for k in ("prompt", "refs", "control", "loras", "size")}       # the same file paths)
        if j.get("init"):                   # (only when used: the other keys keep their signatures)
            d["init"] = j["init"]
        if content:
            import hashlib
            d["_bytes"] = [hashlib.sha1(Path(x).read_bytes()).hexdigest()[:12] if Path(x).exists() else None
                           for x in [c["image"] for c in j.get("control") or []] + list(j.get("refs") or [])]
        return _h(json.dumps(d, sort_keys=True))
    last = {}                               # keys drawn before .sig files existed: the job files that drew them
    for f in md.glob("keys_*.json"):
        try:
            last.update({j["path"]: sig_of(j, False) for j in json.loads(f.read_text())})
        except (ValueError, KeyError, TypeError):
            pass
    for j in jobs:                          # a key drawn from other words/LoRAs/maps is stale: drawn again
        sig = sig_of(j)
        sp = Path(j["path"]).with_suffix(".sig")
        old = sp.read_text() if sp.exists() else (sig if last.get(j["path"]) == sig_of(j, False) else None)
        if Path(j["path"]).exists() and old != sig:
            Path(j["path"]).unlink()
        sp.write_text(sig)
    if not jobs:
        return {}
    jp = md / f"keys_{card}.json"           # one per card: both cards draw at once (10-22: a shared name lost half)
    jp.write_text(json.dumps(jobs, indent=1))
    hip = subprocess.run([os.path.expanduser("~/bin/hip-index"), card], capture_output=True, text=True).stdout.strip()
    r = subprocess.run(["flock", f"/tmp/gpu-{card}.lock", QWEN_PY, "-I", str(HERE / "qwen_image.py"), str(jp), str(md)],
                       capture_output=True, text=True, env=dict(os.environ, HIP_VISIBLE_DEVICES=hip))
    (md / f"keys_{card}.log").write_text(r.stdout[-8000:] + r.stderr[-8000:])
    out = {j["id"]: Path(j["path"]).exists() for j in jobs}
    if not all(out.values()):
        log(f"!!! keys on card {card}: {sum(out.values())}/{len(out)} drawn, rc {r.returncode} (see keys_{card}.log)")
    return out


def entries(book: Path, stem: str, t0: float, t1: float) -> list:
    """The planned moments whose start is in [t0, t1) (flow3d/plan.json), in time order."""
    vd, _, _ = paths(book, stem)
    P = json.loads((vd / "flow3d" / "plan.json").read_text())
    return sorted((e for e in P["entries"] if t0 <= float(e["t"]) < t1), key=lambda e: e["t"])


def _seed_keys(d: Path) -> list:
    """key_<seed>.png in SEED order (10-22: a name sort put key_11 before key_7)."""
    return sorted(d.glob("key_*.png"), key=lambda k: int(k.stem.split("_")[1]) if k.stem.split("_")[1].isdigit() else 1e9)


def _blank_edges(k: Path, thr: float = 0.25) -> bool:
    """A picture whose border is mostly near-white or flat = a sheet/panel, not a scene (10-22: three forge keys came
    out as white-background character-sheet poses that the text question passed)."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(k).convert("L"), dtype=np.float32) > 215
    b = max(4, a.shape[1] // 40)
    # 10-30: the top edge left out of the mean - a pale overcast sky failed every seed of the Stoke Moran exteriors
    # (27 Speckled Band keys, none a sheet); a sheet still shows white on 3 sides, a side text panel on the others
    sides = [a[:, :b], a[:, -b:], a[-b:]]
    return (float(np.concatenate([s.ravel() for s in sides]).mean()) > thr
            or sum(float(s.mean()) > 0.5 for s in sides + [a[:b]]) >= 3)


MOTION_RULES = """You write the prompt for an image-to-video model. It animates ONE still picture (already drawn,
already in the right style and place) for {sec:.1f} seconds. Write 2 to 4 plain sentences:
- who is in the picture (only: {people}), in a few words each: age, hair, main garment;
- ONE continuous physical action they perform from start to finish within the {sec:.1f} seconds, as body mechanics:
  which hand, which direction, how far, how often (a rhythm if it repeats), what the tool or object does. {source}
- what each hand holds, exactly as staged (given below): say it, never change or drop it;
- the visible physical effect (sparks, coals flaring, metal glowing), if any;
- end with: The camera holds still.
Never: story or feelings, what something means, what happened before, cracks or changes over time, people who are
not in the picture, camera moves, style or period words, text, sitting, kneeling, crouching or bending the knees unless
the moment says the person sits or kneels. Present tense. No quotes.
Two good prompts:
1. A young blacksmith in a brown leather jerkin stands at an iron anvil inside a dim stone forge lit by the fire of
the hearth. He raises a heavy hammer high over his head with his right hand and brings it down hard on the glowing
metal bar on the anvil, sparks bursting from the strike, his left hand steadying the bar. Firelight flickers on the
stone walls. The camera holds still.
2. A young blacksmith in a brown leather jerkin works a large leather bellows beside a stone hearth inside a dim
forge, pushing the long handle down and pulling it up again in a steady rhythm; with each push the coals in the
hearth flare bright orange and sparks rise. Firelight flickers on the stone walls. The camera holds still.

The moment: {moment}
The director's beats (the mechanics of the action, in order; follow them): {beats}
The picture: {picture}
Place: {place}
{hands}{swing}CROSS-CHECK first: compare the director's beats with the staged motion and the staged hands. {follow}
Reply with JSON only: {{"prompt": "...", "conflicts": ["...", ...]}}"""


def _brief(desc: str) -> str:
    """A look in a few words for LTX (the key already shows it): age, hair, the main garment. 10-22: the full look
    ("stooped posture, plain footwear, dark eyes...") buried the talk prompt's one job, the moving mouth."""
    import re
    parts = [x.strip() for x in re.split(r",|;", desc.rstrip(".")) if x.strip()]
    age = next((x for x in parts if re.search(r"\b(man|woman|boy|girl|person|of about)\b", x, re.I)), "")
    hair = next((x for x in parts if re.search(r"\bhair\b", x, re.I)), "")
    wear = next((x for x in parts if re.search(r"\b(wearing|in a|dressed)\b", x, re.I)), "")
    return ", ".join(x for x in (age, hair, wear) if x) or (parts[0] if parts else "")


def _h(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def ltx(book: Path, stem: str, es: list, log=print, redo: dict | None = None, prompts: dict | None = None,
        fights: dict | None = None) -> dict:
    """The clips: TALK = audio-to-video from the key (start 0.8, NO end lock: 10-22, both ends pinned froze Hulda's
    mouth, motion 0.10 vs 1.09); ACTION whose motion is the point (contacts, recipe, a worked prop, a creature) = the
    IC-LoRA with the mannequin's POSE video; other action = the key + the prompt (bookcaster's i2v/talk prompt words)."""
    sys.path.insert(0, str(HERE))
    import flow3d as F
    R, cx = F._ctx(book, stem)
    _, sd, md = paths(book, stem)
    L = md / "ltx"
    (L / "out").mkdir(parents=True, exist_ok=True)
    (L / "emb").mkdir(exist_ok=True)
    (L / "audio").mkdir(exist_ok=True)
    shutil.copy(HERE / "ltx_runner" / "ltx_split.py", L / "ltx_split.py")
    neg = subprocess.run([str(R.LTX_PY), "-c", "import sys; sys.path.insert(0, '/home/jrouth/src/LTX-2/packages/ltx-pipelines/src');"
                          "from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT as N; print(N)"],
                         capture_output=True, text=True).stdout.strip() + R.NEG_EXTRA
    enc_t, enc_a, talk, act, enc_f, fight = [], [], [], [], [], []
    for e in es:
        key = md / e["id"] / "key.png"
        if not key.exists():
            log(f"{e['id']}: no key")
            continue
        for c in (L / "out").glob(f"r_{e['id']}*.mp4"):      # a clip older than its key (or redrawn) is drawn again
            newest = max([key.stat().st_mtime] + [k.stat().st_mtime for _, k in pins(md, e["id"])] * (GUIDE == "pins"))
            if c.stat().st_mtime < newest or e["id"] in (redo or {}):
                c.unlink()
        if e["route"] == "talk":
            pad = L / "audio" / f"{e['id']}_pad.wav"
            n_all = max(s_ + n_ for s_, n_ in e["chunks"])
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", e["wav"], "-ac", "2", "-ar", "48000", "-af",
                            f"apad=whole_dur={n_all / 24:.4f}", str(pad)], check=True)
            p_ = (prompts or {}).get(e["id"]) or R.talk_prompt(cx, e)
            emb = f"t_{e['id']}_{_h(p_)}"
            enc_t += [{"name": emb, "prompt": p_}, {"name": emb + "__neg", "prompt": neg}]
            for k, (st, n) in enumerate(e["chunks"]):
                talk.append({"name": f"r_{e['id']}" if len(e["chunks"]) == 1 else f"r_{e['id']}_c{k}", "emb": emb,
                             "prompt": p_, "width": W, "height": H, "fps": 24, "seed": 42, "frames": n, "audio": str(pad),
                             "audio_start": round(st / 24, 4), "line": e["id"], "speaker": e.get("speaker"),
                             "speech_s": e.get("speech_s"), "chunk": [k, len(e["chunks"]), st, n],
                             "creature": e.get("creature", False),
                             "images": [{"path": str(key), "frame": 0, "strength": (redo or {}).get(e["id"], 0.8)}]})
        elif (fights or {}).get(e["id"]):   # the fight route: the action sentence, two-stage, no guide
            p_ = fights[e["id"]]["action"]
            emb = f"f_{e['id']}_{_h(p_ + FIGHT_NEG)}"
            enc_f += [{"name": emb, "prompt": p_}, {"name": emb + "__neg", "prompt": neg + FIGHT_NEG}]
            fight.append({"name": f"r_{e['id']}", "emb": emb, "prompt": p_, "width": W, "height": H, "fps": 24,
                          "seed": 42 + 1000 * (e["id"] in (redo or {})), "frames": e["frames"], "line": e["id"],
                          "neg_extra": FIGHT_NEG, "route": "fight",
                          "images": [{"path": str(key), "frame": 0, "strength": 1.0}]})
        else:
            p_ = (prompts or {}).get(e["id"]) or R.i2v_prompt(cx, e, True)
            emb = f"a_{e['id']}_{_h(p_)}"
            enc_a.append({"name": emb, "prompt": p_})
            j = {"name": f"r_{e['id']}", "emb": emb, "prompt": p_, "width": W, "height": H, "fps": 24,
                 "seed": 7 + 1000 * (e["id"] in (redo or {})),
                 "frames": e["frames"], "line": e["id"], "images": [{"path": str(key), "frame": 0, "strength": 1.0}]}
            # the staged motion steers only an action that LANDS: a hammer on the work, a blow / block / claw on
            # a figure (10-22: the bellows on the pose video pumped worse than the preview's prompt-only clip)
            g = _guide(md, e["id"])
            pn = pins(md, e["id"]) if GUIDE == "pins" else []
            if g and pn:                    # the staging as drawn keys at the hit and the end, no control video
                j["images"] += [{"path": str(k), "frame": min(f, e["frames"] - 1), "strength": PIN_S} for f, k in pn]
                j["route"] = "pins"
            elif g:
                j["control"] = {"path": str(g), "attn": GUIDE_ATTN.get(GUIDE, 0.35)}
                j["route"] = "ic-" + g.stem
            else:
                j["route"] = "i2v"
            act.append(j)
    for j in talk + act + fight:            # a clip made from other words or another control is drawn again
        rj = L / "out" / f"{j['name']}.json"
        if rj.exists():
            old = json.loads(rj.read_text())
            if old.get("prompt") != j["prompt"] or old.get("control") != j.get("control") or \
                    [(i["path"], i["frame"]) for i in old.get("images") or []][1:] != \
                    [(i["path"], i["frame"]) for i in j["images"]][1:]:
                (L / "out" / f"{j['name']}.mp4").unlink(missing_ok=True)
    for nm, x in (("enc_talk", enc_t), ("enc_act", enc_a), ("talk_jobs", talk), ("act_jobs", act),
                  ("enc_fight", enc_f), ("fight_jobs", fight)):
        (L / f"{nm}.json").write_text(json.dumps(x, indent=1))
    # the 3D flow's pipelined runner (10-22: this flow first ran its own one-clip-at-a-time call): ltx_split_next.py
    # --pp --lanes 2 --pp-shared-a for gen, the per-route split pp_fit fits from this stretch's own timing, the gap
    # runner, the RAM floor and the kernel-log check, all from remake_chapter.ltx_step
    from types import SimpleNamespace
    os.environ["REMAKE_LTX_SPLIT_TALK"] = str(F._pp_split(md, "a2vid", 25))
    os.environ["REMAKE_LTX_SPLIT_ACT"] = str(F._pp_split(md, "ic", 17))
    R.PP = True                             # lanes/stagger/pool/decode-b = R.LTX_PP_ARGS (10-26: one default set)
    for f_ in R.RUNNER_NEXT:
        shutil.copy(HERE / "ltx_runner" / f_, L / f_)
    cxl = SimpleNamespace(OUT=md)

    def step(args, name):
        rc = R.ltx_step(cxl, name, args)
        log(f"ltx {name}: rc {rc}")
        return rc

    def gen(kind, jobs, args):
        """gen holds until every clip exists: each hold stops starting clips after its budget (the card locks are
        shared with other GPU jobs); three holds in a row without a new clip = give up on the rest, logged."""
        left, stuck = None, 0
        while True:
            m = [j["name"] for j in jobs if not (L / "out" / f"{j['name']}.mp4").exists()]
            if not m:
                return
            if left is not None and len(m) >= left:
                stuck += 1
                if stuck >= 3:
                    log(f"!!! ltx {kind}: no progress in 3 holds, {len(m)} clip(s) not made: {m}")
                    return
            else:
                stuck = 0
            left = len(m)
            step(["gen", f"{kind}_jobs.json", *args, "--out", "out", "--budget", str(R.HOLD_BUDGET.get(kind, 650.0))],
                 f"gen_{kind}")
    if enc_t:
        step(["encode", "enc_talk.json", "--dev"], "enc_talk")
    if enc_a:
        step(["encode", "enc_act.json"], "enc_act")
    if talk:
        gen("talk", talk, ["--a2vid", "--fa-amd", "--blaslt"])
        if any(len(e.get("chunks") or []) > 1 for e in es if e["route"] == "talk"):
            subprocess.run([str(R.LTX_PY), str(HERE / "ltx_runner" / "stitch_talk.py"), "talk_jobs.json", "out"],
                           cwd=str(L), capture_output=True)
    if act:
        gen("act", act, ["--ic-lora", str(R.IC_LORA), "--fa-amd", "--blaslt"])
    if fight:                               # two-stage, pipelined (--ti2v ported to the pp runner 10-23)
        step(["encode", "enc_fight.json", "--dev"], "enc_fight")
        os.environ["REMAKE_LTX_SPLIT_ACT"] = str(F._pp_split(md, "ti2v", 24))
        gen("fight", fight, ["--ti2v", "--fa-amd", "--blaslt"])
    return {j["name"]: (L / "out" / f"{j['name']}.mp4").exists() for j in talk + act + fight}


def impacts(anchors: Path, item: str = "hammer", drop: float = 100.0, still: float = 2.0) -> list:
    """The frames where a staged swing LANDS, from the tool's own screen path (anchors.json grips -> work point):
    the first still frame after a fall of more than `drop` px within half a second. 10-22: render.json's "impact"
    is set for every moment (bellows, armour) and a recipe's strike/hold mode does not say whether it swings."""
    if not anchors.exists():
        return []
    ys = []
    for fr in json.loads(anchors.read_text())["frames"]:
        g = [g for f in fr["figures"] for g in f.get("grips", []) if g.get("item") == item and g.get("work")]
        ys.append(g[0]["work"][1] if g else None)
    out = []
    for i in range(1, len(ys) - 2):
        w = ys[i - 1:i + 3]
        if None in w or abs(w[1] - w[0]) < still or max(abs(w[k + 1] - w[k]) for k in (1, 2)) >= still:
            continue
        back = [y for y in ys[max(0, i - 12):i] if y is not None]
        if back and ys[i] - min(back) > drop:
            out.append(i)
    return out


CLANG = ("A heavy blacksmith's hammer strikes hot iron on an anvil: one sharp ringing metallic clang, "
         "a short bright ring after it, close and dry, no music, no voice.")


def clangs(book: Path, stem: str, log=print) -> list:
    """Two clang takes (alternated per hit), drawn once by bookcaster's sound-effect model on the music card."""
    import fcntl
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import sfx as SFX
    _, _, md = paths(book, stem)
    work = md / "sfx"
    work.mkdir(exist_ok=True)
    plan = {"beds": [], "spots": [{"sound": CLANG, "seconds": 1.5} for _ in range(2)]}
    if not all((work / f"spot{n:03d}.wav").exists() for n in range(2)):
        with open(f"/tmp/gpu-{SFX.SFX_GPU_BUS}.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            SFX.generate(plan, work, log)
    return [work / f"spot{n:03d}.wav" for n in range(2) if (work / f"spot{n:03d}.wav").exists()]


def assemble(book: Path, stem: str, es: list, mix: Path, out: Path, log=print) -> Path:
    """The clips in time order, each trimmed to its moment, on the chapter mix from the first moment's start; the
    planned sound effects at their time, plus a clang on every staged hammer landing (impacts())."""
    _, sd, md = paths(book, stem)
    L = md / "ltx"
    segs, t0 = [], float(es[0]["t"])
    # each moment's segment runs to the NEXT moment's start (10-23: the moments leave gaps - 29 s after the opening,
    # 14 in all - and back-to-back segments slid every later shot ahead of its narration)
    span = {e["id"]: (float(es[i + 1]["t"]) - float(e["t"]) if i + 1 < len(es) else float(e["dur"]))
            for i, e in enumerate(es)}
    # whole frames counted from the stretch's start (10-23: each segment cut with -t rounded UP to a frame, and the
    # picture fell 1.0 s behind the voice by the chapter's end)
    edge = [round((float(e["t"]) - t0) * 24) for e in es] + [round((float(es[-1]["t"]) + float(es[-1]["dur"]) - t0) * 24)]
    nf = {e["id"]: max(edge[i + 1] - edge[i], 1) for i, e in enumerate(es)}
    for e in es:
        c = L / "out" / f"r_{e['id']}.mp4"
        sg = L / f"seg_{e['id']}.mp4"
        if not c.exists():                  # its time stays filled (a skipped segment slid every later shot off the
            key = md / e["id"] / "key.png"  # narration): the key held still, else black
            log(f"!!! {e['id']}: no clip: " + ("its key held" if key.exists() else "black"))
            src = ["-loop", "1", "-i", str(key)] if key.exists() else ["-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r=24"]
            subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-frames:v", str(nf[e["id"]]), "-vf",
                            f"scale={W}:{H},format=yuv420p", "-an", "-c:v", "libopenh264", "-b:v", "6M", "-r", "24",
                            str(sg)], check=True)
            segs.append((e, sg))
            continue
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(c), "-vf", "tpad=stop_mode=clone:stop_duration=120",
                        "-frames:v", str(nf[e["id"]]), "-an", "-c:v", "libopenh264", "-b:v", "6M", "-r", "24", str(sg)],
                       check=True)              # a clip shorter than its moment holds its last frame (keeps sync)
        segs.append((e, sg))
    lst = L / "segs.txt"
    lst.write_text("".join(f"file '{sg}'\n" for _, sg in segs))
    vid = L / "video_only.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vid)],
                   check=True)
    dur = sum(nf[e["id"]] for e, _ in segs) / 24
    got = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_packets", "-of", "csv=p=0", str(vid)], capture_output=True, text=True).stdout or 0)
    if got != round(dur * 24):
        log(f"!!! picture is {got} frames, the timeline {round(dur * 24)}: out of sync by {(got - dur * 24) / 24:+.2f} s")
    # a clang on every staged hammer landing (the text plan names few of them): the clip starts at the moment's t
    hits = [(float(e["t"]) + i / 24.0 - t0) for e, _ in segs
            for i in impacts(md / e["id"] / "maps" / "anchors.json") if i / 24.0 < float(e["dur"])]
    return mux(book, stem, vid, t0, dur, mix, out, hits, len(segs), log)


def mux(book: Path, stem: str, vid: Path, t0: float, dur: float, mix: Path, out: Path, hits: list, n: int,
        log=print, planned: bool = True) -> Path:
    """The picture on the chapter mix from t0, the stretch's planned sound effects, a clang at each hit (s from t0)."""
    # sound effects of the stretch: a spot inside a staged strike moves onto its impact frame
    vd, _, _ = paths(book, stem)
    sfx_plan = book / "work" / "sfx" / stem / "jobs.json"
    spots = []
    if planned and sfx_plan.exists():    # (planned=False: the mix has them already - the shots flow, 10-31)
        jobs = json.loads(sfx_plan.read_text())
        plan = json.loads((book / "work" / "sfx" / stem / "plan.json").read_text())
        pl = plan if isinstance(plan, list) else plan.get("spots", [])
        by_prompt = {x.get("prompt"): x for x in jobs if str(x.get("id", "")).startswith("spot")}
        for pp in pl:
            j = by_prompt.get(pp.get("sound"))
            if j is None or "t" not in pp or not Path(j["path"]).exists():
                continue
            t = float(pp["t"])
            if not (t0 <= t < t0 + dur):
                continue
            spots.append((t - t0, j["path"]))
    cl = clangs(book, stem, log) if hits else []
    spots += [(h, str(cl[k % len(cl)])) for k, h in enumerate(hits)] if cl else []
    if hits and not cl:
        log(f"!!! {len(hits)} hammer landing(s) without a clang (the sound-effect model failed)")
    inputs = ["-i", str(vid), "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(mix)]
    fl, labels = [], ["[1:a]"]
    for k, (dt, path) in enumerate(spots):
        inputs += ["-i", path]
        ms = int(max(dt, 0) * 1000)
        fl.append(f"[{k + 2}:a]adelay={ms}|{ms},volume=1.6[s{k}]")
        labels.append(f"[s{k}]")
    graph = ";".join(fl + [f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=first,alimiter=limit=0.89:level=0[a]"])   # clangs on loud lines clipped (10-22)
    # written beside and swapped in whole (10-27: -y rewrote the cut in place, and work/final/<stem>.mp4 is a hard link
    # to it: the chapter's finished video changed - or broke - under every re-run)
    tmp = Path(out).with_name(f".{Path(out).stem}.{os.getpid()}{Path(out).suffix}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(tmp)], check=True)
    os.replace(tmp, out)
    log(f"assembled {n} clips, {len(spots)} sound effect(s) -> {out}")
    return out


NIGHT_WORDS = re.compile(r"\b(night|midnight|evening|dusk|nightfall|after dark|candle-?lit|moonlit|moonlight)\b", re.I)
DAY_WORDS = re.compile(r"\b(morning|noon|midday|afternoon|daylight|sunlight|sunlit|sunny|dawn|daybreak|sunrise)\b", re.I)
NIGHT_INSIDE = "It is night: the windows are black and the only light comes from the place's own candles, lamps or fire."
NIGHT_OUTSIDE = "It is night: the sky is dark."


def place_night(book: Path, where: str) -> bool:
    """True when the first scene the director's breakdowns put at this place opens at night (a scene's "opens" gives
    its time of day). 11-24: a place's picture is drawn from its description, which says no hour, so a room whose
    one scene is an evening gathering was drawn in daylight and every key there copied the bright windows."""
    import registry as RG
    k = RG.place_key(where)
    for bp in sorted((book / "work" / "video").glob("[0-9][0-9]_*/shots/scenes/breakdown.json")):
        try:
            scenes = json.loads(bp.read_text()).get("scenes") or []
        except (OSError, ValueError):
            continue
        for sc in scenes:
            if isinstance(sc, dict) and RG.place_key(sc.get("place")) == k and str(sc.get("opens") or "").strip():
                o = str(sc["opens"])
                return bool(NIGHT_WORDS.search(o)) and not DAY_WORDS.search(o)
    return False


def _hero_state(book: Path, where: str, log=print, must: tuple = ()):
    """A place's hero: its path when it is settled (judged empty, or every seed failed before), else what drawing and
    judging it needs."""
    import re
    vd = book / "work" / "video"
    hd = vd / "heroes"
    hd.mkdir(parents=True, exist_ok=True)
    R = _reg(book)
    # one hero per place and side, under the registry's one name of the place (10-27: "The Beautiful Gate" and
    # "Beautiful Gate" were two heroes); the caller's own spelling stays its key in heroes_for
    sw = re.search(r"\s*\((inside|outside)\)\s*$", where, re.I)
    name = (R.place(where) or where) + (f" ({sw.group(1).lower()})" if sw else "")
    out = hd / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".png")
    raw = R.place_look(where)                   # the place's one description, any spelling (10-27: by base name only)
    if not raw:
        _say_once(f"!!! no description for the place {where!r} in look.json: its hero is drawn from its name", log)
    desc = re.sub(r"^\s*(inside|outside)\s*:\s*", "", raw, flags=re.I)
    style = R.picture_style()                  # the same picture style as the keys drawn on it (10-27)
    # the side the place's own words give first (10-23: "Outside Hulda's Forge" matched "forge" and was drawn as
    # the inside of a forge, twice); else its description's words vote (world.classify_kind; 10-27: not a guess from
    # one book's room words "forge|hall|shed")
    import world as WO
    named = re.search(r"\((inside|outside)\)|^\s*(inside|outside)\b", where, re.I) or \
        re.match(r"\s*(inside|outside)\s*:", raw, re.I)
    sd_ = (next(g for g in named.groups() if g) if named else "").lower()
    if not sd_ and desc:
        sd_ = "inside" if WO.classify_kind(desc, [])[0] == "interior" else ""
    side = "the inside of" if sd_ == "inside" else "a view of"
    # the set builder's recipe (world.set_picture_prompt): the style's TECHNIQUE only, its architecture words out
    # (10-23: "Gothic ... cathedral-like stone" made the Burnt Mountain's "cave entrance" a carved church portal with
    # candles behind every shot of the dragon fight, and a "no doorway, no carving" sentence drew them anyway)
    pic = WO.set_picture_prompt(f"Wide shot of {side} {name}: {desc}", style, "interior" if side.startswith("the inside")
                                else "exterior")
    tail = (f"{period_line(book, 'every building and object')} "
            f"No people. A full-frame picture with no border, no page and no text.")
    # a NEW picture of a place whose scene opens at night is drawn at night; one already drawn stays while its words
    # are these with or without the hour (a redrawn place re-plans and re-renders every shot there)
    night = (NIGHT_INSIDE if side.startswith("the inside") else NIGHT_OUTSIDE) if place_night(book, where) else ""
    plain = f"{pic} {tail}"
    prompt = f"{pic} {night} {tail}" if night else plain
    jp = hd / f"job_{out.stem}.json"
    try:
        was = json.loads(jp.read_text())[0]["prompt"]
        same = was in (plain, f"{pic} {NIGHT_INSIDE} {tail}", f"{pic} {NIGHT_OUTSIDE} {tail}")
        if same and out.exists():
            prompt = was                    # (the job file keeps the words the picture was drawn from)
    except (OSError, ValueError, KeyError, IndexError):
        same = False
    # an EMPTY place (10-23: Outside Hulda's Forge was drawn with figures in the shed and dogs, and every key there
    # copied them - 15 shots failed their people count in all 5 seeds): judged once, redrawn with other seeds
    ok = out.with_suffix(".empty")
    # the scene sheet's fixtures must be in it too (10-24: The Old Forge came out a tavern with no anvil, bellows or
    # hearth, and every key there copied it); the marker records what it was judged for
    # 10-29: a SETTLED hero stays while its own words stay. The fixtures come from the set sheet, asked again from the
    # director's shots, so their wording moved every run ("mantel clock" -> "wooden mantelpiece"); keyed on them, the
    # bedroom was redrawn, its layout re-asked, the director re-planned against it - and the keys were drawn on a
    # newer room than the one he planned in, every run. The fixtures judge a hero's FIRST drawing only
    mk = json.dumps(sorted(must))
    settled = out.exists() and (same or not jp.exists())
    if ok.exists() and must and not settled and (ok.read_text().split("\n", 1) + [""])[1] != mk:
        ok.unlink()                         # judged before the fixtures were asked for: judged again
    tried = out.with_suffix(".tried")         # every seed failed: kept, not drawn again each run
    if out.exists() and same and tried.exists():
        log(f"hero image for {where}: {out} (!!! all seeds failed earlier: people in it or {list(must)} missing)")
        return out
    if out.exists() and (same or not jp.exists()) and ok.exists():
        return out
    q = {"people": "Answer yes or no: are there any people, figures or animals in this picture?"}
    q.update({f"has{i}": f"Answer yes or no: is there {f} in this picture?" for i, f in enumerate(must)})
    same = same or not jp.exists()          # a hero drawn before job files: its words are taken as current
    if not (out.exists() and same):
        out.unlink(missing_ok=True)         # its words changed: drawn again
    return dict(where=where, out=out, prompt=prompt, jp=jp, q=q, ok=ok, tried=tried, mk=mk, must=must,
                seeds=[3, 5, 9, 13])


HERO_CARDS = ("05", "65")


def heroes_for(book: Path, places: dict, log=print, cards: tuple = HERO_CARDS) -> dict:
    """{where: must} -> {where: hero path}. Every place still to settle is drawn on BOTH cards by kept-loaded drawers
    (qwen_image.py --serve) and judged on the iGPU as each picture lands; a failed one's next seed goes straight
    back to a drawer (10-24 user: the vision model kept loaded, checking as the sets get built - before, each seed
    of each place started its own drawer and waited for its check: up to 40 model loads, one card, ~31 min)."""
    import characters as CH
    import queue
    import threading
    res, todo = {}, []
    for w, must in places.items():
        st = _hero_state(book, w, log, tuple(must or ()))
        if isinstance(st, Path):
            res[w] = st
        else:
            todo.append(st)
    if not todo:
        return res
    q_ = queue.Queue()
    for st in todo:
        q_.put(st)
    left = {st["where"] for st in todo}
    lock = threading.Lock()

    def judge(st):
        a_ = CH.vl_ask([{"id": "h", "image": str(st["out"]), "ask": st["q"]}]).get("h") or {}
        good = a_ and not CH._yes(a_.get("people")) and all(CH._yes(a_.get(f"has{i}")) for i in range(len(st["must"])))
        if good:
            st["ok"].write_text(f"{st['seed']}\n{st['mk']}" if st["must"] else str(st["seed"]))
        elif st["seeds"] and a_:
            log(f"hero image for {st['where']}: seed {st['seed']} has people in it or misses {list(st['must'])}: "
                f"drawn again")
            st["out"].unlink()
            q_.put(st)                      # its next seed, to whichever drawer is free
            return
        else:
            st["tried"].write_text(st["mk"])
        log(f"hero image for {st['where']}: {st['out']}" +
            ("" if good else f" (!!! people in it or {list(st['must'])} missing)"))
        with lock:
            res[st["where"]] = st["out"]
            left.discard(st["where"])

    def drawer(card):
        hip = subprocess.run([os.path.expanduser("~/bin/hip-index"), card], capture_output=True, text=True).stdout.strip()
        p = None
        try:
            while True:
                with lock:
                    if not left:
                        return
                try:
                    st = q_.get(timeout=5)
                except queue.Empty:
                    continue
                if st["out"].exists():      # drawn before but not judged yet
                    st.setdefault("seed", 0)
                    jq.put(st)
                    continue
                st["seed"] = st["seeds"].pop(0)
                job = {"id": st["out"].stem, "prompt": st["prompt"], "seed": st["seed"], "path": str(st["out"]),
                       "size": [W, H]}
                st["jp"].write_text(json.dumps([job]))
                if p is None:
                    p = subprocess.Popen(["flock", f"/tmp/gpu-{card}.lock", QWEN_PY, "-I", str(HERE / "qwen_image.py"),
                                          "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                         env=dict(os.environ, HIP_VISIBLE_DEVICES=hip))
                p.stdin.write(json.dumps(job) + "\n")
                p.stdin.flush()
                while True:                 # its result line (the load line comes first)
                    ln = p.stdout.readline()
                    if not ln:
                        break
                    try:
                        if json.loads(ln).get("id") == job["id"]:
                            break
                    except ValueError:
                        pass
                if st["out"].exists():
                    jq.put(st)              # judged on the iGPU while this card draws the next one
                else:
                    log(f"hero image for {st['where']}: seed {st['seed']} FAILED to draw")
                    if st["seeds"]:
                        q_.put(st)
                    else:
                        with lock:
                            res[st["where"]] = st["out"]
                            left.discard(st["where"])
        finally:
            if p is not None:
                p.stdin.close()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()

    jq = queue.Queue()

    def judger():
        while True:
            with lock:
                if not left:
                    return
            try:
                st = jq.get(timeout=5)
            except queue.Empty:
                continue
            judge(st)

    ths = [threading.Thread(target=drawer, args=(c,)) for c in cards[:max(1, min(len(cards), len(todo)))]]
    ths.append(threading.Thread(target=judger))
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return res


def out_path(book: Path, stem: str, t0: float, t1: float) -> Path:
    span = "" if t0 <= 0 and t1 >= 1e8 else f"_{int(t0)}-{int(t1)}"     # the whole chapter carries no span
    return book / "out" / f"{book.name}_{stem}{span}_mannequin.mp4"

