"""Engine still -> image-model redraw: job files for the two image models, with the words built from the scene.

    python tools/assets/redraw/redraw.py RUN.json        (stdlib; writes the job files, prints their paths)

RUN: {"scenes": ["/abs/scene_out", ...]   scene tool outputs with truth.json (tools/assets/redraw/guides.py),
      "out": "/abs/folder",
      "method": "edit" | "image",
      "sheet": "/abs/character sheet.png",    identity picture (both models)
      "lora": "/abs/char.safetensors", "trigger": "chr_x", "lora_w": {"1": 0.8, "2": 0.63},   (method image)
      "cast": {"<scene key>": {"noun": "man"|"woman", "trigger", "lora", "lora_w", "sheet", "wear", "wear_back",
               "back_detail", "face_ref", "seat"}},   (several different people: each their own words, their LoRA on their own
                                              region of the frame (box + lora_pad) and their sheet as a reference;
                                              replaces sheet/lora/trigger/wear/wear_back; face_ref: a crop of their
                                              face from an accepted shot, facecrop.py, given where their face shows;
                                              seat: what they sit in, said when they are seated)
      "look": "...",                          (the closing words on the picture's look; default: real skin, film grain)
      "room_surfaces": "...",                 (the set's walls, floor and drapes in words, said in every shot)
      "set": "/abs/library set dir", "light_words": true,   (say where the light comes from, from the set's lit
                                              things and daylight, the same in every shot)
      "wear": "what the character wears",     (words; the scene tool does not know clothes yet)
      "wear_back": "what shows from behind",  (method image: said instead of "wear" for a person turned away)
      "set_words": "what the room holds",     (the set's library description)
      "strengths": [0.55, 0.7],               (method image: img2img strength of the engine still)
      "control": {"type": "depth", "scale": 0.8, "end": 1.0} | null,    (method image: the engine's own guide)
      "controls": [{"type": "depth"|"pose"|"canny", ...}, ...]          (several: depth, the bones' OpenPose
                                              picture, the outlines)
      "body_words": false,                    (say each body's orientation apart from the head)
      "mask_people": false | true | "front",  (method image: the still's people masks as the per-pixel strength,
                                               "strength_bg" for the room; "front": only people whose body is
                                               within 100 deg of the camera, the others at "strength_bg")
      "set_facts": true,                      (name the set's things the frame holds, lit ones as lit: guides.py --set)
      "room_all": false,                      (the room's contents for every shot; default: wide shots only)
      "extra_refs": ["/abs/anchor.png", ...], (method image: more reference pictures after the sheet, e.g. the
                                               scene's first accepted redraw, so later shots draw the same room)
      "seed": 7, "only": ["scene/cam", ...]}
Outputs: method edit -> edit_jobs.json for tools/assets/qwen_edit.py; method image -> image_jobs.jsonl for
tools/qwen_image.py --serve (one JSON line per picture). Each job id is "<scene>__<cam>[__s<strength>]".

The words follow general rules and the scene's own facts only: the camera distance (the still's camera kind), each
person's place in frame (their engine mask's box) and which way they face relative to the camera (the angle the
scene measured between the head's direction and the camera), what they wear, what the room holds. A person turned
away is said to be seen from behind with no face visible.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

SHOT = {
    "wide": "A wide shot: the whole room in view, the people small and full length, feet on the floor.",
    "medium": "A medium shot: the people seen from about the waist up, the room behind them.",
    "close": "A close shot: head and shoulders filling the frame, the room behind soft and out of focus.",
}
# a place in the open (its set built as a world, sets/place_build.py world_stage): said of the open place, not a
# room. Told "the room behind", every close and medium of an outdoor place was drawn as a dark room with windows
# and a stone floor while its wides showed the river and the hills (11-17)
SHOT_OPEN = {
    "wide": "A wide shot out of doors: the whole place in view under the open sky, the people small and full length, "
            "feet on the ground.",
    "medium": "A medium shot out of doors: the people seen from about the waist up, the open land and the sky "
              "behind them.",
    "close": "A close shot out of doors: head and shoulders filling the frame, the open land behind soft and out of "
             "focus.",
}


VEILED_LORA_W = 0.5         # a person's LoRA on their region when their face is behind a veil


def facing_words(deg: float, pos: str = "his") -> str:
    """How a person is turned relative to the camera, from the scene's measured angle (0 = facing the camera)."""
    if deg < 25:
        return f"faces the camera; {pos} face is seen from the front"
    if deg < 60:
        return f"is turned a little to one side, a three-quarter view; {pos} face is visible"
    if deg < 115:
        return "is seen in profile, side-on to the camera"
    if deg < 150:
        return (f"is turned away from the camera, seen three-quarters from behind: we see the back and side of {pos} "
                f"head, {pos} ear and the edge of {pos} cheek, and the back of {pos} clothes; {pos} face is not visible")
    return (f"is seen from directly behind, facing away from the camera: we see the back of {pos} head, {pos} hair and "
            f"the back of {pos} clothes and shoulders; {pos} face is not visible")


def place_words(box) -> str:
    cx = (box[0] + box[2]) / 2
    side = "on the left" if cx < 0.38 else "on the right" if cx > 0.62 else "in the centre"
    near = "in the foreground, close to the camera" if box[3] - box[1] > 0.95 and box[2] - box[0] > 0.3 else ""
    return side + (", " + near if near else "")


ON_TOP = "up on top of "


def people(shot: dict, poses: dict | None = None) -> list:
    """[(key, box, angle, posture)] of the people visible in the still, left to right; posture "sitting" when the
    scene posed them seated (pose name), the lying words for a lying stance, else "standing"."""
    poses = poses or {}
    out = [(k, v["box"], v.get("head_to_camera_deg", 0.0),
            "lying on the back on top of the made bed, no bedclothes over the body" if "lying" in (poses.get(k) or "") else
            "sitting" if any(w in (poses.get(k) or "") for w in ("sit", "seat")) else "standing",
            v.get("body_to_camera_deg", v.get("head_to_camera_deg", 0.0)), v.get("nearer_shoulder"))
           for k, v in shot["people"].items() if v.get("box") and v.get("area", 0) > 0.002
           and k not in poses.get("_laid", ())]
    out += laid_in_view(shot, poses)
    # a figure the staging stood up on a set thing is said on it, in the thing's own words. Said only by its side of
    # the frame, the drawing kept the figure at its height and left out what it stood on: it hung in the air (12-26)
    words = {t.get("name"): t.get("words") for t in shot.get("things") or [] if t.get("words")}
    out = [(k, box, ang, f"{post} {ON_TOP}{words[poses['_on'][k]]}", bd, near)
           if words.get((poses.get("_on") or {}).get(k)) else (k, box, ang, post, bd, near)
           for k, box, ang, post, bd, near in out]
    return sorted(out, key=lambda x: (x[1][0] + x[1][2]) / 2)


LAID_BOX = 0.03          # half the side of the box a laid figure is said by, round its head


def laid_in_view(shot: dict, poses: dict) -> list:
    """The laid figures (a baby in a manger: a statue laid down) whose head lies inside a thing in the frame, said
    lying in it however little of them shows. Left to the share of the frame they cover, a baby hidden by the
    manger's sides, or small in a wide, was not said, and the drawing showed the manger empty (12-11: the baby in 5
    of the 20 keys with its manger in view)."""
    out = []
    for k in poses.get("_laid", ()):
        v = shot["people"].get(k) or {}
        j2 = v.get("joints2d") or {}
        hd = [j2[n][:2] for n in ("head_top", "chin") if n in j2]
        if not hd:
            continue
        hx, hy = sum(q[0] for q in hd) / len(hd), sum(q[1] for q in hd) / len(hd)
        named = (poses.get("_bed") or {}).get(k)
        things = [t for t in shot.get("things") or [] if t.get("box") and (not named or t.get("name") == named)]
        if named and things:              # its own bed in the frame: it lies there, its head in the frame or not
            b_ = things[0]["box"]
            hx, hy = min(max(hx, b_[0]), b_[2]), min(max(hy, b_[1]), b_[3])
        if not (0.0 <= hx <= 1.0 and 0.0 <= hy <= 1.0):
            continue
        beds = [t for t in things if t["box"][0] <= hx <= t["box"][2]
                and t["box"][1] - LAID_BOX <= hy <= t["box"][3] + LAID_BOX]
        if not beds and not (v.get("box") and v.get("area", 0) > 0):
            continue                      # (its bed out of the frame and nothing of it seen: not in this shot)
        bed = min(beds, key=lambda t: abs((t["box"][0] + t["box"][2]) / 2 - hx)
                  + abs((t["box"][1] + t["box"][3]) / 2 - hy)) if beds else None
        box = [max(0.0, hx - LAID_BOX), max(0.0, hy - LAID_BOX), min(1.0, hx + LAID_BOX), min(1.0, hy + LAID_BOX)]
        out.append((k, box, 0.0, f"lying in {bed['words']}" if bed else "lying", 0.0, None))
    return out


SEAT_WORDS = ("chair", "sofa", "settee", "stool", "bench", "seat")


def seats_of(ppl: list, shot: dict) -> dict:
    """For each sitting person, the set thing they sit in: the seat whose frame box overlaps the lower half of
    their box most. Said in the person's words ("she sits in the armchair (...)"): with two armchairs named in a
    wide, the redraw sat her in the wrong one (11-11)."""
    out = {}
    for k, b, ang, post, *_ in ppl:
        if post != "sitting":
            continue
        low = [b[0], (b[1] + b[3]) / 2, b[2], b[3]]
        best = (0.0, None)
        for t in shot.get("things") or []:
            if not any(w in t["name"] for w in SEAT_WORDS):
                continue
            tb = t["box"]
            ix = max(0.0, min(low[2], tb[2]) - max(low[0], tb[0]))
            iy = max(0.0, min(low[3], tb[3]) - max(low[1], tb[1]))
            a = ix * iy
            if a > best[0]:
                best = (a, t)
        if best[1] is not None:
            out[k] = best[1]["words"]
    return out


def heads_out(res: dict, cam: str) -> set:
    """People in this still whose head is out of the frame (the scene's frame check: head top and chin), e.g. a
    listener's shoulder at the edge of a close shot. Named as a full person facing the camera, with their LoRA,
    the redraw gave the speaker the listener's moustache (11-11, a close of a clean-shaven man)."""
    out = set()
    for sh in res.get("shots", []):
        if sh.get("name") != cam:
            continue
        checks = dict(sh.get("others_check") or {})
        subj = [k for k in (sh.get("truth") or {}) if k not in checks]
        if subj and sh.get("frame_check"):
            checks[subj[0]] = sh["frame_check"]
        for k, fc in checks.items():
            # (the face, eyes to chin: a head cut at its top with the face in the frame is a person there. Said as
            # clothes only, Holmes at a close shot's edge, eyes in, was drawn as a second Helen, 12-10)
            pts = [fc.get("eyes") or fc.get("head_top"), fc.get("chin")]
            if all(pts) and not all(0.0 <= q[0] <= 1.0 and 0.0 <= q[1] <= 1.0 for q in pts):
                out.add(k)
    return out


EDGE_MIN = 0.03              # someone at the frame's edge, head out, is said when this share of the frame is theirs


def seen_share(sd: Path, cam: str) -> dict:
    """Each person's own share of a camera's still (the staging check's depth-pass mask), {} when not recorded."""
    try:
        h = (json.loads((sd / "speakers.json").read_text()).get("shots") or {}).get(cam, {}).get("history") or []
    except (OSError, ValueError):
        return {}
    ff = (h[-1].get("frame_facts") or {}) if h else {}
    return {k: f["mask"]["area"] for k, f in ff.items() if isinstance(f.get("mask"), dict) and "area" in f["mask"]}


def edge_words(edge: list, cast: dict | None = None) -> str:
    """Someone at the frame's edge with the head out of it: only a shoulder and clothes, said as that person's own
    clothes (told only "clothes", the redraw dressed a man in armour in the velvet of the person beside him)."""
    if not edge:
        return ""
    # (a creature at the edge is said as itself: listed with the people, its part of the frame was "another person's
    # clothes" and was painted as the dress of the woman beside it, 11-18)
    beasts = [str((cast or {}).get(x[0], {}).get("noun") or "") for x in edge
              if not (cast or {}).get(x[0], {}).get("wear") and str((cast or {}).get(x[0], {}).get("noun") or "").lower()
              not in ("", "man", "woman", "boy", "girl", "lady", "person", "child")]
    folk = [x for x in edge if str((cast or {}).get(x[0], {}).get("noun") or "") not in beasts]
    out = ""
    if folk:
        wear = [(cast or {}).get(x[0], {}).get("wear", "") for x in folk]
        wear = [", ".join(q.strip() for q in w.replace(";", ",").split(",")[:2]) for w in wear if w]
        out += (" At the edge of the frame only part of another person's shoulder and clothes is seen"
                + (f" ({'; '.join(wear)})" if wear else "") + ", their head out of the picture; no other face is in the "
                "picture.")
    for n in dict.fromkeys(beasts):
        out += f" At the edge of the frame only part of the {n}'s body is seen, its head out of the picture."
    return out


def scene_poses(sd: Path) -> dict:
    """Each person's posture word source, from the scene's own job (job.json): a posed character's pose name, a
    plain-mesh figure's library tags ("seated": a figure made sitting). The scene result's subjects do not carry the
    pose name, so before this every person was said to be standing."""
    jp = sd / "job.json"
    if not jp.exists():
        return {}
    j = json.loads(jp.read_text())
    j = j.get("job", j)
    out = {k: ("lying" if ((v.get("body_pose") or {}).get("params") or {}).get("lie") or v.get("_lie")
               else (v.get("body_pose") or {}).get("pose") or "") for k, v in (j.get("characters") or {}).items()}
    lib = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(lib))
    import config as C
    for k, f in (j.get("figures") or {}).items():
        a = C.LIBRARY / f.get("id", "") / "asset.json"
        tags = json.loads(a.read_text()).get("tags", []) if a.exists() else []
        out[k] = "seated" if "seated" in tags else ""
        if f.get("lie"):                  # (a statue laid down: a baby in its manger)
            out[k] = "lying"
            out.setdefault("_laid", []).append(k)
            out.setdefault("_bed", {})[k] = f.get("bed")
        if f.get("on"):                   # (a figure staged up on a set thing: said on it, people())
            out.setdefault("_on", {})[k] = f["on"]
    return out


def scene_wear(sd: Path) -> dict:
    """Per person, this scene's own wardrobe facts from its job (scene spec "wear_add": words for what this scene
    adds, e.g. a veil; "face_covered": the face is behind it, so no face reference and no face words)."""
    jp = sd / "job.json"
    if not jp.exists():
        return {}
    j = json.loads(jp.read_text())
    j = j.get("job", j)
    return {k: {"wear_add": v.get("wear_add"), "face_covered": bool(v.get("face_covered")), "id": v.get("id"),
                "wear_set": v.get("wear_set"), "wear_back_set": v.get("wear_back_set"),
                "worn_sheet": v.get("worn_sheet")}
            for k, v in (j.get("characters") or {}).items()}


LOOK_FACTS = ("hair_colour", "hair_worn", "facial_hair")


def entry_facts(fig: str | None) -> dict:
    """A built figure's look facts from its library entry ("facts": hair colour, how it is worn, facial hair,
    missing layers), the character builder's own record of what the figure has; a stance or wardrobe variant
    without its own takes its base entry's (the longest id prefix that has them)."""
    if not fig:
        return {}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import config as C
    parts = fig.split("_")
    for n in range(len(parts), 1, -1):
        p = Path(C.LIBRARY) / "character" / "_".join(parts[:n]) / "character.json"
        if p.exists():
            f = json.loads(p.read_text()).get("facts")
            if f:
                return f
    return {}


def head_things(sd: Path, cam: str) -> dict:
    """{scene key: [what they have on the head in this shot]} from the staged camera's carried things worn at the
    head, each by its library record's own first words. The figure wears it in the engine's frame, and the key
    said the person's hair and usual clothes first and the thing last in a list: it was drawn bareheaded (11-18)."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return {}
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import config as C
    out = {}
    for k, xs in (c.get("carried") or {}).items():
        for x in xs or []:
            if x.get("at") != "head":
                continue
            try:
                rec = json.loads((Path(C.LIBRARY) / "prop" / str(x.get("asset")) / "asset.json").read_text())
            except (OSError, ValueError):
                continue
            nm = str(rec.get("look") or "").split(";")[0].strip()
            if nm:
                out.setdefault(k, []).append(nm)
    return out


def laid_words(sd: Path, cam: str, ppl: list) -> str:
    """The things the staging laid on a piece of the set in this shot (the staged camera's carried things "on"),
    each by the plan's own name for it: they are in the engine's frame, and unsaid, a key drew another thing
    in their place or none (a blade on an anvil was a piece of armour in one key and gone in the next, 11-18)."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return ""
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    try:                                     # (the plan's own name for each made thing: the place's carried.json)
        made = {v: k for k, v in json.loads((sd.parent.parent / "carried.json").read_text()).items()}
    except (OSError, ValueError):
        made = {}
    inf, names_ = {p[0] for p in ppl}, []
    for k, xs in (c.get("carried") or {}).items():
        for x in xs or []:
            if x.get("at") != "on" or k not in inf:
                continue
            nm = str(made.get(str(x.get("asset"))) or "").strip()
            if nm and x.get("glow"):         # (hot from the fire in this shot: said, or the key drew it cold)
                nm += f", glowing {str(x['glow']).strip()} with its own heat and lighting what is near it"
            if nm and nm not in names_:
                names_.append(nm)
    if not names_:
        return ""
    # (said only as "lying where the picture has it", a blade on the anvil was drawn in the striker's raised hand)
    return (f" In nobody's hands, lying flat on the work in front of them where the picture has it, in its place and "
            f"at its size: {', '.join(names_)}; nothing else lies there.")


def soft_heads(g: Path, cam: str, people: dict | None = None, way: str = "heads") -> str | None:
    """The shot's depth guide with the relief inside each head smoothed away (written beside it): where the head is,
    how large and which way it is turned stay, its features do not. A figure's head is shaped from a full-length
    drawing, a face a few dozen pixels high: held to that relief, a man of 28 on his sheet was drawn in every close
    key with the broad, heavy face of the shape (11-26). The face is the sheet's and the LoRA's to draw.
    `people`: the shot's people as guides.py measured them ({key: {"joints2d": head top and chin}}), each with a
    mask picture of their own: each head is smoothed alone, by its own size. (Until 12-28 the smoothing was laid
    through the "heads" picture, which is no picture of the heads: it holds a share for the room and the bodies
    too, and the blur was as wide as an eighth of the frame. The whole guide was washed, a third of it everywhere
    and all of it at each head, and the heads were not in it at all: over every book's keys the drawing turned 43
    in 100 of the people the engine showed side-on to face the camera, and stood a court's people in a row.
    `way` "frame": that way.)"""
    dp, mk = g / f"{cam}_depth.png", g / f"{cam}_mask_heads.png"
    if not dp.exists():
        return None
    from PIL import Image, ImageFilter, ImageStat
    d = Image.open(dp)
    d = d if d.mode in ("L", "RGB") else d.convert("L")
    op = g / f"{cam}_depth_softheads.png"
    if way == "frame":
        if not mk.exists():
            return None
        m = Image.open(mk).convert("L").resize(d.size)
        box = m.getbbox()
        if not box:
            return None
        r = max(4, (box[2] - box[0]) // 8)
        Image.composite(d.filter(ImageFilter.GaussianBlur(r)), d,
                        m.filter(ImageFilter.GaussianBlur(max(2, r // 3)))).save(op)
        return str(op)
    out, done = d, False
    for key, v in (people or {}).items():
        j2, pm = v.get("joints2d") or {}, g / f"{cam}_mask_{key}.png"
        if "chin" not in j2 or "head_top" not in j2 or not pm.exists():
            continue
        hh = (j2["chin"][1] - j2["head_top"][1]) * d.height          # the head's height in pixels
        if hh < SOFT_HEAD_MIN_PX:
            continue                                                 # (too small to carry features)
        m = Image.open(pm).convert("L").resize(d.size).point(lambda x: 255 if x > 127 else 0)
        y1 = int(j2["chin"][1] * d.height + 0.25 * hh)               # (the chin and the neck's top, as guides.py)
        m.paste(0, (0, max(0, y1), d.width, d.height))
        if not m.getbbox():
            continue
        r = max(2.0, hh / SOFT_HEAD_K)
        # (smoothed within itself: what lies behind the head filled with the head's own middle depth first, or the
        # blur draws the background in over its edge and the head's outline goes with its features)
        mid = ImageStat.Stat(out, m).median[0]
        own = Image.composite(out, Image.new(out.mode, d.size, int(mid)), m).filter(ImageFilter.GaussianBlur(r))
        out = Image.composite(own, out, m)
        done = True
    if not done:
        return None
    out.save(op)
    return str(op)


SOFT_HEAD_K = 6            # a head's features are smoothed over a sixth of its height
SOFT_HEAD_MIN_PX = 24      # ... and a head under this many pixels high is left as the engine has it


def entry_whole(fig: str | None) -> bool:
    """Whether a built figure is whole (shaped from its own drawing, head and hair and all): the grooms its record
    lists are on a head nobody sees. Its look is the book's own words for the person, not those grooms: a man built
    whole was said in every key to have a "chin strap moustache and short pencil thin beard" his sheet never had,
    and nothing of his age or build was said at all (11-26)."""
    if not fig:
        return False
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import config as C
    parts = fig.split("_")
    for n in range(len(parts), 1, -1):
        p = Path(C.LIBRARY) / "character" / "_".join(parts[:n]) / "character.json"
        if p.exists():
            return bool(json.loads(p.read_text()).get("whole_figure"))
    return False


def look_words(f: dict, pos: str, covered: bool = False) -> tuple:
    """Hair, facial hair and missing layers in words, from the entry's facts -> (words, missing fact names).
    `covered`: the head has a thing on it in this shot, the hair is not said."""
    miss = [k for k in LOOK_FACTS if not f.get(k)]
    w = []
    col, worn = f.get("hair_colour"), f.get("hair_worn") or ""
    if covered:
        pass
    elif col and "hair" in worn and " " not in col:
        w.append(worn.replace("hair", f"{col} hair", 1))         # "short hair, slicked back" -> "short black hair, .."
    elif col:
        w.append((worn + f", the hair {col}") if worn else f"{col} hair")
    elif worn:
        w.append(worn)
    if f.get("facial_hair") and f["facial_hair"] != "none":
        w.append(f["facial_hair"])
    elif f.get("facial_hair") == "none" and pos == "his":
        w.append("clean-shaven")
    for m in f.get("missing_layers") or []:
        w.append(m)
    return "; ".join(w), miss


LORA_HEAD = (0.20, 0.36)     # head height in frame: at or under the first, the one-person weight; at or over the
                             # second, the run's weight for the number of people; a straight ramp between


def lora_by_head(lw: float, run: dict, hh: float | None, n: int) -> float:
    """A person's character-model weight in their own region, rising as their head gets smaller in frame: in
    two-person keys at 0.63 his outfit and face held with the head at 0.36-0.41 of the frame and were lost at
    0.16-0.31 (11-12)."""
    if n <= 1 or hh is None:
        return lw
    one = float((run.get("lora_w") or {}).get("1", 0.8))
    lo, hi = LORA_HEAD
    t = min(1.0, max(0.0, (hi - hh) / (hi - lo)))
    return round(lw + (one - lw) * t, 3)


def crowd_in_view(res: dict, cam: str, set_dir=None, part: str = "heads") -> int:
    """How many of the place's own people (its set's bystander figures) stand where this shot's camera looks: those
    the staging moved into its view and those it left standing (scenes/crowd_marks.py; the shot's "crowd"). A shot
    the staging stood no crowd for has no such record: its figures are counted where the set has them, through the
    shot's own camera (setfacts.crowd_stood, `part` of them in the frame: their "heads", or "any" of them)."""
    for s in res.get("shots") or []:
        if isinstance(s, dict) and s.get("name") == cam:
            c = s.get("crowd")
            if isinstance(c, dict) and c:
                return len(c.get("moved") or []) + len(c.get("stay") or [])
            if set_dir:
                import setfacts
                return int(setfacts.crowd_stood(set_dir, s.get("camera")).get(part) or 0)
    return 0


def beside_words(n: int, crowd: str | None, named: int) -> str:
    """The place's own people who stand in the frame beside the shot's people, said as other people. Unsaid, with
    "One man, <his name>, is in the picture" and his LoRA over the whole frame, a deck's crew were each drawn as the
    singer: his white hair, his face and his coat on two and three men of one key (12-24, the user: "too many
    duplicates of the singer, like almost every shot")."""
    if n <= 0 or named <= 0:
        return ""
    who = f": {crowd.strip().rstrip('.')}" if crowd else ""
    return (f" {'That one is' if named == 1 else 'They are'} not alone in the picture: the other figures the frame "
            f"shows are the place's own people{who}. Each of them is a different person, with a face, hair, age and "
            "build of their own; none of them is anyone named above, and none has the face, the hair or the clothes "
            "of anyone named above.")


def crowd_words(crowd: str | None, kind: str, size: str = "") -> str:
    """The place's crowd, as the director's set sheet names it: nobody builds or stages them, the picture fills
    them in behind the people of the shot (never in a close shot, where there is no background to hold them). A
    place the story has full of people (size "many") is drawn full: a ball came out as two people in an empty room
    with a servant far off (11-26)."""
    if not crowd or kind == "close":
        return ""
    if size == "many":
        return (f" The place is crowded. Behind the people named above and to both sides of them, at every distance "
                f"back to the far wall, it is full of other people, dozens of them, standing in groups, talking and "
                f"moving, in the dress of the place and time: {crowd.strip().rstrip('.')}. All of them are farther from "
                "the camera than the people named above and smaller in the picture, the nearest softly out of focus; "
                "none stands between the camera and the people named above and none has the face of anyone named above.")
    return (f" Far behind them, small and out of focus, the place's other people go about their business: {crowd.strip().rstrip('.')}."
            " None of them is near the camera and none has the face of anyone named above.")


def drawn_free(sd: Path, cam: str) -> bool:
    """Whether this shot is drawn without the staging's shapes holding it (the staged camera's "free"): a view of
    the whole place with nobody of the cast in it, where the shot's words may name what was never staged - riders,
    a crowd, a herd. The staged still is still where the drawing starts. (Held to the depth of an empty field, a
    shot of riders leaving a tower was drawn as the empty field, 11-20.)"""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return False
    return bool(next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam),
                     {}).get("free"))


def free_start(run: dict, still: str) -> str:
    """The picture a free shot's drawing starts from: the place's own picture (the run's first extra reference)
    when it is the size of the stills, else the engine still. Such a shot is the whole place as its picture sees
    it; the engine's frame of it adds nothing the picture lacks. (From the picture's eye the engine stood at the
    edge of the land made from the picture and half its frame was blank, 11-20.)"""
    ref = next(iter(run.get("extra_refs") or []), None)
    try:
        from PIL import Image
        if ref and Path(ref).exists() and Image.open(ref).size == Image.open(still).size:
            return str(ref)
    except OSError:
        pass
    return still


DIRECTED_BG = 0.85           # how far a hand-directed shot's background may be drawn from the engine's frame ...
DIRECTED_HOLD = 0.5          # ... and for what share of the drawing the frame's shapes hold it
# what a person holds, wears on the head or works on is held this near the engine's frame (guides.py things_mask):
# the staging put it in the hand, and at the frame's own strength a thing a few dozen pixels across was painted away
# (12-16: a mug upright in a closed hand in the frame, an empty cupped hand in every key)
THINGS_ST = 0.4          # (at 0.5 with the thing alone held: 12 of 30 kept)
FREE_STRENGTH = 0.95         # a free shot with a moment of its own is drawn this far from the place's picture


def directed_words(sd: Path, cam: str) -> str:
    """What a shot directed by hand shows, in the maker's own words, said first (`bookcaster shot`): the staged
    camera carries them ("directed"). Left to the measured poses alone, a close shot asked for as a woman smiling
    down at a child was drawn as her facing the camera (11-30)."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return ""
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    m = str(c.get("moment") or "").strip().rstrip(".") if c.get("directed") else ""
    return f"What this picture shows, before everything else: {m}." if m else ""


def moment_words(sd: Path, cam: str) -> str:
    """What happens in a free shot, in the director's words (the plan's "moment", carried on the staged camera),
    said first: who and what is in the picture that the place's own picture does not have. (Said last, after the
    whole place, and started from the place's picture, riders leaving a tower were not drawn at all, 11-20.)"""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return ""
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    m = str(c.get("moment") or "").strip().rstrip(".")
    return (f"The subject of this picture, in the middle ground, clear and large enough to read, every one of them "
            f"drawn: {m}. They are in the place described below.") if m else ""


def setting_words(sd: Path, cam: str, face_only: bool = False) -> str:
    """The director's own words for what this shot shows of the place (the plan's "setting", carried on the staged
    camera): what a screen shows, what is seen outside, how the light falls. The engine cannot stage these."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return ""
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    vw = c.get("view") or {}
    if vw.get("ahead"):
        # a cabin with a view outside: the engine hangs this shot's view where its camera looks (scene_job), so
        # whatever glass is in the frame shows it; the walls and frames between the panes are the cabin's own
        return (f" In this shot, outside the cabin, seen through its glass wherever a pane is in the picture: "
                f"{vw['words'].strip().rstrip('.')}. The glass sits in the cabin's own frame, which closes it all "
                "round; the cabin's walls stay as the picture shows them.") if vw.get("words") else ""
    return f" In this shot: {c['setting'].strip()}" if c.get("setting") and not face_only else ""


def holds_words(sd: Path, cam: str, ppl: list, cast: dict | None, kind: str) -> str:
    """What each person in the frame holds in this shot, from the staged camera ("holds", the plan's own words):
    the engine stages no hand props. Not in a close shot: the hands are out of it; but a fighter's guard (weapon_ready)
    is said in any shot: the thing is held up in front, in the frame of a close shot too (behind his head in a close
    shot a sword was redrawn as a club, 11-20)."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return ""
    sp = json.loads(rounds[-1].read_text())
    c = next((c for c in sp.get("cameras") or [] if c.get("name") == cam), {})
    ch = sp.get("characters") or {}
    held = c.get("holds") or {}
    nm = names(ppl, cast or {})
    try:                                     # where each hand is, from the staged bodies (the engine's own facts)
        subj = json.loads((sd / "result.json").read_text()).get("subjects") or {}
    except (OSError, ValueError):
        subj = {}
    let_out = c.get("joints_soft") and not c.get("show_joints")   # (the camera search let the carrying hand out
    #                                      of this frame: no words of a thing the picture has no hand for)
    out = []
    held = dict(held)
    for k in [p[0] for p in ppl]:
        # a thing the engine's frame has in a lifted hand though the shot's own words name none (carried on from an
        # earlier shot) is named as the engine has it: left unsaid, the thing was drawn away and its arm with it,
        # or the arm at the side (11-29: 28 of 39 hands with a thing in them had no words)
        if not held.get(k) or str(held[k]).split(" (")[0].strip().lower() in ("nothing", "none"):
            up = hand_place((subj.get(k) or {}).get("measured") or {})
            got = [str(x.get("name") or "").strip() for x in (c.get("carried") or {}).get(k) or []
                   if isinstance(x, dict) and x.get("at") == "hand"]
            if up and "hanging down" not in up and any(got):
                held[k] = " and ".join(x for x in got if x)
        act = (((ch.get(k) or {}).get("body_pose") or {}).get("params") or {}).get("action")
        ready, play = act in READY_WORDS, act in PLAY_WORDS
        if (kind == "close" and not (ready or play)) or (let_out and not play) or not held.get(k) or \
                str(held[k]).split(" (")[0].strip().lower() in ("nothing", "none"):
            continue
        who = nm.get(k, "the person")
        if play:
            # someone playing: the instrument is up at the shoulder in the engine's frame, and the words said it
            # hung at the side in the right hand (the working hand's place, measured for a plain carry): in the
            # wide shots a fiddle at a man's shoulder was drawn as a cup at his lips, 11-27
            out.append(f"{who[0].upper() + who[1:]} is playing {held[k]}: {play_place((c.get('carried') or {}).get(k))}; "
                       "both hands are on the instrument and what plays it, and hold nothing else.")
            # (said as what it is: "never a cup" beside another person's cup drew a cup in the player's hand)
            continue
        where = ready_place(ch, k, subj.get(k) or {}, nm, cast or {}, {p[0] for p in ppl}) if ready else \
            hand_place((subj.get(k) or {}).get("measured") or {})
        # (said without a place, a sword was drawn as a blade floating across the frame behind his head and a
        # smith's tongs as pointed ears, 11-17)
        out.append(f"{who[0].upper() + who[1:]} holds in the hands, not worn: {held[k]}"
                   + (f", {where}" if where else "") + "; it is in the hand and nowhere else, its whole length "
                   "joined to the hand, nothing of it floating or behind the head.")
    return (" " + " ".join(out)) if out else ""


READY_WORDS = ("weapon_ready",)      # the guard of a fighter (scenes/ue/pose.py READY_ACTIONS)
PLAY_WORDS = ("play_at_shoulder",)   # an instrument played at the shoulder (scenes/ue/pose.py act_play_at_shoulder)


def play_place(rows: list | None) -> str:
    """Where a played instrument is, as the engine holds it (pose.py: the first thing in the left hand up at the left
    shoulder, a second in the right hand across it), with the second thing's own name when the scene carries one."""
    hand = [r for r in rows or [] if r.get("at") == "hand" and r.get("name")]
    second = next((r["name"] for r in hand if r.get("hand") == "r"), None)
    return ("it is held up at the left shoulder under the chin, its neck out to the side in the raised left hand"
            + (f", and the right hand holds the {second} across it" if second else ""))


def ready_place(ch: dict, k: str, sub: dict, nm: dict, cast: dict, inf: set) -> str:
    """Where a fighter in the guard holds the thing, in plain words: at the ready in front of the body, in both hands
    (a two-handed thing, as the engine gripped it) or in the hand it is in, pointed at whom they face."""
    pr = ((ch.get(k) or {}).get("body_pose") or {}).get("params") or {}
    two = any(((h or {}).get("grip") or {}).get("two_hands") for h in (sub.get("held") or {}).values())
    pos = who_of(cast, k).get("pos") or "their"
    hand = "in both hands" if two else f"in the {'left' if pr.get('hand') == 'l' else 'right'} hand"
    t = (ch.get(k) or {}).get("facing_to")
    tgt = None
    if t and t != k:
        tgt = nm.get(t) if t in inf else (who_of(cast, t).get("noun") and f"the {who_of(cast, t)['noun']}")
    return (f"held {hand} at the ready in front of {pos} body, between waist and chest, its length pointing "
            f"forward and up at {tgt or 'what ' + pos + ' faces'}")


def hand_place(m: dict) -> str:
    """Where the working (right) hand is, in plain words, from a measured body: raised above the head, in front at
    the chest or the waist, or down at the side; "" without joints."""
    j = (m.get("joints") or {}).get("hand_r")
    if not j or "head_top_z" not in m:
        return ""
    f = m.get("facing") or [0.0, -1.0]
    n = (f[0] ** 2 + f[1] ** 2) ** 0.5 or 1.0
    fwd = ((j[0] - m["pelvis_xy"][0]) * f[0] + (j[1] - m["pelvis_xy"][1]) * f[1]) / n
    if j[2] >= m["head_top_z"] - 0.05:
        return "in the right hand raised above the head"
    if fwd >= 0.2 and j[2] >= m.get("chin_z", 9e9) - 0.1:      # (lifted before the face: a thing held up)
        return "in the right hand lifted up in front of the body, at the height of the face"
    if fwd >= 0.2:
        return "in the right hand held out in front of the body at " + ("chest" if j[2] > m.get("waist_z", 1.0) + 0.25
                                                                         else "waist") + " height"
    # (a hand clear above the waist hangs at no side, though it is under a hand's length before the body: a thing
    # held at the chest was said to hang below the waist, 11-29)
    if j[2] > m.get("waist_z", 9e9) + 0.1:
        return "in the right hand held close before the body at " + ("chest" if j[2] > m["waist_z"] + 0.2
                                                                       else "waist") + " height"
    return "in the right hand hanging down at the side, below the waist"


def cam_wears(sd: Path, cam: str) -> dict:
    """{scene key: what they have on in this shot} from the staged camera ("wears"), {} when it says nothing."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return {}
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    return c.get("wears") or {}


def worn_sheet(w: dict, worn: str | None) -> str | None:
    """The person's own sheet in what they have on now: of the cast entry's "worn_sheets" ({what is worn: sheet})
    the one sharing most words with the shot's worn things; None when none shares a word."""
    have = set(re.findall(r"[a-z]+", str(worn or "").lower()))
    best = max(((len(have & set(re.findall(r"[a-z]+", n.lower()))), p) for n, p in (w.get("worn_sheets") or {}).items()),
               default=(0, None))
    return best[1] if best[0] else None


def wears_words(sd: Path, cam: str, ppl: list, cast: dict | None) -> str:
    """What each person in the frame has on in this shot beyond their usual clothes, from the staged camera
    ("wears", the director's account): the figures wear their usual look in every shot."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds:
        return ""
    c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    worn = c.get("wears") or {}
    nm = names(ppl, cast or {})
    out = []
    for k in [p[0] for p in ppl]:
        if worn.get(k):
            who = nm.get(k, "the person")
            out.append(f"{who[0].upper() + who[1:]} has on, worn and not held: {worn[k]}.")
        if k in (c.get("eyes_closed") or []):
            who = nm.get(k, "the person")
            out.append(f"{who[0].upper() + who[1:]} has the eyes closed.")
    return (" " + " ".join(out)) if out else ""


LOOK_AWAY_DEG = 25           # a head turned at least this far from the camera does not look at the viewer


def facing_to_words(sd: Path, ppl: list, cast: dict | None) -> str:
    """What each person in the frame looks at, from the staged spec: whom they are turned toward ("facing_to"),
    or the piece of the set they work at ("work_at"): eyes and head on it. The redraw kept the engine's bodies,
    but a video model read two men at a window as looking out of it (11-12); and a man bent over his work was
    drawn with his head turned to the viewer in key after key (11-20): a head the scene turned away from the
    camera is said not to look at the viewer."""
    rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
    if not rounds or not cast:
        return ""
    ch = json.loads(rounds[-1].read_text()).get("characters") or {}
    inf = {p[0] for p in ppl}
    nm = names(ppl, cast)
    out = []
    for p in ppl:
        k, ang = p[0], p[2]
        if who_of(cast, k).get("creature"):
            continue
        t, wk = (ch.get(k) or {}).get("facing_to"), (ch.get(k) or {}).get("work_at")
        who = nm.get(k, "the person")
        who = who[0].upper() + who[1:]
        pos = who_of(cast, k).get("pos") or "their"
        away = (f" {pos.capitalize()} eyes are not on the viewer and {pos} head is not turned to the camera."
                if ang >= LOOK_AWAY_DEG else "")
        if wk:
            thing = re.sub(r"[_\d]+", " ", str(wk)).strip()
            out.append(f"{who} is looking down at the {thing} in front of {pos} hands, {pos} head bowed to the work "
                       f"and {pos} eyes on it.{away}")
        elif t and t in ch and t != k:
            tgt = nm.get(t) if t in inf else (who_of(cast, t).get("noun") and f"the {who_of(cast, t)['noun']}")
            if tgt:
                out.append(f"{who} is turned toward {tgt} and looks at {tgt}.{away}")
            # (how near the two are, as the engine's frame has them: an arm held to the other is no gesture)
            j, how = (ch.get(k) or {}).get("near_to"), (ch.get(k) or {}).get("near_how")
            if tgt and j == t and j in inf and k < j:
                if how == "dancing together":
                    out.append(f"{who} and {tgt} dance together in a closed hold, close to each other: one's hand at "
                               "the other's back, the other's hand on the first one's shoulder, their other two "
                               "hands joined palm in palm and held out to the side at shoulder height; both arms of each are in the hold.")
                elif how == "touching":
                    out.append(f"{who} and {tgt} hold each other by the hand, their joined hands between them at "
                               "waist height.")
                elif how == "close":
                    out.append(f"{who} and {tgt} stand close to each other, nearer than strangers would.")
    return (" " + " ".join(out)) if out else ""


CUT_BELOW = 0.98           # a person whose box reaches this far down the frame is cut off by its lower edge
CUT_TALL = 0.4             # ... and one this tall in the frame, so cut, is seen from the waist or the thighs up


def kind_of(cam: str, shot: dict) -> str:
    for k in ("close", "medium", "wide"):
        if cam.startswith(k):
            return k
    k = "wide" if shot.get("kind") in ("wide", "full") else shot.get("kind", "medium")
    if k == "wide":       # a placed camera is "wide" to the scene tool; a person filling the frame's height is not
        tall = max(((v.get("box") or [0, 0, 0, 0])[3] - (v.get("box") or [0, 0, 0, 0])[1]
                    for v in shot.get("people", {}).values()), default=0.0)
        if tall > 0.75:
            return "medium"
        # (nor is one the frame cuts off below: told "full length, feet on the ground" of a man the frame shows from
        # the thighs up, the drawing stood a second, whole man beside him: two of the one singer, 12-15)
        boxes = [v.get("box") for v in shot.get("people", {}).values() if v.get("box")]
        big = max(boxes, key=lambda b: b[3] - b[1], default=None)
        if big and big[3] >= CUT_BELOW and big[3] - big[1] >= CUT_TALL and not whole_in_frame(shot, big):
            return "medium"
    return k


WHOLE_HEADS = 6.5          # a body this many of its own head heights tall in the frame is shown whole


def whole_in_frame(shot: dict, box: list) -> bool:
    """Whether the person of this box is whole in the frame though the box reaches its lower edge: the box as tall
    as a whole body is, in that person's own head heights (the engine's head top and chin, joints2d). A man standing
    full length with his feet at the frame's lower edge was called cut off: his key's words said "from about the
    waist up" of a frame that showed him and a crowd head to foot, and the drawing stood them all in a row facing
    the camera (a temple court, 12-28). No head measured: not known whole (the box rule stands)."""
    for v in shot.get("people", {}).values():
        if v.get("box") != box:
            continue
        j = v.get("joints2d") or {}
        top, chin = j.get("head_top"), j.get("chin")
        if not top or not chin or chin[1] - top[1] <= 0.005:
            return False
        return (box[3] - box[1]) / (chin[1] - top[1]) >= WHOLE_HEADS
    return False


def body_words(deg: float, near: str | None, who: str = "His", pos: str = "his", back: str = "") -> str:
    """The body's own orientation, apart from the head (the scene's hips-to-camera angle and nearer shoulder): a
    redraw kept a turned-away head but swung the body to profile or front when only the head was described
    (11-11, three-quarter-away shots). `back`: what of the clothes faces the camera from behind (the cast's words)."""
    sh = f", {pos} {near} shoulder nearer the camera" if near else ""
    if deg < 60:
        return f"{who} body faces the camera."
    if deg <= 100:
        return f"{who} body is side-on to the camera{sh}."
    return (f"{who} body is turned away from the camera: we see {pos} back{sh}; the front of {pos} clothes is not "
            f"visible" + (f", and {back} faces the camera." if back else "."))


NUM = {2: "Two", 3: "Three", 4: "Four"}
DEFAULT_WHO = {"noun": "man", "pos": "his", "subj": "he"}


def who_of(cast: dict, key: str) -> dict:
    """A person's words from the run's cast (noun, pronouns, trigger, clothes); a run without a cast is one man."""
    w = dict(DEFAULT_WHO)
    w.update(cast.get(key) or cast.get("*") or {})
    if w["noun"] in ("woman", "girl", "lady"):
        w.setdefault("pos", "her")
        w.setdefault("subj", "she")
        w["pos"], w["subj"] = ("her", "she") if w.get("pos") == "his" else (w["pos"], w["subj"])
    return w


def names(ppl: list, cast: dict) -> dict:
    """What each person in frame is called in the words: 'the man' when the noun is unique in frame, else with
    their place ('the man on the left')."""
    nouns = [who_of(cast, p[0])["noun"] for p in ppl]
    out = {}
    for p, n in zip(ppl, nouns):
        out[p[0]] = f"the {n}" if nouns.count(n) == 1 else f"the {n} {place_words(p[1]).split(',')[0]}"
    ORD = ("first", "second", "third", "fourth", "fifth", "sixth")
    for n in set(nouns):                 # two of a noun on the same side: count them from the left instead
        ks = [p[0] for p, m in zip(ppl, nouns) if m == n]          # ppl is ordered left to right
        if len(ks) > 1 and len({out[k] for k in ks}) < len(ks):
            for i, k in enumerate(ks):
                if len(ks) == len(ppl):
                    out[k] = f"the {ORD[min(i, 5)]} {n} from the left"
                else:
                    # (counted among everyone in the frame, not among the men alone: the picture is read so. With a
                    # boy left of two men, "the first man from the left" was painted where the boy stood, and the
                    # boy where that man stood, 12-02)
                    j = [p[0] for p in ppl].index(k)
                    out[k] = f"the {n} {ORD[min(j, 5)]} from the left"
    return out


BEAST_HEAD = (0.45, 0.18)    # a creature's head height in the frame: at or over the first, its head alone is the
                             # picture; at or over the second, its head, neck and upper body; under it, the whole of it
BEAST_PITCH = 15.0           # the camera looking up or down at it by this many degrees is said


def beast_part(v: dict) -> str:
    """How much of a creature the engine's frame shows, from its measured head in the frame: "head", "upper" or
    "whole"."""
    j = (v or {}).get("joints2d") or {}
    if "chin" in j and "head_top" in j:
        hh = j["chin"][1] - j["head_top"][1]
    else:                                   # no measured head: by how much of the frame its box fills
        b = (v or {}).get("box") or [0, 0, 0, 0]
        hh = BEAST_HEAD[1] if (b[3] - b[1]) > 0.95 and (b[2] - b[0]) > 0.5 else 0.0
    return "head" if hh >= BEAST_HEAD[0] else "upper" if hh >= BEAST_HEAD[1] else "whole"


def beast_words(noun: str, v: dict, cam: dict | None) -> str:
    """What of a creature is in the picture, and from where it is seen. A creature said in a person's words
    ("standing", "from the waist up") with only its head in the engine's frame was redrawn as a rock in one key and
    a skull in another (11-18)."""
    part = beast_part(v)
    out = {"head": f"Only the {noun}'s head is in the picture, large and close, filling much of the frame: its whole "
                   f"head with its eyes, snout or muzzle and jaws, drawn as on its character sheet; its body is out "
                   f"of the frame.",
           "upper": f"The {noun}'s head, its neck and the upper part of its body are in the picture, its head drawn "
                    f"as on its character sheet; the rest of its body is out of the frame.",
           "whole": f"The whole {noun} is in the picture, head to tail."}[part]
    pos, tgt = (cam or {}).get("position"), (cam or {}).get("target")
    if pos and tgt:
        pitch = math.degrees(math.atan2(tgt[2] - pos[2], math.hypot(tgt[0] - pos[0], tgt[1] - pos[1]) or 1e-6))
        if pitch >= BEAST_PITCH:
            out += f" It is seen from below, the camera looking up at it: the underside of its jaw and its throat show."
        elif pitch <= -BEAST_PITCH:
            out += f" It is seen from above, the camera looking down on it."
    return out


def beast_shot(ppl: list, cast: dict, shot: dict | None, outdoors: bool) -> str:
    """The shot's opening words when everyone in it is a creature: said by what of the creature shows, never as
    people "from the waist up" or "head and shoulders"."""
    if not ppl or not shot or not all((cast.get(p[0]) or {}).get("creature") for p in ppl):
        return ""
    parts = [beast_part((shot.get("people") or {}).get(p[0])) for p in ppl]
    part = "head" if "head" in parts else "upper" if "upper" in parts else "whole"
    n = who_of(cast, ppl[0][0])["noun"] if len(ppl) == 1 else "creature"
    o, behind = (" out of doors", "the open land and the sky") if outdoors else ("", "the room")
    return {"head": f"A close shot{o} of a {n}'s head, {behind} behind it soft and out of focus.",
            "upper": f"A shot{o} of a {n}'s head, neck and upper body, {behind} behind it.",
            "whole": f"A wide shot{o}: the whole {n} in view, {behind} around it."}[part]


def people_words(ppl: list, with_body: bool = False, cast: dict | None = None, speaker: str | None = None,
                 shot: dict | None = None) -> str:
    if not ppl:
        return ""
    cast = cast or {}
    n = len(ppl)
    nm = names(ppl, cast)
    ws = [who_of(cast, p[0]) for p in ppl]
    same = len({(w["noun"], w.get("trigger")) for w in ws}) == 1
    if n == 1:
        head = f"One {ws[0]['noun']}, {{T0}}, is in the picture."
    elif same:
        head = f"{NUM.get(n, n)} {ws[0]['noun']}{'e' if ws[0]['noun'].endswith('s') else ''}s, each {{T0}}, are in the picture, dressed alike."
        head = head.replace("mans", "men").replace("womans", "women")
    else:
        # (a creature is counted as one, never as a person: told "Two different people are in the picture: the
        # bird and the man", the drawing made the bird a second man, 12-26)
        nc = sum(1 for w in ws if w.get("creature"))
        cnt = lambda k, one, many: f"{str(NUM.get(k, k)).lower() if k > 1 else 'one'} {one if k == 1 else many}"  # noqa: E731
        both = f"{cnt(n - nc, 'person', 'people')} and {cnt(nc, 'creature', 'creatures')}"
        head = (f"{both[0].upper() + both[1:]} are in the picture, and nobody else: " if 0 < nc < n else
                f"{NUM.get(n, n)} different creatures are in the picture: " if nc == n else
                f"{NUM.get(n, n)} different people are in the picture: "
                ) + " and ".join(f"{nm[p[0]]} ({{T{i}}})" for i, p in enumerate(ppl)) + "."
    parts = [head]
    for i, (k, box, ang, post, bdeg, near) in enumerate(ppl):
        w = ws[i]
        who = nm[k][0].upper() + nm[k][1:]
        placed = nm[k] != f"the {w['noun']}"           # the name already says where they are
        if w.get("statue") == "aloft":   # (a winged being staged high over the ground)
            post = "high in the air above the ground, hovering, great wings spread wide"
        post, _, on = post.partition(" " + ON_TOP)
        bed = post.partition("lying in ")[2]
        if w.get("statue") == "lying" and not bed:
            post = "lying"
        if w.get("noun") == "baby" and "lying" in post:
            # (a baby laid down is not a grown person on a made bed)
            post = ("a tiny newborn lying on its back where it has been laid"
                    + (f", in {bed}, plainly seen in it" if bed else "") + ", small beside the grown people")
        if w.get("statue") == "lying":     # (laid down: where it lies, never how it is turned to the camera)
            parts.append(f"{who} is {post}" + ("." if bed else f" {place_words(box)}."))
            continue
        if w.get("creature"):               # a creature: what of it shows, where, and how it is turned
            parts.append(beast_words(w["noun"], ((shot or {}).get("people") or {}).get(k) or {"box": box},
                                     (shot or {}).get("camera")))
            parts.append(f"It is {place_words(box).split(',')[0]} and {facing_words(ang, w['pos'])}.")
            if on:
                parts.append(f"It is {ON_TOP}{on}: its feet rest on the top of it, and {on.split(' (')[0]} is drawn "
                             f"under it, where the engine frame shows it.")
            continue
        fw_ = facing_words(ang, w['pos'])
        if w.get("face_covered"):           # (a veil down: the face is behind it, never said as seen)
            fw_ = fw_.replace(f"{w['pos']} face is seen from the front", f"{w['pos']} face is hidden behind the veil") \
                     .replace(f"{w['pos']} face is visible", f"{w['pos']} face is hidden behind the veil")
        parts.append(f"{who} is {post} and {fw_}." if placed else
                     f"{who} is {post} {place_words(box)} and {fw_}.")
        if with_body:
            parts.append(body_words(bdeg, near, w["pos"].capitalize(), w["pos"], w.get("back_detail", "")))
        if on:
            parts.append(f"{who} is {ON_TOP}{on}.")
        if post == "sitting" and w.get("seat"):         # what they sit in, in the same words as the set's own chair
            parts.append(f"{w['subj'].capitalize() if n == 1 else who} sits in {w['seat']}.")
    out = " ".join(parts)
    if speaker and speaker in nm:
        out += (f" {nm[speaker][0].upper() + nm[speaker][1:]} is speaking, "
                + ("its jaws a little parted." if (cast.get(speaker) or {}).get("creature")
                   else "mouth slightly open mid-word."))
    for i, w in enumerate(ws):
        out = out.replace(f"{{T{i}}}", w.get("trigger") or w["noun"])
    return out


NECKWEAR = ("collar", "cravat", "tie", "stock", "neckcloth", "frill", "ruff", "scarf")


def neck_words(w: dict) -> str:
    """The person's own collar and neckwear words, repeated as a fixed fact where their front shows: drawn from
    the sheet alone, a close redraw opened the man's wing collar into a wide spread collar (11-11)."""
    parts = [x.strip() for x in w.get("wear", "").replace(";", ",").split(",")]
    neck = [x for x in parts if any(n in x for n in NECKWEAR)]
    if not neck:
        return ""
    return (f"At {w['pos']} neck, exactly as on {w['pos']} character sheet and worn the same way: "
            + ", ".join(neck) + ".")


def limb_words(ppl: list, shot: dict, cast: dict) -> str:
    """Each person's arms and hands the engine shows (the guides' joints in the frame and seen), said as a fact:
    with a coat's sides over the arms in the still, the redraw drew a man with no arms (11-11)."""
    nm = names(ppl, cast)
    out = []
    for k, box, ang, post, bdeg, near in ppl:
        if bdeg > 100 or who_of(cast, k).get("noun") == "baby":      # (a swaddled baby's arms are not counted out)
            continue
        j2 = (shot.get("people", {}).get(k) or {}).get("joints2d") or {}
        arms = sum(1 for s in ("l", "r") if any(n in j2 and j2[n][2] for n in (f"lowerarm_{s}", f"hand_{s}")))
        hands = sum(1 for s in ("l", "r") if f"hand_{s}" in j2 and j2[f"hand_{s}"][2])
        if not arms:
            continue
        w = who_of(cast, k)
        who = nm[k][0].upper() + nm[k][1:]
        a = "both of " + w["pos"] + " arms are" if arms == 2 else "one of " + w["pos"] + " arms is"
        h = (", with both hands" if hands == 2 else ", with its hand" if hands == 1 and arms == 1 else
             ", with one hand" if hands == 1 else "")
        out.append(f"{who}: {a} visible in their sleeves{h} in view, as in the engine frame.")
    return " ".join(out)


def any_away(ppl: list) -> bool:
    return any(p[2] >= 115 for p in ppl)


def edit_prompt(kind: str, ppl: list, wear: str, room: str, room_all: bool = False, things: str = "") -> str:
    away = any_away(ppl)
    ident = ("Picture 2 shows who he is: his face, his hair and his clothes"
             + (" (use it for his hair, build and clothes; where he is turned away, keep him turned away exactly "
                "as in Picture 1 and do not show his face)" if away else "") + f": {wear}.")
    return " ".join([
        "Picture 1 is a frame rendered by a game engine. Keep everything about it: the same camera position, lens, "
        "framing and perspective; every person in the same place, at the same size, in the same pose and turned the "
        "same way as in Picture 1; the room's layout unchanged, every wall, window, door, fireplace and piece of "
        "furniture where it is, nothing added, nothing removed, nothing covered.",
        "Change only how it looks: make it a photographed frame from a period film, with real skin and hair, woven "
        "wool and linen with natural folds, real wood, plaster, fabric and brass, the light coming from the same "
        "directions, film grain.",
        SHOT[kind], people_words(ppl), ident,
        room_words(kind, room, room_all) if not things or kind != "wide" else f"{room.split(':')[0]}.", things])


def frame_place(box) -> str:
    cx = (box[0] + box[2]) / 2
    return "on the left" if cx < 0.35 else "on the right" if cx > 0.65 else "in the middle"


PROP_SEEN = 0.3       # share of a free prop's sample points seen in the still
PROP_AREA = 0.004     # share of the frame its box covers
MAX_THINGS = 10       # the biggest things in frame; more words only dilute the prompt


def open_air_words(text: str) -> str:
    """A place in the open said as one: the concept tells every place's "floor" and "ceiling" as a room's; out of
    doors they are the ground and the sky (told of a "stone floor", the redraw laid flagstones on a river bank and
    walled it in, 11-17)."""
    def keep_case(word):
        return lambda m: word.capitalize() if m.group(0)[0].isupper() else word
    return re.sub(r"\bceiling\b", keep_case("sky"), re.sub(r"\bfloor\b", keep_case("ground"), text, flags=re.I),
                  flags=re.I)


def set_words(shot: dict, outdoors: bool = False) -> str:
    """The set's things the engine sees in this frame (guides.py --set), with their place and whether they burn or
    are lit, plus where the daylight comes from. Nothing that is out of frame is named, except the daylight (in a
    room: from a window; out of doors the place's own words say its light)."""
    def area(t):
        b = t["box"]
        return (b[2] - b[0]) * (b[3] - b[1])
    # fixtures when partly seen, lit things, and a free prop (a rug, a picture, a sofa) when most of it is in frame
    # and it covers a fair part of the frame: unnamed, the redraw repainted such things differently in every shot
    th = [t for t in shot.get("things") or [] if t["visible_frac"] >= 0.05 and t["kind"] != "prop" or
          (t.get("lit") and t["visible_frac"] >= 0.02) or
          (t["kind"] == "prop" and t["visible_frac"] >= PROP_SEEN and area(t) >= PROP_AREA)]
    th = [t for t in th if t["name"] != "rug" or t["visible_frac"] >= 0.2]
    # a place on the open ground is no thing to draw: the place's own words say its land ("the land at5 in the
    # middle; the land at7 on the right" went into every wide's words, 11-19)
    th = [t for t in th if t["kind"] != "mark"]
    big = [t for t in th if t.get("large")]                   # large furniture always: never dropped by the cap
    th = big + [t for t in sorted(th, key=area, reverse=True) if not t.get("large")][:max(0, MAX_THINGS - len(big))]
    parts = []
    for t in sorted(th, key=lambda t: (t["box"][0] + t["box"][2]) / 2):
        # only a lit thing whose flame is out of view loses its flame words (null = not a lit thing: keep its look)
        w = t["words"] if t.get("flame_in_view") is not False else t["words"].split(" with ")[0].split(",")[0]
        if t.get("place"):                 # where it stands in the room, the same words in every shot
            w += f", {t['place']},"
        if t["kind"] == "window" and t.get("view"):
            w += f" showing {t['view']}"
        elif t["kind"] == "window" and shot.get("daylight"):
            w += ", bright with " + shot["daylight"] + " outside"
        parts.append(f"{w} {frame_place(t['box'])}")
    out = ("In the frame: " + "; ".join(parts) + ".") if parts else ""
    if shot.get("daylight") and not outdoors and not any(t["kind"] == "window" for t in th):
        out += f" Soft {shot['daylight']} comes from a window out of frame."
    lit = [t for t in th if (t.get("fire") or t.get("lit")) and t.get("flame_in_view") is not False]
    # a fire whose grate is just out of view but whose fireplace shows: lit all the same (a lit source is a fact of
    # the whole scene); with no words the redraw drew the visible fireplace cold in one key, burning in the next
    edge = [t for t in th if t.get("fire") and t.get("flame_in_view") is False]
    for t in edge:
        out += (f" The fire in {t['words'].split(' with ')[0]} at the frame's edge is burning: its warm firelight "
                "glows on the fireplace, the hearth and the floor in front of it.")
    if lit:
        out += " " + " ".join(
            (f"The fire in {t['words'].split(' with ')[0]} burns brightly with real flames, as in Picture 1."
             if t.get("fire") else f"{t['words'].split(',')[0].capitalize()} is lit, its flame burning, as in Picture 1.")
            for t in lit)
    return out.strip()


def room_words(kind: str, room: str, room_all: bool = False) -> str:
    """The room's contents only for a wide shot: given the list for a closer shot, the edit model widened the
    view to show it all (11-11 run a: every medium and close redraw pulled back and rebuilt the room)."""
    if kind == "wide" or room_all:
        return f"The room: {room}"
    return ("Behind him keep exactly the part of the room that Picture 1 shows, at the same scale and as out of "
            "focus as it is there; do not widen the view, do not show more of the room, add nothing to the walls.")


def wear_words(ppl: list, wear: str, wear_back: str | None, cast: dict | None = None, neck: bool = False) -> str:
    """Clothes for the people who show their front; a person turned away (> 100 deg) is given only what shows
    from behind (wear_back), when the run has it: with the full list a strong redraw put the cravat and waistcoat
    on the back of a man seen from behind (11-11, strengths 0.8-0.95). Each person's own clothes from the cast."""
    cast = cast or {}
    nm = names(ppl, cast)
    ws = {p[0]: who_of(cast, p[0]) for p in ppl}
    same = len({(w["noun"], w.get("trigger")) for w in ws.values()}) == 1
    if not cast and not wear_back:
        return f"He wears {wear}." if len(ppl) <= 1 else f"Each wears {wear}."
    out = []
    for k, box, ang, post, bdeg, near in ppl:
        w = ws[k]
        wr, wb = w.get("wear", wear), w.get("wear_back", wear_back)
        who = w["subj"].capitalize() if len(ppl) == 1 else nm[k][0].upper() + nm[k][1:]
        if same and len(ppl) > 1 and not wb:
            return f"Each wears {wr}."
        if not str((wb if wb and max(ang, bdeg) > 100 else wr) or "").strip():
            continue                             # (a creature wears nothing: "It wears ." was said of one)
        if str(wr).lstrip().startswith(";") and not (wb and max(ang, bdeg) > 100):
            out.append(f"{who}: {str(wr).lstrip('; ').strip()}.")      # (nothing worn is named: the look alone)
            continue
        out.append(f"{who} is seen from behind: we see only {wb}." if wb and max(ang, bdeg) > 100
                   else f"{who} wears {wr}.")
        if neck and max(ang, bdeg) <= 100 and w.get("wear"):
            out.append(neck_words(w))
    return " ".join(x for x in out if x)


def frame_open(style: str = "") -> str:
    """A picture's first words: the book's own way of painting when it has one, else a photographed frame. Opened
    as "a photographed frame from a period film" with the book's watercolour said only at the end, every key of a
    watercolour book came out as a painted photograph (12-11). A painted one is said to fill its frame: told only
    its manner, some keys of a film came out as a sheet of paper, the painting fading to white at ragged edges,
    among others painted to every edge (12-26)."""
    sty = (style or "").strip().rstrip(".")
    if not sty:
        return "A photographed frame from a period film."
    return (f"A frame from a period story, painted as {sty[0].lower() + sty[1:]}; real proportions and faces, not a "
            f"cartoon. {FILLS}")


FILLS = "The painting fills the whole frame to every edge: no bare paper, border or unpainted margin."


STANDING = "; standing there"


def room_bare(room: str, cut: str = "") -> str:
    """The place's words without its list of what stands there ("...; standing there: a cradle (...); a bucket"),
    or, with cut and no such list, up to the first cut mark (a room's list after its first colon)."""
    r = room.split(STANDING)[0] if STANDING in room else room.split(cut)[0] if cut else room
    return r.rstrip(" .;")


def image_prompt(kind: str, ppl: list, wear: str, room: str, trigger: str, things: str = "",
                 wear_back: str | None = None, with_body: bool = False, cast: dict | None = None,
                 look: str = "", speaker: str | None = None, shot: dict | None = None, facts: bool = False,
                 outdoors: bool = False, style: str = "") -> str:
    cast = cast or {"*": {"trigger": trigger}}
    return " ".join(x for x in [
        f"{frame_open(style)} "
        f"{beast_shot(ppl, cast, shot, outdoors) or (SHOT_OPEN if outdoors else SHOT)[kind]}",
        people_words(ppl, with_body, cast, speaker, shot),
        limb_words(ppl, shot, cast) if facts and shot else "",
        wear_words(ppl, wear, wear_back, cast, neck=facts and kind != "wide"),
        # (out of doors the place's words are its land, kept whole: cut at their first colon as a room's list is,
        # only "In the open air, <period>" was left of them; what stands there is named by the frame's things)
        # (with none of them in the frame, what stands in the place is not said at all: a close shot of a man, told
        # of the place's boulder, was drawn with a head of rough stone, 11-18)
        # (a room's own list of what stands in it is not said either when none of it is in the frame: told "standing
        # there: a cradle (manger ...)" in a close shot looking away from it, the drawing put an empty manger behind
        # the speaker; the manger in the frame comes with the baby the set laid in it, 12-13)
        (room_bare(room) + "." if outdoors and not things else f"The room: {room_bare(room)}." if not things
         else f"{room_bare(room)}. {things.replace(', as in Picture 1', '')}" if outdoors
         else f"{room_bare(room, ':')}. {things.replace(', as in Picture 1', '')}"),
        look or "Real skin and hair, woven cloth with natural folds, natural light, film grain."] if x)


# 12-13 (user): a key is the engine's frame and the people's LoRAs, and that is all. Told the room's words, its list
# of pieces, its finish, the shot's notes and the room's own drawing beside the frame, the drawing painted what the
# words and the drawing had (an empty manger behind a speaker looking away from it, a second manger, the drawing's
# corner of the room) and not what the frame shows. The frame says what is where; the words say only who.
PLAIN = __import__("os").environ.get("BOOKCASTER_KEYS_PLAIN", "1") != "0"


def held_line(sd: Path, cam: str, ppl: list, cast: dict | None) -> str:
    """One short sentence for each person drawn by their own LoRA who has a thing in the hand in the engine's frame
    (the still's own "things", scene_job; named as the plan names it): "The man holds a tin mug in his hand."
    Not for a thing that is part of the person's own look (their look's words name it: a staff he always leans
    on, the LoRA draws it of itself). Nothing else of the frame is put in words. (12-16: held near the frame without a word, 20 of 30 held things
    outlasted the redraw; the rest were painted as a closed or open hand: nothing said there was a thing.)"""
    if not (sd / "guides" / f"{cam}_mask_things.png").exists():      # (nothing of them shows in this frame)
        return ""
    try:
        shot = next((x for x in json.loads((sd / "result.json").read_text()).get("shots") or []
                     if x.get("name") == cam), {})
        rounds = sorted(sd.glob("spec_round*.json"), key=lambda q: int(q.stem.split("round")[1]))
        c = next((c for c in json.loads(rounds[-1].read_text()).get("cameras") or [] if c.get("name") == cam), {})
    except (OSError, ValueError, IndexError):
        return ""
    called = {(k, x.get("asset")): str(x.get("name") or "").strip()
              for k, xs in (c.get("carried") or {}).items() for x in xs or [] if isinstance(x, dict)}
    nm = names(ppl, cast or {})
    out = []
    for k in [p[0] for p in ppl]:
        w = (cast or {}).get(k) or {}
        got = [called.get((k, t.get("asset"))) for t in shot.get("things") or []
               if t.get("person") == k and t.get("at") not in ("head", "on")]
        look = set(re.findall(r"[a-z]+", f"{w.get('wear') or ''} {w.get('as') or ''}".lower()))
        got = [x for x in dict.fromkeys(x for x in got if x)                    # (named by its last word: what it is)
               if (re.findall(r"[a-z]+", x.lower()) or [""])[-1] not in look]
        if not w.get("lora") or not got:
            continue
        who = nm.get(k, "the person")
        his = {"man": "his", "boy": "his", "woman": "her", "girl": "her"}.get(who_of(cast or {}, k)["noun"], "the")
        things = " and ".join(x if x.lower().split(" ")[0] in ("a", "an", "the") else
                              f"{'an' if x[:1].lower() in 'aeiou' else 'a'} {x}" for x in got)
        out.append(f"{who[0].upper() + who[1:]} holds {things} in {his} hand.")
    return " ".join(out)


def plain_prompt(kind: str, ppl: list, cast: dict | None, speaker: str | None, shot: dict | None,
                 outdoors: bool = False, style: str = "") -> str:
    """The book's way of painting, the shot's size, and who is in it: where each one is, which way they face, what
    they wear (their LoRA's own words). Nothing of the place: the frame shows it."""
    return " ".join(x for x in [
        f"{frame_open(style)} {beast_shot(ppl, cast, shot, outdoors) or (SHOT_OPEN if outdoors else SHOT)[kind]}",
        people_words(ppl, False, cast, speaker, shot),
        wear_words(ppl, "", None, cast)] if x)


FACE_SEEN_DEG = 115          # a head turned less than this from the camera shows its face
FACE_SHEET_HEAD = 0.09       # a face this tall in the frame or taller (crown to chin, of the frame's height) is read


def sheet_ref(w: dict, worn: str | None, with_lora: bool = False) -> str | None:
    """The sheet given as a person's reference picture in a job, or None. Someone drawn by their own LoRA in their
    usual look needs none: the LoRA is their face, build and usual clothes, and every reference picture is paid for
    in each drawing (a job with one took 6.5 s, with two 11.7 s, three 15.3 s, four 19.4 s, and with more than one
    the card had no room to keep the references between steps, 11-19). Their sheet is given when they wear what the
    LoRA never saw (an outfit's own sheet, a sheet of the thing they have on), or when they have no LoRA.
    with_lora: the usual sheet beside the LoRA all the same: asked for the whole run ("sheet_with_lora"), or for
    this person in this shot because their face is turned to the camera and large enough to read (FACE_SHEET_HEAD).
    From her LoRA alone a woman of seventy was drawn as one of fifty in every shot that showed her face; the man
    beside her was himself either way (11-19). Small, turned away or far off, nobody's sheet is paid for."""
    if worn:
        return worn
    if w.get("_outfit_sheet") or not w.get("lora") or with_lora:
        return w.get("sheet")
    return None


def faces(ppl: list, cast: dict) -> list:
    """Each person's face reference (cast "face_ref": a crop of their face from the first accepted close shot,
    facecrop.py) for the people in frame whose face shows: beside the LoRA and the sheet, it holds one face from
    shot to shot where the LoRA alone let a man's face drift between a single and an over-the-shoulder shot."""
    out = []
    for k, box, ang, *_ in ppl:
        f = (cast.get(k) or {}).get("face_ref")
        if f and ang < 115 and f not in out:
            out.append(f)
    return out


def anchor_crops(run: dict, out: Path) -> dict:
    """{thing name: crop path} of each large piece of furniture in the run's room anchor (run "anchor": {"image",
    "scene", "cam"}: an accepted key that shows the room), from the engine's own box of it in that shot. Given as a
    reference wherever that piece is in frame (several anchors: each piece from the one that shows it biggest), they
    hold one look per chair across shots (11-11: the leather chair
    drawn brown in one shot, red in another, button-backed or plain)."""
    anchors = run.get("anchor") or []
    anchors = [anchors] if isinstance(anchors, dict) else anchors
    if not anchors:
        return {}
    from PIL import Image
    best = {}                                  # per piece: the anchor that shows it biggest
    for a in anchors:
        sh = json.loads((Path(a["scene"]) / "truth.json").read_text())["shots"][a["cam"]]
        for t in sh.get("things") or []:
            if not t.get("large") or t["visible_frac"] < 0.3 or t["kind"] == "prop":
                continue
            b = t["box"]
            ar = (b[2] - b[0]) * (b[3] - b[1])
            if ar >= 0.01 and ar > best.get(t["name"], (0,))[0]:
                best[t["name"]] = (ar, a["image"], b)
    d = out / "anchor_crops"
    d.mkdir(parents=True, exist_ok=True)
    res = {}
    for n, (ar, img, b) in best.items():
        im = Image.open(img).convert("RGB")
        W, H = im.size
        p = d / f"{n}.png"
        im.crop((int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H))).save(p)
        res[n] = str(p)
    return res


def light_words(set_dir: str | None) -> str:
    """Where the light comes from, from the set's own facts (setfacts: lit things, a fire, daylight through a window):
    the same sentence for every shot of the set, so the redraw keeps one light and mood across cuts."""
    if not set_dir:
        return ""
    import setfacts
    th = setfacts.things(set_dir)
    src = []
    for t in th:
        if t.get("fire"):
            src.append("the fire in the grate")
        elif t.get("lit"):
            src.append("the " + " ".join(w for i, w in enumerate(t["name"].split("_")) if i == 0 or len(w) > 2))
    day = setfacts.daylight(set_dir)
    if day and any(t["kind"] == "window" for t in th):
        src.append(f"the {day} from the window")
    lst = ", ".join(src[:-1]) + (" and " if len(src) > 1 else "") + (src[-1] if src else "")
    if setfacts.night_in_the_open(set_dir):
        # (a place in the open at night, by the set's own light: nothing of the hour was in a key's words, and a
        # close shot looking down at the engine's pale ground was drawn as a figure on blank paper, 12-26)
        return ("It is night, out of doors, under a dark sky: the ground and the things on it are dark, "
                + (f"lit by {lst} and faint moonlight." if src else "in faint moonlight."))
    if not src:
        return ""
    return (f"The room is lit only by {lst}: pools of light near them, deep shadows in the corners and under the "
            f"furniture, the walls away from the light falling into darkness.")


def blocked_still(run: dict, out: Path, scene: str, cam: str, still: str) -> str:
    """The picture the draw starts from: the engine still, or with "blocked_stills": true its colour-blocked copy
    (detail.py block: each large piece pulled toward its own base colour) when one was made. Off by default."""
    p = out / "detail" / "blocked" / f"{scene}__{cam}.png"
    return str(p) if run.get("blocked_stills") and p.exists() else still


def main():
    run = json.loads(Path(sys.argv[1]).read_text())
    # the room in words is the set's own (its builder wrote them from its pieces and its period kit) unless the
    # run gives its own
    if run.get("set") and (Path(run["set"]) / "spec.json").exists():
        ssp = json.loads((Path(run["set"]) / "spec.json").read_text())
        run.setdefault("set_words", ssp.get("words") or ssp.get("description") or "")
        run.setdefault("room_surfaces", ssp.get("surfaces_words") or "")
        run.setdefault("crowd", ssp.get("crowd") or "")
        run.setdefault("crowd_size", ssp.get("crowd_size") or "")
        # (a place indoors built as a solid world is a room: told "out of doors ... the open land and the sky
        # behind" and "Indoors" in one brief, 11-30)
        run.setdefault("outdoors", bool(ssp.get("world")) and not (ssp.get("world") or {}).get("inside"))
        # (11-26: a made floor in the open, sets/place_build.py open_floor: out of doors, and its floor is a floor.
        # Its set's own words say what is underfoot and overhead)
        run.setdefault("made_floor", bool(ssp.get("open_top")))
    if run.get("outdoors") and not run.get("made_floor"):
        run["room_surfaces"] = open_air_words(run.get("room_surfaces") or "")
    out = Path(run["out"])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(run.get("seed", 7))
    only = set(run.get("only") or [])
    jobs = []
    crops = anchor_crops(run, out)
    for sd in map(Path, run["scenes"]):
        truth = json.loads((sd / "truth.json").read_text())
        res = json.loads((sd / "result.json").read_text())
        room = run["set_words"]
        lights = light_words(run.get("set")) if run.get("light_words") else ""
        for cam, sh in truth["shots"].items():
            sid = f"{sd.name}/{cam}"
            if only and sid not in only:
                continue
            if sh.get("reject"):            # the staging check failed (e.g. the speaker's face is not shown)
                print(f"skip {sid}: {sh['reject']}")
                continue
            kind = kind_of(cam, sh)
            poses = scene_poses(sd)
            ppl = people(sh, poses)
            out_heads = heads_out(res, cam)
            edge = [x for x in ppl if x[0] in out_heads and len(ppl) > 1]
            ppl = [x for x in ppl if x not in edge]
            # (a sliver of someone at the edge is not said: told of a dress at the edge where 1.5% of a woman showed
            # beside a beast's head, the redraw painted the dress over the beast, 11-18)
            seen = seen_share(sd, cam)
            edge = [x for x in edge if seen.get(x[0], 1.0) >= EDGE_MIN]
            seats = seats_of(ppl, sh)
            base = {"scene": sd.name, "cam": cam, "kind": kind, "still": sh["still"],
                    "people": [{"key": k, "box": b, "head_to_camera_deg": a, "posture": q, "body_to_camera_deg": bd,
                                "nearer_shoulder": ns} for k, b, a, q, bd, ns in ppl]}
            if run["method"] == "edit":
                jobs.append({"id": f"{sd.name}__{cam}", "prompt": edit_prompt(kind, ppl, run["wear"], room, run.get("room_all", False),
                                                     set_words(sh) if run.get("set_facts") else "", run.get("wear_back"),
                                                run.get("body_words", False)),
                             "images": [sh["still"], run["sheet"]], "seed": seed,
                             "path": str(out / f"{sd.name}__{cam}.png"), "size": [1152, 640], "_meta": base})
            else:
                g = sd / "guides"
                n = max(1, len(ppl))
                lw = float((run.get("lora_w") or {}).get(str(min(n, 2)), 0.8 if n == 1 else 0.63))
                cast = run.get("cast") or {}
                cast = {k: (dict(v, seat=seats[k]) if k in seats else v) for k, v in cast.items()}
                on_head = head_things(sd, cam)
                for k, wv in scene_wear(sd).items():       # this scene's wardrobe on top of the cast's
                    if k in cast:
                        c2 = dict(cast[k])
                        # a wardrobe variant (the book's change of clothes): its own outfit words and sheet in place
                        # of the usual ones (the figure wears that outfit; added on top, the usual clothes were said too)
                        if wv.get("wear_set"):
                            c2["wear"] = wv["wear_set"]
                            if wv.get("wear_back_set"):
                                c2["wear_back"] = wv["wear_back_set"]
                                c2["back_detail"] = wv["wear_back_set"].split(" and the back of ")[0]
                        if wv.get("worn_sheet"):           # (its sheet, not another of the person's worn sheets)
                            c2["sheet"], c2["worn_sheets"] = wv["worn_sheet"], {}
                            c2["_outfit_sheet"] = True     # (an outfit's own sheet: a reference their LoRA has not)
                        # hair, facial hair, missing layers: the built figure's own facts (library entry), never
                        # a hand-written cast line (one said "dark brown-black" of a figure built black and grey)
                        # one fixed wording from the entry's facts in every key (the text is the fact; the hair check
                        # holds the keys together against the person's median and re-draws outliers)
                        # (a stand-in figure's hair is not this person's: their own sheet and words say theirs)
                        lw_, miss = ("", []) if c2.get("stand_in") else look_words(
                            entry_facts(wv.get("id")), "her" if c2.get("noun") in ("woman", "girl") else "his",
                            covered=bool(on_head.get(k)))
                        if not c2.get("stand_in") and c2.get("as") and entry_whole(wv.get("id")):
                            lw_, miss = c2["as"], []       # (a whole figure: the book's own words for the person)
                        if wv.get("face_covered") and lw_:   # (no face's words for a face behind a veil: age and hair only)
                            lw_ = ", ".join(x for x in lw_.split(",") if not re.search(
                                r"\b(face|eyes?|nose|mouth|lips|cheeks?|brows?|complexion|skin|expression)\b", x, re.I))
                        if on_head.get(k):   # (said with the person, before the place and the shot)
                            c2["wear"] = (c2.get("wear", "") + "; on the head, worn over the hair and covering it: "
                                          + ", ".join(on_head[k]))
                        if lw_:
                            c2["wear"] = c2.get("wear", "") + "; " + lw_
                        if miss:
                            print(f"{sd.name} {k} ({wv.get('id')}): no entry facts for {', '.join(miss)}")
                        if wv.get("wear_add"):
                            c2["wear"] = c2.get("wear", "") + "; " + wv["wear_add"]
                        if wv.get("face_covered"):
                            # (the face behind a veil: no face reference, none of the face's own words, the veil said
                            # over it, and the person's LoRA lighter; Helen's veiled keys were drawn bare-faced from
                            # "face covered by a thick black veil; ... pale and haggard face, wide fearful eyes", 12-10)
                            c2.pop("face_ref", None)
                            c2["face_covered"] = True
                            c2["lora_w"] = min(float(c2.get("lora_w") or 1.0), VEILED_LORA_W)
                            pos_ = "her" if c2.get("noun") in ("woman", "girl") else "his"
                            c2["wear"] = (c2.get("wear", "") + f"; the veil hangs down over {pos_} whole face to below "
                                          f"the chin, {pos_} features only dimly seen through the dark cloth")
                        cast[k] = c2
                worn_now = cam_wears(sd, cam)
                beside = crowd_in_view(res, cam, run.get("set")) if ppl and kind != "close" else 0
                if cast:          # each person's own LoRA on their own region; their sheets as references
                    loras, sheets = [], []
                    for k, b, *rest_ in ppl:
                        w = who_of(cast, k)
                        j2_ = (sh["people"].get(k) or {}).get("joints2d") or {}
                        hh_ = (j2_["chin"][1] - j2_["head_top"][1]) if "chin" in j2_ and "head_top" in j2_ else None
                        face_big = (rest_[0] if rest_ else 0) < FACE_SEEN_DEG and (
                            hh_ >= FACE_SHEET_HEAD if hh_ is not None else (b[3] - b[1]) >= 0.6)
                        if w.get("lora"):
                            pad = run.get("lora_pad", 0.06)
                            reg = (sh["people"].get(k) or {}).get("region")
                            if beside:      # (the place's own people stand in the frame: the look stays on its owner)
                                area = [max(0.0, b[0] - pad), max(0.0, b[1] - pad), min(1.0, b[2] + pad),
                                        min(1.0, b[3] + pad)]
                            elif len(ppl) <= 1:
                                area = [0.0, 0.0, 1.0, 1.0]
                            elif run.get("regions") and reg and Path(reg).exists():
                                area = reg      # the person's own region: nearer them than anyone else (guides.py)
                            else:
                                area = [max(0.0, b[0] - pad), max(0.0, b[1] - pad), min(1.0, b[2] + pad),
                                        min(1.0, b[3] + pad)]
                            j2 = (sh["people"].get(k) or {}).get("joints2d") or {}
                            hh = (j2["chin"][1] - j2["head_top"][1]) if "chin" in j2 and "head_top" in j2 else None
                            loras.append([w["lora"], float(w.get("lora_w", lora_by_head(lw, run, hh, len(ppl)))), area])
                        # (wearing something the book has a sheet of them in, that sheet is their reference here:
                        # told in words alone that a pilot had his helmet on, no key drew it, 11-15)
                        ws = sheet_ref(w, worn_sheet(w, worn_now.get(k)), bool(run.get("sheet_with_lora")) or face_big)
                        if ws and ws not in sheets:
                            sheets.append(ws)
                else:
                    loras, sheets = [[run["lora"], lw, [0.0, 0.0, 1.0, 1.0]]], [run["sheet"]]
                for st, seed in [(a, b) for a in run.get("strengths", [0.7]) for b in (run.get("seeds") or [seed])]:
                    tag = f"__s{int(round(st * 100))}" + (f"__r{seed}" if run.get("seeds") else "")
                    j = {"id": f"{sd.name}__{cam}{tag}",
                         "prompt": plain_prompt(kind, ppl, cast or None, sh.get("speaker"), sh,
                                                run.get("outdoors", False), run.get("style", ""))
                         + beside_words(beside, run.get("crowd"), len(ppl))
                         + (" " + held_line(sd, cam, ppl, cast)).rstrip() if PLAIN else
                         image_prompt(kind, ppl, run.get("wear", ""), room, run.get("trigger", ""),
                                                set_words(sh, run.get("outdoors", False)) if run.get("set_facts")
                                                else "", run.get("wear_back"), run.get("body_words", False), cast or None,
                                                " ".join(x for x in (run.get("room_surfaces", ""), lights,
                                                                     run.get("look", "")) if x),
                                                sh.get("speaker"), sh, run.get("facts", False),
                                                run.get("outdoors", False), run.get("style", "")) + edge_words(edge, cast)
                         # (a close shot of a person has their face and nothing of the place: told of the thing
                         # they look at, the drawing put it on their head, a shimmering stone as a glow in the hair)
                         + setting_words(sd, cam, face_only=kind == "close" and bool(ppl))
                         + (beside_words(beside, run.get("crowd"), len(ppl)) or
                            crowd_words(run.get("crowd"), kind, run.get("crowd_size") or ""))
                         + facing_to_words(sd, ppl, cast) + wears_words(sd, cam, ppl, cast) + laid_words(sd, cam, ppl)
                         + holds_words(sd, cam, ppl, cast, kind),
                         "seed": seed, "path": str(out / f"{sd.name}__{cam}{tag}.png"),
                         "size": [1152, 640], "refs": sheets + faces(ppl, cast) if PLAIN else
                         sheets + faces(ppl, cast) + list(run.get("extra_refs") or [])
                         + [crops[t["name"]] for t in sorted(sh.get("things") or [], key=lambda t: -t.get("mask_area", 0))
                            if t["name"] in crops and t.get("mask")][:run.get("max_piece_refs", 2)],
                         "loras": loras,
                         "init": {"image": blocked_still(run, out, sd.name, cam, sh["still"]), "strength": st},
                         "_meta": dict(base, strength=st, seed=seed)}
                    dw = directed_words(sd, cam)
                    if dw:
                        j["prompt"] = dw + " " + j["prompt"]
                    free_ = not ppl and drawn_free(sd, cam)
                    if free_:
                        j["init"]["image"] = free_start(run, sh["still"])
                        mw = moment_words(sd, cam)
                        if mw:                   # what happens in it leads, and the picture holds it less
                            j["prompt"] = mw + " " + j["prompt"]
                            j["init"]["strength"] = max(st, FREE_STRENGTH)
                    cl = run.get("controls") or ([run["control"]] if run.get("control") else [])
                    pics = {"depth": "depth", "pose": "pose", "canny": "lines"}
                    soft = soft_heads(g, cam, sh.get("people"), run.get("soft_heads") or "heads") if ppl else None
                    cj = [{"image": soft if soft and c["type"] == "depth" else str(g / f"{cam}_{pics[c['type']]}.png"),
                           "type": c["type"],
                           "scale": c.get("scale", 0.8), "end": c.get("end", 1.0), "prepared": True}
                          for c in cl if (g / f"{cam}_{pics[c['type']]}.png").exists()]
                    if cj and not free_:
                        j["control"] = cj[0] if len(cj) == 1 else cj
                    if run.get("mask_people") and ppl:      # people redrawn harder than the room
                        mk = run.get("mask_people") if isinstance(run.get("mask_people"), str) else "people"
                        j["init"]["mask"] = str(g / f"{cam}_mask_{mk}.png")
                        j["init"]["strength_bg"] = run.get("strength_bg", 0.6)
                    tk = g / f"{cam}_mask_things.png"
                    if tk.exists() and not free_:           # what is held or worn stays near the frame's own
                        j["init"]["keep"] = {"mask": str(tk), "strength": THINGS_ST}
                    if dw and not free_:
                        # a shot directed by hand may show what the set has no piece for (a figure in the sky, a
                        # look on a face): its background follows the maker's words further than the engine's
                        # frame, and the frame's shapes hold it only for the first part of the drawing
                        if "strength_bg" in j["init"]:
                            j["init"]["strength_bg"] = max(j["init"]["strength_bg"], DIRECTED_BG)
                        for c in ([j["control"]] if isinstance(j.get("control"), dict) else j.get("control") or []):
                            c["end"] = min(c.get("end", 1.0), DIRECTED_HOLD)
                    jobs.append(j)
    if run["method"] == "edit":
        p = out / "edit_jobs.json"
        p.write_text(json.dumps(jobs, indent=1))
    else:
        p = out / "image_jobs.jsonl"
        p.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (out / "meta.json").write_text(json.dumps({j["id"]: dict(j["_meta"], prompt=j["prompt"]) for j in jobs}, indent=1))
    print(p, len(jobs))


if __name__ == "__main__":
    main()
