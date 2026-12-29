"""A book's shot plan to engine-staged keyframes, every place of it, in one command.

    python tools/assets/story_keys.py PLAN.json BOOK_DIR WORK_DIR KEYS_DIR [--prefix ID] [--only PLACE ...]
                                      [--from STEP] [--until STEP] [--redo STEP|PLACE:STEP ...] [--jobs N]
                                      [--metahuman]

PLAN.json is the shots flow's plan ({shot id: [shot, ...]}), BOOK_DIR the book's folder (its work/video holds the
look sheet, the cast's reference sheets and LoRAs, the places' concept pictures, and the narration's timeline).
For every place of the plan, in the order the story reaches it, the steps below run in order; each writes a marker
in WORK_DIR/<place>/ when it is done, so a second run takes up where the first stopped:

  shots     the place's shot ids and name                                   (this file)
  spec      the place spec, by the directing model                          (scenes/place_spec.py)
  concept   the place's concept picture read into facts                     (scenes/concept.py)
  pieces    the pieces the library lacks, and the view outside              (sets/place_build.py, places/generate.py)
  set       the set spec and its engine level                               (sets/place_build.py, sets/build_set.py)
  cast      each person's figure, their seated and lying stances in the set (img3d/cast_char.py)
  pass      the plan's staging gaps asked, the scene specs written          (scenes/staging_pass.py, from_plan.py)
  stage     every scene group staged in the engine                          (scenes/speakers.py)
  redraw    guides, the redraw, its checks, one re-draw, the pick           (redraw/*.py)
  keys      the accepted keys and their people facts into KEYS_DIR          (scenes/shot_people.py)
  drawn     (off unless --until drawn; 11-17: engine keys for everything) shots left keyless, drawn from the plan

--approve [PLACE ...] keeps a place as it stands and marks it approved: no step of it runs again until --unlock
PLACE names it; --drift tells what the rules as they now are would move in each approved place (the planner alone, no
card); --restore PLACE [--tag T] puts a kept state back; every place made again is kept first (place_keep.py).

--jobs N works N places at once (their GPU work queues on the line by device; the steps that write the shared
library run one place at a time). --redo takes a step for every place or PLACE_SLUG:STEP for one. After the pass
step the place's scenes are checked before any GPU work (scenes/preflight.py; told in the log, nothing stopped); a
step past three times its usual time is told in the log, and one scene's staging is stopped at 25 minutes; a place
left with shots without a key has only those shots' scenes staged and drawn again.

All GPU work goes through the line (run_asset.py --line-cmd); nothing here decides how anything looks. WORK_DIR's
places.json ({place name: {"slug", "set"}}) and cast.json ({person: figure id}) are written on the first run and
read after (a place or a figure made earlier is named there and is not made again).
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import place_keep as PK  # noqa: E402
sys.path.insert(0, str(HERE / "scenes"))
import creature as CRE  # noqa: E402
import wardrobe as WD  # noqa: E402

def askew(t: dict) -> bool:
    """A fitted thing at a wall that stands out of square with it (by more than 15 degrees) and is no flat thing
    on it: its drawing is asked whether it is built into that wall (a fireplace turned to fill its outline)."""
    if not t.get("at_wall") or t.get("flat") or t.get("_on_wall"):
        return False
    a = float(t.get("yaw_deg") or 0.0) % 90.0
    return min(a, 90.0 - a) > 15.0


def not_made(gen_log) -> set | None:
    """The kinds of the pieces a place's piece generator could not make, from the report that ends its log (a list
    of {"kind", "ok", "why"}); None when the log holds none to read (then every piece is asked, as before)."""
    try:
        t = Path(gen_log).read_text()
        rep = json.loads(t[t.rindex("\n[\n"):])
        return {str(r.get("kind")) for r in rep if isinstance(r, dict) and not r.get("ok")}
    except (OSError, ValueError):
        return None


STAGE_SCENE_CHARS = 3000   # how much of a place's shots' own words the director reads to lay its room out
HELD_FROM_M = 0.2          # a thing fitted this far off the floor: its drawing is asked what holds it up
STEPS = ["shots", "spec", "concept", "pieces", "set", "cast", "pass", "stage", "redraw", "keys", "drawn"]
# a step's rule number, raised when what the step writes changes (done(): an unfinished place runs it again)
STEP_RULE = {"spec": 5}
# the person's file each step's result is made of: a step done before that file was last written is not done
PERSON_OF_STEP = {"cast": "sheet", "redraw": "lora", "drawn": "lora"}
# a figure whose build failed is not tried again unasked (a build is long), until the rules it failed under change:
# its FAILED mark holds the gates' measures for this person (11-26: a child's figure failed a gate that was then put
# right for children, and the old mark would have kept it out of every later run)
def figure_rules(look: str) -> str:
    """The figure gates' measures that depend on the person, as the builder would apply them now."""
    sys.path.insert(0, str(HERE / "img3d"))
    import cast_char as CC
    import mesh_gate as MG
    # (the arm's own root is a measure since 12-15: a figure refused before it is tried again once)
    return f"armpit {CC.child_armpit(look)} near {CC.GATE_NEAR} root {MG.ROOT_MAX}"


def fail_mark(w: Path, look: str) -> None:
    (Path(w) / "FAILED").write_text(f"{time.strftime('%F %T')} | {figure_rules(look)}")


def failed_before(w: Path, look: str) -> bool:
    """The figure built in `w` failed under the rules as they are now for this person. (A mark without its measures
    is from before they were kept: it failed under a grown person's.)"""
    try:
        got = (Path(w) / "FAILED").read_text()
    except OSError:
        return False
    return (got.split("|", 1)[1].strip() if "|" in got else "armpit 0.7") == figure_rules(look)


DRAW_STEPS = ("redraw", "keys")          # the drawing phase: run for every place together, after the staging (run())
PY = sys.executable
RA = [PY, str(HERE / "run_asset.py")]
LAB = C.UE_HOME / "lab"
# the redraw's two card scripts and its pose model (the line's image station runs them)
IMAGE_SH = Path(os.environ.get("STORY_IMAGE_SH", LAB / "redraw4" / "figs" / "run_image.sh"))
COUNT_SH = Path(os.environ.get("STORY_COUNT_SH", HERE / "redraw" / "count.sh"))   # (the repo's own, 12-14)
CHECK_SH = Path(os.environ.get("STORY_CHECK_SH", LAB / "redraw5" / "check.sh"))
POSE_MODEL = Path(os.environ.get("STORY_POSE_MODEL", LAB / "redraw5" / "models" / "rtmw_x_256x192.pt"))
CARD_SH = HERE / "orbit" / "card.sh"
IMAGE_PY = Path(os.environ.get("STORY_IMAGE_PY", Path.home() / "tts-ab" / ".venv-qwenimage" / "bin" / "python"))
# the cards the keys are drawn on, each with the line's station and job kind that hold it: the image card, and the
# engine's (a command there borrows it: the editor unloads, line.py). The drawing is its own phase after every
# place is staged, so the engine has no work then and both cards draw (run())
# the checks: "igpu" = on the iGPU beside the drawing, each picture as it lands (the cards never stop drawing to
# check); "cards" = on the drawing cards after each round of drawing
CHECK_ON = os.environ.get("STORY_CHECK_ON", "igpu")
IGPU_PY = Path(os.environ.get("STORY_IGPU_PY", Path.home() / "tts-ab" / ".venv-charlora-igpu" / "bin" / "python"))
DRAW_MIND_S = float(os.environ.get("STORY_DRAW_MIND_S", "5"))  # how often the drawers' logs are read for failed pictures
FOLLOW_S = float(os.environ.get("STORY_FOLLOW_S", "120"))    # a picture not landed this long after the last: not drawn
DRAW_CARDS = [c for c in os.environ.get("STORY_DRAW_CARDS", "05,65").split(",") if c.strip()]
CARD_LINE = {os.environ.get("ASSETS_BLENDER_CARD", "05"): ("image", "refs"),
             os.environ.get("ASSETS_UE_CARD", "65"): ("engine", "refs")}
GUIDES_PY = Path(os.environ.get("STORY_GUIDES_PY", Path.home() / "tts-ab" / ".venv-hyworld" / "bin" / "python"))
# the drawing card the engine does not hold: a place's keys are drawn on it while the place is still being staged
# (class Early; "" or STORY_EARLY=0: every key waits for the drawing phase)
EARLY_CARD = next((c for c in DRAW_CARDS if c != os.environ.get("ASSETS_UE_CARD", "65")), "") \
    if os.environ.get("STORY_EARLY", "1") != "0" else ""


def _venv_py() -> Path:
    """The pipeline's own interpreter: the checkout's .venv, or the main checkout's when this is a worktree."""
    if os.environ.get("STORY_VENV_PY"):
        return Path(os.environ["STORY_VENV_PY"])
    own = HERE.parents[1] / ".venv" / "bin" / "python"
    if own.exists():
        return own
    r = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--git-common-dir"], capture_output=True, text=True)
    return Path(r.stdout.strip()).resolve().parent / ".venv" / "bin" / "python"


VENV_PY = _venv_py()
LLM_UP = ("import sys; sys.path.insert(0, '.'); from tts_reader import animate; animate.igpu('strata')")
REDRAW = {"seed": 7, "method": "image", "strengths": [0.8], "control": {"type": "depth", "scale": 0.8, "end": 1.0},
          "set_facts": True, "mask_people": "tiered", "strength_bg": 0.5, "body_words": True, "light_words": True,
          "facts": True, "regions": True, "seeds": [7], "max_piece_refs": 2,
          # each person's usual sheet as a reference beside their LoRA (the user's call, 11-19: the sheets hold the
          # characters; drawn from her LoRA alone a woman of seventy came out fifty). STORY_SHEETS=0: only where a
          # face is large in the frame or the outfit is one the LoRA never saw (redraw.sheet_ref), twice as fast
          "sheet_with_lora": os.environ.get("STORY_SHEETS", "1") != "0"}


STYLE_CONTENT = re.compile(r"\b(cathedral|church|chapel|temple|castle|spire|arch\w*|stone|iron|window|sky|skies|"
                           r"candle\w*|ruins?|tower)\b", re.I)


STYLE_SKY = re.compile(r"\b(sky|skies|storm\w*|cloud\w*|mist\w*|fog\w*|rain\w*|snow\w*|overcast|dusk|dawn|"
                       r"twilight|night|moon\w*|sun\w*)\b", re.I)


def key_style(style: str, open_air: bool = False) -> str:
    """A book's art style as a key is told it: its way of painting only (as shot_flow._key_style), its clauses that
    name things to draw left out. Told the style whole, "moody stormy skies", a key of the inside of a forge had a
    storm sky for its back wall (11-18)."""
    head, _, rest = (style or "").strip().partition(":")
    head = re.sub(r"(?i)\b(gothic|baroque|romanesque|victorian|byzantine|rococo|renaissance|medieval)\b\s*", "", head)
    # (in the open air the style's own sky and weather stay: without them a river bank was drawn under a blank
    # white noon in a book of storm skies, 11-18; a room has no sky to draw)
    keep = [re.sub(r"(?i)\bgothic\s*", "", c).strip().rstrip(".") for c in rest.split(",") if c.strip()
            and (not STYLE_CONTENT.search(c) or (open_air and STYLE_SKY.search(c)
                                                 and not STYLE_CONTENT.search(STYLE_SKY.sub("", c))))]
    return (head.strip(" ,.") + (": " + ", ".join(keep) if keep else "")).rstrip(".") + "." if head.strip() else ""


UPRIGHT_RX = r"\b(mast|post|pillar|column|stanchion|upright|pole)s?\b"   # a structural upright, by its look's head
UPRIGHT_THROUGH_RX = r"\b(through|ceiling|deck above|to the deck|keel to|floor to|overhead)\b"
UPRIGHT_PLAIN_RX = r"\bmasts?\b"   # ... always a plain timber, whatever cut of the drawing it has
UPRIGHT_HEAD_WORDS = 3     # ... among the first words of its look
UPRIGHT_H_M = 2.4          # ... its height when nothing says it
UPRIGHT_D_M = (0.18, 0.45) # ... and how thick, at least and at most
UPRIGHT_MATS = ((r"\biron\b|\bsteel\b|\bmetal\b", "iron"), (r"\bstone\b|\bmarble\b", "stone"),
                (r"\bdark\b|\boak\b|\btarred\b", "dark_timber"))
SHEET_LAND_READ = 3         # how a sheet's land is read (concept.read_land): a sheet read another way is read again
PLAIN_POLE_K = 2.5         # a plain solid this many times taller than it is wide either way: a round timber


def plain_next(have: dict, bad: dict) -> list:
    """The pieces a set check finds unlike their drawing that were already given their remake (they are in the kept
    looks, world_sheet_looks.json) and are not plain yet: the ones to stand as plain solids from the next build."""
    done = set(have.get("_plain") or [])
    return sorted(k for k in bad if not str(k).startswith("_") and k in have and k not in done)


def plain_parts(size_m: list, colour=None) -> list:
    """A thing the shape model does not make, as a plain solid of its measured size in its drawn colour: a round
    timber when it stands far taller than wide, else a box."""
    w, dp, h = (round(max(float(v), 0.02), 2) for v in size_m[:3])
    c = {"color": colour} if re.fullmatch(r"#[0-9a-fA-F]{6}", str(colour or "")) else {}
    if h >= PLAIN_POLE_K * max(w, dp):
        return [{"shape": "pole", "name": "plain", "from": [0.0, 0.0, 0.0], "to": [0.0, 0.0, h],
                 "diameter_m": round((w + dp) / 2, 2), "material": "timber", **c}]
    return [{"shape": "box", "name": "plain", "at": [0.0, 0.0, 0.0], "size_m": [w, dp, h], "yaw_deg": 0,
             "material": "timber", **c}]


REAL_PROPS = os.environ.get("STORY_SOLID_PIECES", "0") != "1"    # a place's things: real props, else plain solids
SHEET_BG_INSIDE = 0.65           # ... and of such a world indoors
FACES_ST, FACES_BG = 0.92, 0.6     # ... and its keys under the "faces" mask: the white and black of guides.py FACES
LINES_BG, LINES_SCALE = 0.8, 0.5   # ... its land's share and the outlines' hold in the open (STORY_KEYS_LINES=0: off)
SHEET_BG = 0.56                  # ... of a world written from its own drawn sheet: the sheet is the keys' reference
                                 # and the engine's plain solids are painted over as it shows them (user, 11-29).
                                 # (At 0.5 a ship's deck and a harbour kept the engine's photographic finish under
                                 # gouache and watercolour styles, every key a photo with painted people, 12-14)
ROOM_BG = 0.3                    # how far a room's background may be redrawn from the engine's frame



def sheet_kept(png: Path, js: Path, redraw: bool) -> bool:
    """Whether a place's drawn sheet stands as it is: drawn and read before, and not asked to be drawn again."""
    return not redraw and Path(png).exists() and Path(js).exists()


_THINGS_LOCK = __import__("threading").Lock()


def thing_key(what: str) -> str:
    """A carried thing's name as the book knows it: "his mug", "a mug" and "Mug" are the mug."""
    return re.sub(r"^(?:a|an|the|his|her|their|its|my|your|our)\s+", "", re.sub(r"\s+", " ", str(what).strip().lower()))


def book_things(file: Path, whats: list, pcs: list) -> list:
    """The pieces to make for a place's carried things, each with the look and size the book's first place gave
    that thing. (12-25: every place wrote its own words for a thing in a hand and each had its own object made:
    one song's lantern was a red barrel lantern on the harbour, a white tin drum on the deck and a brass one in
    the last shots, and the mug changed between the deck and the cabin. A thing someone carries from place to place
    is one thing.) `file`: the book's {name: {"look", "longest_m"}}, added to here; places worked side by side
    take turns at it."""
    with _THINGS_LOCK:
        try:
            have = json.loads(file.read_text())
        except (OSError, ValueError):
            have = {}
        out, new = [], False
        for what, p in zip(whats, pcs):
            k = thing_key(what)
            if isinstance(have.get(k), dict) and have[k].get("look"):
                p = dict(p, look=have[k]["look"], longest_m=have[k].get("longest_m") or p["longest_m"])
            else:
                have[k], new = {"look": p["look"], "longest_m": p["longest_m"]}, True
            out.append(p)
        if new:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(have, indent=1))
        return out


def log(m):
    print(f"[story {time.strftime('%H:%M:%S')}] {m}", flush=True)


def slug_of(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]


def sh(argv, logf: Path | None = None, env=None, cwd=None, limit_s: float | None = None) -> int:
    """One command, its output to logf. limit_s: stopped (with its children) when it runs longer, -> 124."""
    e = dict(os.environ, ASSETS_LINE_CLIENT=str(HERE / "run_asset.py"), STORY_VENV_PY=str(VENV_PY), **(env or {}))
    f = open(logf, "a") if logf else None
    try:
        p = subprocess.Popen([str(a) for a in argv], stdout=f, stderr=subprocess.STDOUT if f else None, env=e, cwd=cwd,
                             start_new_session=bool(limit_s))
        try:
            return p.wait(timeout=limit_s)
        except subprocess.TimeoutExpired:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
            return 124
    finally:
        if f:
            f.close()


# How long a step usually runs, as (seconds, seconds per shot): a step past OVER_TIMES its usual time is said so in
# the log, again each time that long passes (a place's staging ran three hours where thirteen minutes were usual,
# on the CPU with every card idle, and nothing said so, 11-19). The waits of a shared line are in these times, so a
# step is told of, not stopped; a scene's own staging, which waits on nothing, is stopped at GROUP_MAX_S.
STEP_USUAL_S = {"shots": (60, 0), "spec": (600, 20), "concept": (600, 0), "pieces": (1500, 0), "set": (300, 0),
                "cast": (900, 0), "pass": (600, 30), "stage": (240, 40), "redraw": (420, 45), "keys": (120, 5),
                "drawn": (600, 60)}
OVER_TIMES = 3.0
GROUP_MAX_S = 1500.0         # one scene group's staging (speakers.py: its rounds are seconds each)


def over_time(step: str, shots: int, ran_s: float) -> bool:
    """Whether a step has run past OVER_TIMES its usual time for this many shots."""
    a, b = STEP_USUAL_S.get(step, (600, 0))
    return ran_s > OVER_TIMES * (a + b * shots)



def staging_miss(st: dict) -> list:
    """What a shot's kept staging missed, from its row of a scene group's report (speakers.json): nothing when it
    passed; what its last-resort wide itself misses when that was taken (it is another picture than the tries
    before it); else the kept try's misses, else the last try's."""
    if not st or st.get("ok"):
        return []
    lb = st.get("least_bad") or {}
    if lb.get("fallback") and "before" in lb:
        return list(map(str, lb.get("misses") or []))
    return list(map(str, lb.get("misses") or (st.get("history") or [{}])[-1].get("why") or st.get("why") or []))

def hair_lost(w: Path) -> bool:
    """Whether the model a figure was built from had faces left out as glass (img3d/inner_wall.py: its report in the
    model's log). The generator gives hair's wisps a clear texture as it does a pane; before a figure's models
    were shaped with --no-glass their hair went with the panes, and a woman drawn with dark hair stood bald (12-08)."""
    w = Path(w)
    ch = w / "w" / "choices.json" if (w / "w" / "choices.json").exists() else w / "choices.json"
    try:
        dr = [d for d in (json.loads(ch.read_text()).get("gate") or {}).get("drawings") or []
              if Path(d["file"]).with_suffix(".glb").exists()]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    used = [d for d in dr if d.get("shaped_as_best")] or [d for d in dr if d.get("pass")][:1] or dr
    for d in used:
        try:
            rows = [x for x in Path(d["file"]).with_suffix(".log").read_text().splitlines() if x.startswith("INNER_WALL {")]
            if rows and int(json.loads(rows[-1][11:]).get("glass") or 0) > 0:
                return True
        except (OSError, ValueError):
            continue
    return False


def shots_listed(f: Path, ids: list) -> bool:
    """Whether the place's shot list on disk is exactly these shots, in this order."""
    f = Path(f)
    return f.exists() and f.read_text().split() == [str(i) for i in ids]


LYING = re.compile(r"\b(?:lying|lies|lie|lay|laid|reclin\w*|sprawl\w*|asleep|in bed)\b", re.I)


def lying_pose(pose) -> bool:
    """The plan's posture words say the person lies: as words ("standing, leaning slightly forward" has "ly" in
    "slightly", and the sitting room was given a bed beside its fireplace chair, 12-10)."""
    return bool(LYING.search(str(pose or "")))


def newest_keys(keys: Path, shots: list) -> int:
    """Each shot's key in this plan's folder made the place's newest: a plan's keys are copied in only when its place
    is drawn, and each stretch of a chapter has its own plan and folder (engine_keys/<plan>), so a place drawn for
    one stretch left another stretch's folder with its older keys (a render of 2:10-5:00 after the keys of 0-5:00
    were drawn again used the night before's, and 12 shots that had no key there were held stills, 12-10).
    The newest picture of the shot in any sibling folder, with its facts, replaces an older or missing one."""
    n = 0
    for sid in shots:
        mine = keys / f"{sid}_s0.png"
        cand = [q for q in keys.parent.glob(f"*/{sid}_s0.png") if q.parent != keys]
        best = max(cand, key=lambda q: q.stat().st_mtime, default=None)
        if best is None or (mine.exists() and mine.stat().st_mtime >= best.stat().st_mtime):
            continue
        # (stamped now, not with its own time: a clip made since from the older key is older than it, so the video
        # makes that clip again)
        shutil.copy(best, mine)
        for ext in (".shot_facts.json", ".shot_facts.txt"):
            f = best.parent / f"{sid}{ext}"
            if f.exists():
                shutil.copy2(f, keys / f.name)
        n += 1
    return n


class Watch:
    """Tells the log when a running step is past its usual time (a thread; with: around the step)."""
    def __init__(self, what: str, step: str, shots: int, every_s: float = 30.0):
        import threading
        self.what, self.step, self.shots, self.every = what, step, shots, every_s
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.told = 0

    def _run(self):
        t0 = time.time()
        a, b = STEP_USUAL_S.get(self.step, (600, 0))
        usual = a + b * self.shots
        while not self.stop.wait(self.every):
            ran = time.time() - t0
            if ran > OVER_TIMES * usual * (self.told + 1):
                self.told += 1
                log(f"{self.what}: {self.step} OVER TIME: running {ran / 60:.0f} min, usual about {usual / 60:.0f} min")

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()


def line(station: str, kind: str, jid: str, logf: Path, cmd: list, env=None) -> int:
    """One job on the line; a full line (75) is waited out."""
    while True:
        rc = sh(RA + ["--line-cmd", station, kind, "--id", jid, "--log", logf, "--"] + cmd, logf.with_suffix(".line.log"), env)
        if rc != 75:
            return rc
        time.sleep(30)


SURFACE_REV = 2                  # raised when a room's surfaces are drawn another way (each sheet's are drawn again)
SURFACE_NAMES = {"wall": "walls", "floor": "floor"}
ROOM_SURFACE_REV = {"wall": 2, "floor": 3}   # a room's wall and floor each drawn again when its own words change
#   (floor 3, 12-26: a floor's covering is the floor. Told "no straw", a stable whose drawing strews its earth floor
#   with straw stood on bare sand: the drawing's floor was the one thing of the room its set did not have)


def surface_prompt(part: str, said: str) -> str:
    """The words a room's wall or floor is drawn alone by, the room's drawing beside them as the reference."""
    what = SURFACE_NAMES[part]
    said = re.sub(r"\s+", " ", str(said or "")).strip().rstrip(".")
    return (f"The surface of the {what} of the room in the reference picture, alone: a flat view of about two metres "
            f"of that same surface{' (' + said + ')' if said else ''}, seen straight on, filling the whole frame "
            f"edge to edge. The same material, the same colours and as dark as the {what} are in the reference "
            f"picture, evenly lit, as light at its edges as in its middle. Only that surface. What lies strewn or "
            f"spread all over it as part of it in the reference picture belongs to it, and is drawn spread as "
            f"evenly over the whole frame; nothing stands or lies on it or before it as a thing of its own: no rug, "
            f"no carpet, no mat, no furniture, no objects, no window, no door, no corner, no skirting, no shadows, "
            f"no perspective, no text.")


def lay_tile(place, k, f, tile) -> bool:
    """A surface drawn alone (f) laid as a seamless tile: its light evened, mirrored two by two so each edge meets its
    own mirror (no seam in the repeat). One too uneven to be a bare surface (something drawn on it) is not laid."""
    from PIL import Image, ImageOps
    im, spread = even_surface(Image.open(f).convert("RGB"))
    if spread > SURFACE_UNEVEN:
        log(f"{place}: its {k} drawn as a surface is uneven ({spread:.2f}: something on it): not worn")
        tile.unlink(missing_ok=True)
        return False
    w, h = im.size
    out = Image.new("RGB", (2 * w, 2 * h))
    out.paste(im, (0, 0))
    out.paste(ImageOps.mirror(im), (w, 0))
    out.paste(ImageOps.flip(im), (0, h))
    out.paste(ImageOps.flip(ImageOps.mirror(im)), (w, h))
    out.save(tile)
    return True


def material_prompt(words: str, on: list) -> str:
    """The words a material built in the open is drawn alone by, the place's drawing beside them as the reference."""
    of = ", ".join(on[:3])
    return (f"The surface of the {words}{' of the ' + of if of else ''} in the reference picture, alone: a flat view "
            f"of about two metres of that same surface, seen straight on, filling the whole frame edge to edge. The "
            f"same material, the same colours and as dark as it is in the reference picture, evenly lit, as light at "
            f"its edges as in its middle. Only that bare surface, with nothing on it or before it: no objects, no "
            f"plants, no window, no door, no corner, no edge, no sky, no shadows, no perspective, no text.")


# the materials built in the open that are drawn from the place's drawing (sheet_materials): what walls, buildings,
# roofs and cloth are made of. Not the land's (coloured from the drawing's own pixels), nor a lamp's glow, nor what
# a beast or a sheaf is (those are pieces made from their own pictures)
DRAWN_MATERIALS = {"planks", "timber", "painted_timber", "tarred_timber", "stone", "plaster", "brick", "slate",
                   "tile", "thatch", "canvas", "rough_wall"}
MATERIALS_DRAWN_MOST = 5           # this many of them a place, the most built of first


SURFACE_UNEVEN = 0.55      # a drawn surface whose sixteen parts differ by more than this share of its middle light
                           # is no surface (something lies on it): not worn


def even_surface(im):
    """A drawn surface with its light evened out (its slow change of light across the picture taken off: dark
    corners made every repeat of the tile show), and how uneven it is: the spread of its sixteen parts' light over
    their mean, its slowest change of light set aside (a rug drawn on a floor, tiled, laid four rugs every four
    metres, 12-06). -> (it, spread)"""
    from PIL import Image, ImageChops, ImageFilter, ImageStat
    w, h = im.size

    def evened(low):
        mean = max(1.0, ImageStat.Stat(low).mean[0])
        gain = low.point(lambda v: int(max(64, min(255, 128.0 * mean / max(v, 1.0)))))       # (128 = as it is)
        return Image.merge("RGB", [ImageChops.multiply(c, gain).point(lambda v: min(255, v * 2)) for c in im.split()])
    g = im.convert("L")
    slow = g.resize((16, 16), Image.BILINEAR).filter(ImageFilter.GaussianBlur(4)).resize((w, h), Image.BICUBIC)
    parts = list(evened(slow).convert("L").resize((4, 4), Image.BOX).getdata())
    spread = (max(parts) - min(parts)) / max(1.0, sum(parts) / 16.0)
    return evened(g.resize((6, 6), Image.BOX).filter(ImageFilter.GaussianBlur(0.7)).resize((w, h), Image.BICUBIC)), spread


WARM_OFF = 0.12                  # a set's still this much warmer or cooler than its drawing (red over blue) is lit again
WARM_STEP = 0.5                  # ... by this power of how far off it is, a build
KELVIN_MUL = (0.5, 3.0)          # ... its lights' colour temperatures multiplied by this at most either way


def warmth(png) -> float:
    """A picture's middle red over its middle blue."""
    from PIL import Image, ImageStat
    r, _, b = ImageStat.Stat(Image.open(png).convert("RGB").resize((96, 54))).median
    return (r + 1.0) / (b + 1.0)


GROUND_SHARE = 0.4               # a world in the open is measured by the lowest this much of its stills and its drawing
LIGHT_OFF_EV = 0.3               # a set's still this many stops lighter or darker than its drawing is exposed again
LIGHT_SHIFT_MOST = 3.0           # ... its exposure moved from the rules' by this much at most
LLM_NEED_GB = 62                 # what the directing model needs free to start (tts_reader/animate.py STRATA_NEED_GB)


def split_even(rows: list, n: int) -> list:
    """rows in n runs of near equal length, each run's rows together and in order (one scene's shots draw one after
    another: they share their references)."""
    n = max(1, min(n, len(rows)))
    k, r = divmod(len(rows), n)
    out, i = [], 0
    for j in range(n):
        m = k + (1 if j < r else 0)
        out.append(rows[i:i + m])
        i += m
    return [x for x in out if x]


def on_cards(parts: list, cmd_of, tag: str, logd: Path) -> bool:
    """One job per part, each on its own card of DRAW_CARDS at the same time (through the line). cmd_of(part, card,
    n) -> the shell words run on that card. True when every one ended well."""
    import threading
    root = HERE.parents[1]
    rcs = {}

    def one(n, part):
        card = DRAW_CARDS[n % len(DRAW_CARDS)]
        station, kind = CARD_LINE.get(card, ("image", "refs"))
        rcs[n] = line(station, kind, f"{tag}_{card}", logd / f"{tag}_{card}.log",
                      ["bash", "-c", f"cd {root} && bash {CARD_SH} {card} {cmd_of(part, card, n)}"])
    ths = [threading.Thread(target=one, args=(n, p)) for n, p in enumerate(parts)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return all(rc == 0 for rc in rcs.values()) and len(rcs) == len(parts)


def draw_jobs(files: list, tag: str, logd: Path) -> bool:
    """Every drawing job of these job files (JSON lines), shared between the drawing cards: one image server on
    each, fed its share."""
    rows = rows_of(files)
    if not rows:
        return True
    parts = split_even(rows, len(DRAW_CARDS))

    def cmd(part, card, n):
        pf = logd / f"{tag}_{card}.jsonl"
        pf.write_text("\n".join(part) + "\n")
        return f"{IMAGE_PY} -I tools/qwen_image.py --serve < {pf}"
    log(f"drawing: {len(rows)} picture(s) on {len(parts)} card(s)")
    return on_cards(parts, cmd, tag, logd)


class Drawers:
    """An image server kept loaded on each drawing card for a whole drawing phase (through the line), fed jobs as
    they come: the first drawings, later the ones drawn again, with no reload between. feed() shares rows between
    the cards; close() ends the servers when they have drawn what they were fed -> whether every one ended well."""

    def __init__(self, tag: str, logd: Path):
        import queue
        import threading
        root = HERE.parents[1]
        self.cards, self.q, self.dead, self.rc, self.ths = list(DRAW_CARDS), {}, {}, {}, []
        self.fed, self.closing = {c: [] for c in DRAW_CARDS}, False
        # (stands while every drawer is at work or waiting for its card: the check beside them gives no picture up
        # as not drawn while it does)
        self.alive = logd / f"{tag}.alive"
        self.alive.write_text(time.strftime("%F %T"))
        for card in self.cards:
            ff = logd / f"{tag}_{card}.fifo"
            ff.unlink(missing_ok=True)
            os.mkfifo(ff)
            # (held open for reading too: the server sees its input end only when this side closes it, and opening
            # does not wait for the server, which the line may start minutes later)
            fd = os.open(ff, os.O_RDWR | os.O_NONBLOCK)
            self.q[card], self.dead[card] = queue.Queue(), threading.Event()
            station, kind = CARD_LINE.get(card, ("image", "refs"))

            def serve(card=card, ff=ff, station=station, kind=kind):
                self.rc[card] = line(station, kind, f"{tag}_{card}", logd / f"{tag}_{card}.log",
                                     ["bash", "-c", f"cd {root} && bash {CARD_SH} {card} {IMAGE_PY} -I "
                                                    f"tools/qwen_image.py --serve < {ff}"])
                self.dead[card].set()
                # a drawer that ended before it was told to (a card that stopped answering): what it was fed and
                # did not draw goes to a card still drawing
                left = [] if self.closing else undrawn(self.fed[card], logd / f"{tag}_{card}.log")
                live = [c for c in self.cards if not self.dead[c].is_set()]
                if left and live:
                    log(f"drawing: the drawer on card {card} ended early; {len(left)} picture(s) go to card {live[0]}")
                    self.fed[card] = []
                    self._give(live[0], left)
                    return
                if left:
                    log(f"drawing: the drawer on card {card} ended early; {len(left)} picture(s) NOT drawn")
                self.alive.unlink(missing_ok=True)

            def write(card=card, fd=fd, ff=ff):
                while True:
                    row = self.q[card].get()
                    if row is None:
                        break
                    data = (row + "\n").encode()
                    while data and not self.dead[card].is_set():
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            time.sleep(0.5)
                os.close(fd)
                ff.unlink(missing_ok=True)
            self.ths += [threading.Thread(target=serve), threading.Thread(target=write)]
        self.logs, self.again = {c: logd / f"{tag}_{c}.log" for c in self.cards}, set()
        for t in self.ths:
            t.start()
        threading.Thread(target=self._mind, daemon=True).start()

    def _mind(self) -> None:
        """A picture its drawer reports an error for is given once to another card (a card out of memory on one
        picture draws the next ones well); one that failed twice is given up. While nothing is left to draw the
        drawers' mark is down, so the check beside them stops waiting for pictures that will not come (a drawer
        that reported one picture's error stayed loaded and waiting, and the check waited on it for good, 11-26)."""
        while not self.closing:
            time.sleep(DRAW_MIND_S)
            live = [c for c in self.cards if not self.dead[c].is_set()]
            if not live:
                return
            move, left = settle(self.fed, self.logs, self.again)
            for card, row in move:
                to = next((c for c in live if c != card), live[0])
                i = json.loads(row).get("id")
                self.again.add(i)
                log(f"drawing: {i} failed on card {card} ({move[(card, row)]}); given once more, to card {to}")
                self.fed[card].remove(row)
                self._give(to, [row])
            if left or move:
                if not self.alive.exists():
                    self.alive.write_text(time.strftime("%F %T"))
            else:
                self.alive.unlink(missing_ok=True)

    def _give(self, card: str, rows: list) -> None:
        self.fed[card] += rows
        for row in rows:
            self.q[card].put(row)

    def feed(self, rows: list) -> None:
        live = [c for c in self.cards if not self.dead[c].is_set()]
        if live and rows:
            self.alive.write_text(time.strftime("%F %T"))
        for card, part in zip(live, split_even(rows, len(live))):
            self._give(card, part)

    def close(self) -> bool:
        self.closing = True
        for card in self.cards:
            self.q[card].put(None)
        for t in self.ths:
            t.join()
        return all(self.rc.get(c) == 0 for c in self.cards)


def undrawn(rows: list, card_log: Path) -> list:
    """The job rows a drawer was fed that its log does not report as drawn (a row it reports an error for counts as
    not drawn)."""
    done = set()
    for x in (card_log.read_text(errors="replace").splitlines() if card_log.exists() else []):
        if x.startswith('{"id"'):
            try:
                j = json.loads(x)
            except ValueError:
                continue
            if "error" not in j:
                done.add(j.get("id"))
    return [r for r in rows if json.loads(r).get("id") not in done]


def draw_errors(card_log: Path) -> dict:
    """{picture id: [its error rows' words]} of a drawer's log."""
    out = {}
    for x in (card_log.read_text(errors="replace").splitlines() if card_log.exists() else []):
        if x.startswith('{"id"'):
            try:
                j = json.loads(x)
            except ValueError:
                continue
            if j.get("id") and "error" in j:
                out.setdefault(j["id"], []).append(str(j["error"])[:80])
    return out


def settle(fed: dict, logs: dict, again: set) -> tuple:
    """Where a drawing phase stands, from what each card was fed and its log -> ({(card, row): error} the rows to
    give once more: failed once, never given again; how many rows are still to be drawn). A row that failed after
    it was given again (two errors over the cards) is given up: neither to move nor still to draw."""
    errs = {}
    for card, lg in logs.items():
        for i, e in draw_errors(lg).items():
            errs.setdefault(i, []).extend(e)
    move, left = {}, 0
    for card, rows in fed.items():
        for row in undrawn(rows, logs[card]):
            i = json.loads(row).get("id")
            if i not in errs:
                left += 1
            elif i not in again:
                move[(card, row)] = errs[i][0]
            elif len(errs[i]) < 2:
                left += 1
    return move, left


def early_checked(check_p: Path, early: Path, kept: set) -> int:
    """The checks made while the place was staged, kept for the drawing phase's check list check_p: the result of
    each kept picture (ids `kept`) whose list entry is the same in every word but where its picture is. They are
    written beside the list and named in it ("have": keycheck.py leaves those pictures out). -> how many."""
    cfg = json.loads(check_p.read_text())
    mine = {}
    for it in cfg["items"]:
        mine[it["id"]] = json.dumps(dict(it, redraw=""), sort_keys=True)
    have = {}
    for f in sorted(early.glob("*/check.json")):
        rp = Path(json.loads(f.read_text())["out"])
        res = json.loads(rp.read_text()) if rp.exists() else {}
        for it in json.loads(f.read_text())["items"]:
            i = it["id"]
            if i in kept and i in res and mine.get(i) == json.dumps(dict(it, redraw=""), sort_keys=True):
                have[i] = res[i]
    if have:
        hp = check_p.with_name(check_p.stem + "_have.json")
        hp.write_text(json.dumps(have, indent=1))
        check_p.write_text(json.dumps(dict(cfg, have=str(hp)), indent=1))
    return len(have)


def early_kept(rows: list, early: Path) -> list:
    """The drawing jobs still to draw, of rows: a job whose picture was drawn while the place was staged (the same
    job in every word but where its picture goes, and reported drawn in that drawer's log) has that picture copied
    to its place and is left out."""
    theirs = rows_of(sorted(early.glob("*/image_jobs.jsonl")))
    missed = {json.loads(r).get("id") for r in undrawn(theirs, early / "early.log")}
    have = {}
    for r in theirs:
        j = json.loads(r)
        src = Path(j.pop("path"))
        if j.get("id") not in missed and src.exists() and src.stat().st_size:
            have[json.dumps(j, sort_keys=True)] = src
    left = []
    for r in rows:
        j = json.loads(r)
        dst = Path(j.pop("path"))
        src = have.get(json.dumps(j, sort_keys=True))
        if src:
            shutil.copy2(src, dst)
        else:
            left.append(r)
    return left


class Early:
    """A place's keys drawn on the free drawing card while the engine stages the place (redraw/early.py, one line
    job): give() hands it each scene group when its staging is final, close() ends it after the group it is at.
    What it drew is found again by the drawing phase (early_kept), which draws the rest on every card. (Staging a
    song's place took 16 to 20 minutes with one card idle, then its first drawings 6 to 8 on both, 11-29)"""

    def __init__(self, story, place):
        import threading
        self.story, self.place = story, place
        self.dir = story.d(place) / "early"
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir()
        self.inbox = self.dir / "inbox.jsonl"
        self.inbox.write_text("")
        root = HERE.parents[1]
        station, kind = CARD_LINE.get(EARLY_CARD, ("image", "refs"))
        cmd = (f"cd {root} && bash {CARD_SH} {EARLY_CARD} {GUIDES_PY} -I tools/assets/redraw/early.py {self.inbox} "
               f"--set {story.set_dir(place)} --guides-py {GUIDES_PY} --image-py {IMAGE_PY} --py {PY}")
        slug = story.places[place]["slug"]
        self.checks, self.cth = self.dir / "checks.jsonl", None
        if CHECK_ON == "igpu":
            # the pictures are checked as they are drawn, on the iGPU (nothing else of the staging is there)
            self.checks.write_text("")
            cmd += f" --check-inbox {self.checks} --pose-model {POSE_MODEL}"
            inner = (f"env HSA_CU_MASK=$HIP_VISIBLE_DEVICES:0-38 DETECT_DEVICE=cuda KEYCHECK_FOLLOW_S={FOLLOW_S:.0f} "
                     f"{IGPU_PY} -I tools/assets/redraw/keycheck.py --watch {self.checks}")
            self.cth = threading.Thread(target=lambda: line(
                "igpu", "check", f"earlycheck_{slug}", self.dir / "check.log",
                ["bash", "-c", f"cd {root} && bash {CARD_SH} igpu bash -c {inner!r}"]))
            self.cth.start()
        self.th = threading.Thread(target=lambda: line(station, kind, f"early_{slug}",
                                                       self.dir / "early.log", ["bash", "-c", cmd]))
        self.th.start()

    def _say(self, m: dict) -> None:
        with self.inbox.open("a") as f:
            f.write(json.dumps(m) + "\n")

    def give(self, stem: str) -> None:
        seq = self.story.d(self.place) / "seq"
        scenes = [str(q) for q in self.story.group_dirs(seq, stem) if (q / "result.json").exists()]
        if not scenes:
            return
        out = self.dir / stem
        out.mkdir(exist_ok=True)
        (out / "run.json").write_text(json.dumps(self.story.run_of(self.place, scenes, out), indent=1))
        self._say({"scenes": scenes, "run": str(out / "run.json"), "out": str(out)})

    def close(self) -> None:
        self._say({"end": True})
        self.th.join()
        if self.cth:
            with self.checks.open("a") as f:
                f.write(json.dumps({"end": True}) + "\n")
            self.cth.join()


def current_keys(rows: list, keys_done: bool, shots: list) -> list:
    """A place's key table as it counts in the report: its own while the place's keys step stands; a place that
    stopped before it has no key (its table and pictures are an earlier run's, of another staging: a place whose
    staging failed at once was counted 5 of 5 and the job called done, 11-26)."""
    if keys_done:
        return rows
    return [{"shot": i, "key": False, "why": "the place stopped before its keys were made"} for i in shots]


def rows_of(files: list) -> list:
    return [x for f_ in files if Path(f_).exists() for x in Path(f_).read_text().splitlines() if x.strip()]


def check_beside(files: list, tag: str, logd: Path, alive: Path | None = None) -> bool:
    """The key checks of these check files on the iGPU while the cards draw: each picture checked when it lands
    (keycheck.py KEYCHECK_FOLLOW_S), the models loaded once for every list."""
    files = [str(f_) for f_ in files if Path(f_).exists()]
    if not files:
        return True
    root = HERE.parents[1]
    inner = (f"env HSA_CU_MASK=$HIP_VISIBLE_DEVICES:0-38 DETECT_DEVICE=cuda KEYCHECK_FOLLOW_S={FOLLOW_S:.0f} "
             f"KEYCHECK_ALIVE={alive or ''} "
             f"{IGPU_PY} -I tools/assets/redraw/keycheck.py {' '.join(files)}")
    return line("igpu", "check", tag, logd / f"{tag}.log",
                ["bash", "-c", f"cd {root} && bash {CARD_SH} igpu bash -c {inner!r}"]) == 0


def check_files(files: list, tag: str, logd: Path) -> bool:
    """The key checks (redraw/keycheck.py) of these check files, shared between the drawing cards."""
    files = [str(f_) for f_ in files if Path(f_).exists()]
    if not files:
        return True

    def cmd(part, card, n):
        py = f"env DETECT_DEVICE=cuda {IMAGE_PY} -I tools/assets/redraw/keycheck.py"
        return "bash -c " + repr(" && ".join(f"{py} {c}" for c in part))
    return on_cards(split_even(files, len(DRAW_CARDS)), cmd, tag, logd)


DIRECTOR_WORD_S = 45.0           # how long it has to say one word (it may be loading its model)
DIRECTOR_ANSWER_S = 5.0          # how long the director's own server has to answer before the box's model directs
_DIRECTOR_LOCK = __import__("threading").Lock()      # it serves one request at a time: its jobs go one by one
_DIRECTOR_SAID: set = set()


def director_url():
    """The director's own server (BOOKCASTER_DIRECTOR_URL: a larger model on another machine) when it is set and
    answers, else None. Asked before every job: it may come and go during a run."""
    url = os.environ.get("BOOKCASTER_DIRECTOR_URL", "").strip()
    if not url:
        return None
    try:
        # (asked for one word, not for its list of models: a server that lists its models and refuses every
        # request sent a place's world down the picture route, 11-29)
        from urllib.request import Request, urlopen
        body = {"model": os.environ.get("BOOKCASTER_DIRECTOR_MODEL", "").strip() or "default", "max_tokens": 1,
                "messages": [{"role": "user", "content": "Say ok."}]}
        req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=DIRECTOR_WORD_S) as r:
            r.read(1)
        _DIRECTOR_SAID.discard("down")
        return url
    except Exception as e:                    # noqa: BLE001  (any failure to answer: the box's own model)
        if "down" not in _DIRECTOR_SAID:
            _DIRECTOR_SAID.add("down")
            log(f"!!! the director's server {url} did not answer ({e.__class__.__name__}: {str(e)[:80]}): "
                f"the box's model directs")
        return None


def llm(jid: str, logf: Path, cmds: list) -> int:
    """Commands that need the directing model. Every one of them sends words only, so where the director has a
    server of its own (director_url) they are asked of it, wherever the film is made: the box's model is not
    started and the line is not waited for. (The box's smaller model wrote plainer plans than the director's own,
    and each of its jobs waited for room on the box, 11-29.) Else, or when a command fails there, as one line job:
    the box's model is started for them and stopped after."""
    import shlex
    url = director_url()
    if url:
        if "up" not in _DIRECTOR_SAID:
            _DIRECTOR_SAID.add("up")
            log(f"the directing model is the director's own at {url}")
        with _DIRECTOR_LOCK:
            rcs = [sh(list(c) + ["--url", url], logf) for c in cmds]
        # (1: a script's own "written with faults", which the box's model would not mend; anything else is the
        # server's failure, and the box's model is asked)
        if all(rc in (0, 1) for rc in rcs):
            return 1 if any(rcs) else 0
        log(f"{jid}: failed at the director's server (rc {rcs}); asked of the box's model")
    return box_model_job(jid, logf, cmds)


def box_model_job(jid: str, logf: Path, cmds: list, must: bool = True, env: dict | None = None) -> int:
    """cmds as one line job with the box's own model up for them: started when it is not up, and stopped after by
    the job that started it. must=False: the commands run all the same when it cannot be started (the vision
    steps, which the 8B then answers). env: settings the commands take once it is up."""
    import shlex
    script = logf.with_suffix(".sh")
    # the line's resident editor idles for a long while after an engine step and holds the few GB the model is
    # short of: asked to unload first (a busy one finishes its job; it loads again for the next engine step).
    # Without it every place's model step after a cast step waited its ten minutes and failed (11-16)
    free_up = (f"M=$(awk '/MemAvailable/ {{print int($2/1048576)}}' /proc/meminfo); "
               f"if [ \"$M\" -lt {LLM_NEED_GB} ]; then {' '.join(shlex.quote(str(x)) for x in RA)} --stop-editor; fi")
    # (the job's own name goes with its script: the line's scheduler runs it in the scheduler's environment, and
    # one started by another caller did not carry the name the box's lease is held under; the directing model was
    # then refused to the very job that held the box, 11-28)
    lines = ["#!/bin/bash", f"cd {HERE.parents[1]}",
             f"export BOOKCASTER_JOB={shlex.quote(os.environ.get('BOOKCASTER_JOB', ''))}", "S=0", "UP=1",
             f"if ! systemctl --user is-active -q strata-eval; then {free_up}; "
             f"if {VENV_PY} -c \"{LLM_UP}\"; then S=1; else UP=0; fi; fi",
             "trap '[ $S = 1 ] && systemctl --user stop strata-eval' EXIT", "RC=0"]
    if must:
        lines.append("[ $UP = 1 ] || exit 1")
    if env:
        lines.append("if [ $UP = 1 ]; then " + "; ".join(f"export {k}={shlex.quote(str(v))}" for k, v in env.items())
                     + "; fi")
    lines += [" ".join(shlex.quote(str(a)) for a in c) + " || RC=1" for c in cmds]     # (a place's name may hold a quote)
    lines += ["[ $S = 1 ] && systemctl --user stop strata-eval", "exit $RC"]
    script.write_text("\n".join(lines) + "\n")
    return line("igpu", "llm", jid, logf, ["bash", str(script)])


BOX_VISION_URL = "http://127.0.0.1:18100"     # the box's own model (NemoChonk Nano, through tools/llm_switch.py)
_VISION_SAID: set = set()


def vision_up() -> bool:
    """Does the vision model's own server (VL_URL: the larger model on another machine) answer? Asked before every
    job that looks at pictures: it may come and go during a run."""
    url = os.environ.get("VL_URL", "").strip().rstrip("/")
    if not url:
        return False
    from urllib.error import HTTPError
    from urllib.request import urlopen
    try:
        with urlopen(url + "/v1/models", timeout=DIRECTOR_ANSWER_S) as r:
            r.read(1)
        ok = True
    except HTTPError as e:                    # (busy with another caller: it is there)
        ok = e.code in (429, 503)
    except Exception:                         # noqa: BLE001  (any failure to answer: the box's own model sees)
        ok = False
    if ok:
        _VISION_SAID.discard("down")
    elif "down" not in _VISION_SAID:
        _VISION_SAID.add("down")
        log(f"!!! the vision model's server {url} did not answer: the box's own model looks at the pictures "
            f"(the 8B where it cannot be started)")
    return ok


def seeing(kind: str, jid: str, logf: Path, cmd: list) -> int:
    """One job of the line that asks the vision model about pictures (tools/vl_judge.py). Where a larger model is
    set for it (VL_URL) and does not answer, the box's own model is started for the job and asked in its place;
    the 8B answered instead, which boxes fewer of a drawing's things (12-05). Where none is set: as before."""
    if not os.environ.get("VL_URL", "").strip() or vision_up():
        return line("igpu", kind, jid, logf, cmd)
    return box_model_job(jid, logf, [cmd], must=False,
                         env={"VL_FALLBACK_URL": os.environ.get("VL_FALLBACK_URL", "").strip() or BOX_VISION_URL})


def llm_down() -> None:
    """The directing model is not left up between steps: it holds most of the box's memory, and an engine or card
    job behind it waits for room (a figure's import sat ten minutes behind an idle model)."""
    if subprocess.run(["systemctl", "--user", "is-active", "-q", "strata-eval"]).returncode == 0:
        # not while a model job of the line is running or waiting: another story's step owns it then, and its own
        # job stops it after (11-16: one run's end stopped the model 16 s after another's step had started it)
        st = subprocess.run(RA + ["--status"], capture_output=True, text=True).stdout
        igpu = next((ln for ln in st.splitlines() if ln.startswith("igpu")), "")
        if " llm " in igpu or "run: idle" not in igpu or "wait 0" not in igpu:
            log("the directing model is up for another job on the line: left running")
            return
        subprocess.run(["systemctl", "--user", "stop", "strata-eval"])
        log("the directing model was still up: stopped")


# (said as "with the wearer's face in view", it was drawn with a stranger's face inside it)
HEAD_OPEN = ("; an open-faced one, shown empty with nobody inside it: the whole front open where the wearer's face "
             "would be, any visor raised out of the way, no mask across the opening")
# (a book's look of a thing tells where it lies too: a sword "resting on a stone block" was made with its block)
ALONE = "; the thing alone and whole, with nothing under it, behind it or around it"
DRAWN_MAX_SHOTS = 0           # a place the story shows in this many shots or fewer is drawn, not built (0: every place
#                               is built; 11-17 user: engine keys for everything, drawn keys brought the wrong place,
#                               costume and identity)
DRAWN_SEEDS = (7, 11, 23)     # a drawn key's tries
DRAWN_MANNER = (" The last reference picture is a frame of the same film, shot in another place: this picture is made "
                "the same way as it (the same kind of image, lens, light and richness of colour), so the two cut "
                "together. Nothing shown in that picture is taken over: not its place, its things or its people.")
SIDE_BOX = {"left": [0.08, 0.12, 0.46, 1.0], "right": [0.54, 0.12, 0.92, 1.0], "center": [0.3, 0.1, 0.7, 1.0],
            "centre": [0.3, 0.1, 0.7, 1.0]}       # where the plan's side puts a drawn person in the picture
KEY_DARK = 10.0              # a key's mean brightness (of 255) under this: nearly black, not a key
CONCEPT_TRIES = 3
SEATS_WORDS = ("{room} {inside} Seen from just behind and above the seats, looking forward over the instrument panel "
               "and out through the canopy. It has {seats}, and no other seat anywhere. Empty: no people. {style}")

# a place of wealth or rule: its picture drawn anew from its own picture, furnished to its station (place_dress.py)
DRESS_WORDS = ("The same room as the reference picture, seen from the same place: its walls, its windows, its doors "
               "and its furniture where they are. Now furnished and adorned as the {station} {use} it is, richly and "
               "in fine detail: {dressing}. {room} Interior view, wide shot of the whole room, eye level. {period} "
               "Empty: no people. {style}")

# a solid world's sheet: the place drawn full and dressed, which its world is then written from and its keys are
# finished by (the plan-time picture of a place is often a far view of its country, with no ground to stand on)
SHEET_WORDS = ("{room} {inside} The finished film set of this place{hour}, drawn rich and full: seen from a little "
               "way back at eye level, the ground where the people will stand in front and in the middle, and on it "
               "and round it everything such a place has at that hour, many things, near and far, to the left and to "
               "the right: what is built there, what stands and lies about, what hangs, what grows, what gives "
               "light, and behind it the land and the sky. {mood}Every thing whole, from the ground up, and clear "
               "to see. Empty: no people. {style}")
# ... drawn from the set as the directing model describes it thing by thing (scenes/world_sheet.py): from the
# place's own words alone the sheet was the bare land those words tell of
SHEET_SAID = ("The finished film set of a place{hour}, {period}drawn rich and full of things: {said} Seen from a "
              "little way back at eye level, a wide view of the whole set: the open ground in the middle, every "
              "thing named standing whole from the ground up and clear to see, none left out, the land and the sky "
              "behind. Empty: no people. {style}")
# ... of a place indoors: the room through its fourth wall
SHEET_SAID_INSIDE = ("The finished film set of a place indoors{hour}, {period}drawn rich and full of things: {said} "
                     "Seen from where its fourth wall would be, at eye level, a wide view of the whole room: the "
                     "floor clear in the middle, the back wall and both side walls with every thing named standing "
                     "whole and clear to see, none left out, the ceiling overhead. Empty: no people. {style}")
SHEET_SIZE = (1344, 768)
# a drawing made again for what the one before it lacked for the story (sheet_room)
SHEET_NEEDS = " The story needs these in the room, each whole and clear to see: {needs}."
SHEET_NEEDS_OPEN = " The story needs these in the place, each whole and clear to see: {needs}."
SHEET_YAW_MOST = 15.0       # a room's sheet whose back wall turns more than this from square is drawn again
SHEET_SEEDS = (11, 12, 13)
SET_PAINT_STRENGTH = 0.6   # a set's still painted as a key: how much the image model draws anew over it
SET_PAINT_CONTROL = 0.7    # ... and how firmly the still's outlines hold   # a room's sheet drawn again with the next seed while it is not seen straight on
# a flat thing's own picture, seen from straight above (story_keys flat_pieces)
FLAT_WORDS = ("A {kind}, {look}{period}, seen from straight above, laid flat: the whole of it filling the picture "
              "edge to edge, its pattern square to the frame, nothing else, no floor round it, no shadow.")
FLAT_DRAWN_WORDS = ("The very {kind} that lies on the floor in the reference picture: the same pattern, the same "
                    "colours, as worn and as dark.")
FLAT_FROM_CUT = False
FLAT_K = 0.25
FLAT_SEEN_K = (0.5, 2.0)   # a flat thing's measured size kept within this much of its kind's
MEASURED_REV = 7           # raised when a place in the open's drawing is measured another way (sheet_measured)
DEPTH_REV = 3              # 1: the back wall where the far points pile up, not past an open doorway; 3: the front wall before the nearest seen floor (12-13)


def fits_changed(had: dict, have: dict, todo: dict) -> bool:
    """Whether a room's kept fits (world_sheet_fit.json) are other than they were: a thing fitted now, or one kept
    before that the drawing has no more (Story.sheet_fit)."""
    return bool(todo) or set(had) != set(have)


SHEET_FIT_REV = 13          # raised when the fitting changes, so each sheet's things are fitted again by it (12: in a corner a flat thing lies along the wall its seen face is on; 10: a model is seen by its faces, not its corners alone; 9: a thing against a wall turns freely again; 8: turned end for end where that looks more like the drawing; 7: a thing over another's top stands on it; 6: square as its own footprint lies; 5: a thing against a wall stands square to it; 4: a model in the way of other drawn things loses and is left out; 3: a thing on a wall pressed as deep as its face stands off it)
SHEET_CUT_REV = 42         # 41: fewer of a name drawn than planned go to the nearest of them (12-13 a field's huts); 40: a small piece is not the bigger drawn thing it is part of (a fender, its fireplace); 37: a thing is drawn again in a three-quarter view from a little above, not at the drawing's own angle; 36: a piece left without a drawn thing is asked for again among the things no piece is yet; 35: a cut holds the thing itself (38: a piece no thing was found to be is asked for again by its use; its outline, closed, and what lies under its own arch) and nothing else; 34: a cut's other things are covered where their outlines lie, not their boxes; 33: a piece whose own box is made of drawn things' boxes is those things; 32: every thing boxed five times and its boxes voted on, kept beside the sheet; 31: a cut's mark is its picture alone again; 30: a thing is drawn again by the drawing's own name for it; 29: a thing is drawn without the other things in its cut, said by name, and one up to half of it is covered; 28: one thing asked for with its place; 27: a thing a fifth inside a cut is covered in it; 26: the drawing's things listed anew for building them (concept THINGS_ASK); 25: a cut's other things covered with grey; 24: which drawn thing each piece is, asked of the drawing with its things numbered; 22: a cut holding another thing is used (drawn alone from it); 21: a work piece called a door or hatch measures as a door; 20: of two kinds in one box the bigger keeps it; 19: a thing given an earlier one of its kind's box is unseen (drawn as it); 18: unseen = no box found; 17: the pieces the sheet does not show kept (unseen); 16: a thing above the horizon measured hung (depth); 15: label digits not read as numbers, small boxes kept, whole-picture boxes dropped; 14: 13 reverted (asked by kind again); 12: short group answers asked again; 11: seats' facing asked; 10: 10: boxes asked at 1280 px; 9: 9: widths along the floor (#494); 8: 8: the drawing's exact camera kept; 7: a doorless room scaled by its known things; 6: the windows asked for too; 5: a box two things share measures neither (12-04); 2: a cut holding another of the place's things is not used; 3: nor one overlapping it;
#                            4: every box kept, for the sheet to be measured (12-04)

# a place in the open whose picture is a close view of one part of it: drawn anew as the whole place
OPEN_WORDS = ("{room} Part of it: {inside} A wide view of the whole place from well back, at eye level: open ground in "
              "front, everything that stands there seen whole from the ground up and small in the picture, the land "
              "around it and the sky above. Empty: no people. {style}")


# ... of a place its picture's reader says has water or a town round it (scenes/concept.py "around"): that, where
# OPEN_WORDS asks for land. (A made floor is never drawn anew here: step_concept. A concept read before the question
# was asked has no "around": OPEN_WORDS, word for word)
OPEN_ROUND_WORDS = {
    "water": ("{room} Part of it: {inside} A wide view of the whole place from well back, at eye level: everything "
              "that stands there seen whole and small in the picture, open water around it out to the horizon and "
              "the sky above. Empty: no people. {style}"),
    "buildings": ("{room} Part of it: {inside} A wide view of the whole place from well back, at eye level: open "
                  "ground in front, everything that stands there seen whole from the ground up and small in the "
                  "picture, the buildings of the town around it and the sky above. Empty: no people. {style}"),
}


BABY_UNDER = 2             # years: younger, a person is said to the keys as a baby
# A STATUE (12-01): someone a rigged grown body cannot be -- a newborn (a grown MetaHuman scaled to 0.29 came out a
# small adult, too big in the manger), or a winged being (no rig has wings) -- is made as a plain-mesh figure from
# their own words (a library prop through places/generate.py, picture -> TRELLIS) and staged as one: scene.py's
# "asset" figures get their own depth pass, so the redraw still gives them their own region and LoRA.
WINGED = re.compile(r"\b(angel|angelic|archangel|seraph|cherub|winged|wings?)\b", re.I)
STATUE_BABY_M = 0.55       # a swaddled newborn's length
STATUE_WINGED_M = 3.0      # a winged being with its wings spread: its longest reach
ALOFT_M = 2.4              # how high a winged being is staged above the ground (its lowest point)
# a creature the library has no rigged model for (a dog: the rigged ones are dragons) is a statue too, standing on the
# ground, as long as its kind is (else STATUE_BEAST_M); it was staged without them (Old Eli's Dog, every run to 12-01)
STATUE_BEAST = ((r"\b(horse|pony|mule|donkey|ass|cow|ox|bull|camel|deer|stag)\b", 2.3),
                (r"(dog|hound|wolf|sheep|lamb|goat|pig|boar)s?\b", 1.0),       # (a "sheepdog", a "wolfhound")
                (r"\b(cat|fox|hare|rabbit)s?\b", 0.6), (r"\b(geese|goose|swan|heron|eagle|turkey|peacock)s?\b", 0.8),
                # (a ship's parrot, of no kind listed, stood 1.2 m long on the cabin's table, 12-15)
                (r"\b(bird|hen|dove|raven|crow|owl|parrot|parakeet|macaw|cockatoo|gull|seagull|pigeon|cockerel|"
                 r"rooster|chicken|duck|hawk|falcon|magpie|jackdaw|rook)s?\b", 0.4),
                (r"\b(sparrow|robin|finch|wren|canary|mouse|mice|rat|squirrel|frog|toad)s?\b", 0.2))
STATUE_BEAST_M = 1.2


def person_noun(look: str) -> str:
    """What a person is called in a picture's words: the look's own "man", "woman", "boy" or "girl" (its first), else
    the word after its article. (A look that began "a tall, slim young man" made its person "the tall": every key
    said "One tall is in the picture" and nothing said he was a man, 11-26.)"""
    head = look.split(" wearing ")[0].lower()
    age = re.search(r"\bof about (\d+)\b", head)
    if (age and int(age.group(1)) < BABY_UNDER) or re.search(r"\b(newborn|infant|baby)\b", head):
        return "baby"                      # (a "boy of about 0" was told to the keys as a boy: drawn a child of six)
    m = re.search(r"\b(man|woman|boy|girl)\b", head)
    return m.group(1) if m else re.match(r"an? (\w+)", look).group(1)


def look_person(look: str) -> str:
    """The person as the look tells them, without what they wear, hold or express: their age, build, skin, hair and
    face in the look's own words."""
    head = re.split(r",?\s+(?:wearing|dressed in|holding|carrying)\b", look.strip().rstrip("."), maxsplit=1)[0]
    return head.strip().rstrip(",")


def keys_aside(keys: Path, aside: Path, shots: list) -> Path:
    """The keys of `shots` (each picture with its facts) copied aside, before their scenes are staged again."""
    shutil.rmtree(aside, ignore_errors=True)
    aside.mkdir(parents=True)
    for i in shots:
        for f in list(Path(keys).glob(f"{i}_s0.png")) + list(Path(keys).glob(f"{i}.shot_facts.*")):
            shutil.copy2(f, aside / f.name)
    return aside


def keys_back(keys: Path, aside: Path, rows_p: Path) -> list:
    """Each shot that had a key (keys_aside) and has none now takes its own back, and the place's list of keys says
    so. -> those shots."""
    rows = json.loads(Path(rows_p).read_text()) if Path(rows_p).exists() else []
    back = []
    for r in rows:
        old = Path(aside) / f"{r['shot']}_s0.png"
        if r.get("key") or not old.exists():
            continue
        for f in [old] + list(Path(aside).glob(f"{r['shot']}.shot_facts.*")):
            shutil.copy2(f, Path(keys) / f.name)
        r.update(key=True, kept=f"the key it had before the restage (the restage gave none: {r.get('why') or 'no reason'})",
                 why="")
        back.append(r["shot"])
    if back:
        Path(rows_p).write_text(json.dumps(rows, indent=1))
    return back


def crowd_facts(keys: Path, shots: list, set_dir: Path, seen: dict | None = None) -> int:
    """Each key's facts say when its place has a crowd ("crowd": true): the people of the place who stand behind the
    story's people are in the picture and in every clip made from it. Counted against the one person the key
    lists, a ballroom's every take was faulted "5 people, not 1" and made four times over (11-26). -> keys marked.
    `seen`: {shot: how many of the place's people stand in its key's frame} (crowd_seen), for the shots it is known
    of: a key with none of them in its frame is not marked. (12-25: every key of a place with a crowd was marked,
    so every clip of a deck was told "the people in the background stay still" and none had its people counted;
    where the key showed the singer alone, the video model drew people into the background.)"""
    try:
        crowd = str(json.loads((Path(set_dir) / "spec.json").read_text()).get("crowd") or "").strip()
    except (OSError, ValueError):
        crowd = ""
    n = 0
    for sid in shots if crowd else []:
        ff = Path(keys) / f"{sid}.shot_facts.json"
        if ff.exists() and (seen or {}).get(sid, 1) > 0:
            f = json.loads(ff.read_text())
            f["crowd"] = crowd
            ff.write_text(json.dumps(f, indent=1))
            n += 1
    return n


def crowd_seen(group: Path, cam: str, set_dir: Path):
    """How many of the place's own people stand in a staged shot's frame (any part of them), from the group's
    engine result: the staging's own count where it stood a crowd for the shot, else the set's figures seen through
    the shot's camera. None when it cannot be told."""
    try:
        res = json.loads((Path(group) / "result.json").read_text())
    except (OSError, ValueError):
        return None
    if not any(isinstance(s, dict) and s.get("name") == cam and (s.get("crowd") or s.get("camera"))
               for s in res.get("shots") or []):
        return None
    rd = str(HERE / "redraw")
    if rd not in sys.path:
        sys.path.insert(0, rd)
    import redraw as _RD_
    return _RD_.crowd_in_view(res, cam, set_dir, part="any")


def chapter_timeline(book: Path, plan_p: Path):
    """The narration timeline of the chapter the plan is of: the plan lies in <book>/work/video/<chapter>/shots/, the
    timeline is <book>/work/<chapter>.timeline.json. A book of one chapter has only one; in a book of several the
    first was read for every chapter, and a dance in the fourth was specified, staged and lit from the lines spoken at
    the same minute of the first (11-26). With no chapter to be told from the plan's place: the book's only timeline,
    else none."""
    tl = sorted(q for q in (book / "work").glob("*.timeline.json") if ".raw." not in q.name)
    for anc in Path(plan_p).resolve().parents:
        hit = [q for q in tl if q.name == f"{anc.name}.timeline.json"]
        if hit:
            return hit[0]
    return tl[0] if len(tl) == 1 else None


def plan_places(plan: dict, ids: list) -> list:
    """The plan's places, each once: those with people in story order, then those shown with nobody in them."""
    peopled = [i for i in ids if plan[i][0].get("people")]
    return list(dict.fromkeys(plan[i][0]["place"] for i in peopled + [i for i in ids if i not in peopled]
                              if plan[i][0].get("place")))


def keep_looks(before: dict, spec: dict) -> int:
    """A place's piece keeps the look it was first given: the spec is asked again whenever the plan's shots change,
    and its words for the same lamp post, bench or door came back new each time, so each new plan had the place's
    own pieces drawn and shaped again (three of six, 6 minutes, and its seats' stances after them, 11-28). A piece
    of the new spec is the old one when the plan names it by a phrase the old one had, or when it is the only
    piece of its kind in both. -> how many pieces took their earlier look (and size)."""
    # (not across a change of the place's time and country: a look given for another age is not kept, or the
    # coopered barrel of a stable first written "medieval" outlived the book's own 4 BC, 11-30)
    if before.get("sheet", before).get("period_words") != spec.get("sheet", spec).get("period_words"):
        return 0
    old = [p for p in (before.get("sheet", before).get("pieces") or []) if isinstance(p, dict) and p.get("look")]
    new = [p for p in (spec.get("sheet", spec).get("pieces") or []) if isinstance(p, dict)]
    low = lambda p: {str(x).strip().lower() for x in p.get("phrases") or []}
    n, used = 0, set()
    for p in new:
        if p.get("_was"):                  # (a look changed to its own time's thing is not changed back)
            continue
        same = [o for o in old if o.get("kind") == p.get("kind") and id(o) not in used]
        hit = next((o for o in same if low(o) & low(p)), None)
        if not hit and len(same) == 1 and sum(q.get("kind") == p.get("kind") for q in new) == 1 \
                and sum(o.get("kind") == p.get("kind") for o in old) == 1:
            hit = same[0]
        if not hit:
            continue
        used.add(id(hit))
        if p.get("look") != hit["look"] or p.get("longest_m") != hit.get("longest_m"):
            n += 1
        p["look"] = hit["look"]
        for k in ("longest_m", "hangs_m", "gives_light"):
            if k in hit:
                p[k] = hit[k]
            else:
                p.pop(k, None)
    return n


def keep_pieces(before: dict, spec: dict, shown: list | None = None) -> list:
    """A place keeps the things it was built with when its spec is asked again for new shots (after keep_looks):
    each piece of the spec before that the new one has nothing of the same sort for (place_layout.same_sort) is
    carried into it, named by no phrase, unless it is far land (WP.far_off). Asked again when the song's shots were
    planned anew (12-11), Savior's fields lost its animal pen and gate and was given one thing, a distant village;
    its world was planned again round that and nothing of the fold its drawing has was left in its shots. A carried
    piece the drawing does not show is left out by the set as any unnamed one is (place_build.left_unseen).
    -> the looks carried.

    12-20: "has not got" was read off the look's words, and a spec asked again words every look anew: each new plan
    carried the table, the benches, the masts and the doors of the plan before beside its own. A ship's deck stood
    after five plans with 28 pieces, 18 of them carried - three masts, three tables, eight benches - and its layout
    was searched for 97 minutes before a bench was dropped to make it fit. So: by the sort of thing. And of the
    carried pieces of one sort, only those of one asking (``_kept_of``; before 12-20, those of one look): two
    benches of the first plan stay two, the same bench of three plans is one.

    12-26: `shown`, the names of the things the place's drawing shows (its reader's list), when it has a drawing:
    only a piece the drawing shows is carried (place_layout.shown_as). The drawing is the place as it was built, and
    its own things are made from it whatever the spec says; what it does not show was a thing some earlier plan
    named and no plan names now. Carried all the same, the fields kept a "straw-strewn ground patch" (a part of the
    ground no rule would let a spec make today) that was shaped as a tower 4 m high at the front of the stage, in
    every wide key; the stable a skin bag, a bucket, a barrel, brooms and two cups; a deck its capstan bar."""
    if before.get("sheet", before).get("period_words") != spec.get("sheet", spec).get("period_words"):
        return []
    s = spec.get("sheet", spec)
    old = [p for p in (before.get("sheet", before).get("pieces") or []) if isinstance(p, dict) and p.get("look")]
    new = [p for p in (s.get("pieces") or []) if isinstance(p, dict)]
    own = list(new)
    sys.path.insert(0, str(HERE / "sets")) if str(HERE / "sets") not in sys.path else None
    import world_parts as _WP_
    import place_layout as _PL_
    ids = [int(m.group(1)) for p in new for m in [re.fullmatch(r"p(\d+)", str(p.get("id") or ""))] if m]
    nxt, out, took = max(ids, default=0) + 1, [], []
    asked = str(before.get("sheet", before).get("_prompt_sha") or "")
    of = lambda o: str(o.get("_kept_of") or o["look"]) if o.get("_kept") else ""     # ("": the last asking's own)
    for o in sorted(old, key=lambda o: bool(o.get("_kept"))):                         # (the last asking's own first)
        if _WP_.far_off(o) or any(_PL_.same_sort(o, p) for p in own):
            continue
        if shown and not _PL_.shown_as(o, shown):
            continue
        if any(_PL_.same_sort(o, t) and of(o) != of(t) for t in took):
            continue
        took.append(o)
    for o in [o for o in old if any(o is t for t in took)]:                           # (in the spec's own order)
        new.append(dict(o, id=f"p{nxt}", phrases=[], _kept=True, _kept_of=o.get("_kept_of") or asked))
        nxt += 1
        out.append(str(o["look"])[:40])
    if out:
        s["pieces"] = new
    return out


class Story:
    def __init__(self, plan_p: Path, book: Path, work: Path, keys: Path, prefix: str):
        self.plan_p, self.book, self.work, self.keys, self.prefix = plan_p, book, work, keys, prefix
        self.plan = json.loads(plan_p.read_text())
        self.timeline = chapter_timeline(book, plan_p)
        # where the film's maker put someone by hand (`bookcaster put`): written into the plan before anything reads
        # it, and that plan is the one every step is given
        sys.path.insert(0, str(HERE / "scenes"))
        import put as PUT
        puts, shots_ = PUT.read(book), PUT.read_shots(book)
        if shots_:                           # (a shot directed by hand first: who is put where holds in it too)
            log(f"{len(shots_)} shot(s) directed by hand: {PUT.apply_shots(self.plan, shots_)}")
        if puts or shots_:
            n = PUT.apply(self.plan, puts)
            work.mkdir(parents=True, exist_ok=True)
            self.plan_p = work / "plan_put.json"
            self.plan_p.write_text(json.dumps(self.plan))
            log(f"{len(puts)} person(s) put by hand ({', '.join(str(p['who']) + ' ' + str(p['at']) for p in puts)}): "
                f"{n} shot(s) changed")
        self.video = book / "work" / "video"
        self.look_p = self.video / "look.json"
        self.look = json.loads(self.look_p.read_text())
        work.mkdir(parents=True, exist_ok=True)
        keys.mkdir(parents=True, exist_ok=True)
        self.ids = [k for k, v in self.plan.items() if not k.startswith("_") and isinstance(v, list) and v]
        self.places_p, self.cast_p = work / "places.json", work / "cast.json"
        self.places = json.loads(self.places_p.read_text()) if self.places_p.exists() else {}
        self.cast = json.loads(self.cast_p.read_text()) if self.cast_p.exists() else {}
        # every place with people, in story order; then the places shown with nobody in them (a cutaway to a thing
        # or a view: nothing to stage, so drawn, not built - run_place. Left out, their shots had no key at all, 11-26)
        for pl in plan_places(self.plan, self.ids):
            if pl not in self.places:
                sl = slug_of(pl)
                self.places[pl] = {"slug": sl, "set": f"{prefix}_{sl}_01"}
        self.places_p.write_text(json.dumps(self.places, indent=1))

    # ------------------------------------------------------------ bookkeeping
    def d(self, place: str) -> Path:
        p = self.work / self.places[place]["slug"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    def done(self, place: str, step: str) -> bool:
        fp = self.d(place) / f".done_{step}"
        if not fp.exists():
            return False
        # a step whose rule changed since it ran is run again, in a place still being made (a place whose keys are
        # made stays as it is: its set failed on a spec written under the old rule, and every restart kept that spec)
        n = STEP_RULE.get(step)
        if n and f"rule {n}" not in fp.read_text() and not (self.d(place) / ".done_keys").exists():
            return False
        # the place's list of shots is the plan's: a list written for another stretch of the chapter is not this
        # plan's (11-26: a longer stretch was staged from the five shots of an earlier one, and the pass stopped on
        # a shot the plan did not have, after the cast's figures had been built for an hour and a half)
        if step == "shots" and not shots_listed(self.d(place) / "shots.txt", self.shots_of(place)):
            return False
        # a person made again since: the figures of a place are of the sheets its people had when it was cast, its
        # pictures of the LoRAs they had when it was drawn. A look given anew (a photograph, new words) made a new
        # sheet and LoRA, and the places already drawn kept the person as they had been: 151 of a poem's 166 keys
        # showed the narrator from before his photograph (12-27)
        new = self.remade_since(place, PERSON_OF_STEP.get(step), fp.stat().st_mtime)
        if new:
            said = self.__dict__.setdefault("_remade_said", set())
            if (place, step) not in said:
                said.add((place, step))
                log(f"{place}: {step} is made again: {', '.join(new)} changed since it was done "
                    f"(the {PERSON_OF_STEP[step]} is newer)")
            return False
        return True

    def remade_since(self, place: str, what: str | None, when: float) -> list:
        """The place's people whose `what` ("sheet" or "lora", a file of the book's) was written after `when`."""
        out = []
        for name in (self.people_of(place) if what else []):
            try:
                f = Path(str(self.person(name).get(what) or ""))
                if f.is_file() and f.stat().st_mtime > when:
                    out.append(name)
            except (KeyError, OSError, ValueError):
                continue                             # (no build of their own: a creature, a statue, a stand-in)
        return out

    def mark(self, place: str, step: str) -> None:
        n = STEP_RULE.get(step)
        (self.d(place) / f".done_{step}").write_text(time.strftime("%F %T") + (f" rule {n}" if n else ""))

    def shots_of(self, place: str) -> list:
        return [i for i in self.ids if self.plan[i][0].get("place") == place]      # (with or without people)

    def only_drawn(self, place: str) -> bool:
        """A place drawn, not built: one the story only glances at (DRAWN_MAX_SHOTS or fewer), or one no shot puts
        anybody in (nobody to stage)."""
        shots = self.shots_of(place)
        mine = [self.plan[i][0] for i in shots if self.plan.get(i)]
        return bool(shots) and (len(shots) <= DRAWN_MAX_SHOTS
                                or (bool(mine) and not any(s.get("people") for s in mine)))

    def people_of(self, place: str) -> list:
        names = dict.fromkeys(p["name"] for i in self.shots_of(place) for p in self.plan[i][0].get("people") or [])
        # (the book's cast only: a crowd the plan names has no sheet and no figure, and is not staged)
        return [n for n in names if n in self.look.get("characters", {})
                and (self.video / "charlora" / slug_of(n) / "build.json").exists()]

    def set_dir(self, place: str) -> Path:
        return C.LIBRARY / "set" / self.places[place]["set"]

    # ------------------------------------------------------------ the cast's facts, from the book
    def statue_of(self, name: str, beast: bool = False) -> dict | None:
        """How this person is made when they are a statue (BABY / WINGED above; beast: a creature with no rigged
        model, STATUE_BEAST): {"kind": "lying" | "aloft" | "standing", "look": the words drawn, "longest_m",
        "aloft_m"?}; None for a figure."""
        look = str(self.look["characters"].get(name) or "")
        if beast:
            sys.path.insert(0, str(HERE / "sets"))
            from place_build import no_likeness
            m_ = next((m for rx, m in STATUE_BEAST if re.search(rx, look, re.I)), STATUE_BEAST_M)
            return {"kind": "standing", "longest_m": m_,
                    "look": no_likeness(look) + "; standing on all its feet, the whole animal seen from the side at "
                    "three quarters" + ALONE}
        sys.path.insert(0, str(HERE / "sets"))
        from place_build import no_likeness
        if person_noun(look) == "baby":
            return {"kind": "lying", "longest_m": STATUE_BABY_M,
                    "look": "a tiny newborn baby lying on its back, asleep, eyes closed, " + no_likeness(look)
                    + "; the whole baby seen from above at three quarters, its face up" + ALONE}
        if WINGED.search(look):
            return {"kind": "aloft", "longest_m": STATUE_WINGED_M, "aloft_m": ALOFT_M,
                    "look": no_likeness(look) + "; standing upright, arms open, great feathered wings spread wide "
                    "to each side, the whole figure from head to feet seen from the front" + ALONE}
        return None

    def person(self, name: str) -> dict:
        """A person's build facts from the book: look line, sheet, LoRA, trigger, and the redraw's words."""
        sl = slug_of(name)
        b = json.loads((self.video / "charlora" / sl / "build.json").read_text())
        look = self.look["characters"][name]
        sheets = sorted(self.video.glob(f"refs/{sl}-*.png"))
        noun = person_noun(look)
        m = re.search(r"wearing (.+?)(?:, (?:expression|holding|face)\b|\.$|$)", look)
        wear = m.group(1).strip() if m else ""
        pos = "her" if noun in ("woman", "girl") else "his"
        short = wear.split(",")[0]
        # the book's sheets of this person in something more than their usual look (refs/<person>_<what>-<hash>.png;
        # a sheet named for a thing's absence is the usual look again)
        worn = {q.stem[len(sl) + 1:].rsplit("-", 1)[0].replace("_", " "): str(q)
                for q in sorted(self.video.glob(f"refs/{sl}_*-*.png"), key=lambda q: q.stat().st_mtime)}   # (the newest of a name)
        worn = {n: q for n, q in worn.items() if not n.startswith(("no ", "without "))}
        if b.get("kind") == "creature":
            # a creature (the book's own record of what it built a LoRA for): named by the last word of the look's
            # head phrase, said as "it", with nothing worn; staged as a library creature (step_cast)
            from shot_people import creature_phrase
            noun = (creature_phrase(look) or "the creature")[4:]
            return {"look": look, "sheet": str(sheets[0]) if sheets else b["sheet"], "lora": b["lora"],
                    "trigger": b["trigger"], "noun": noun, "slug": sl, "creature": True,
                    "words": {"noun": noun, "trigger": b["trigger"], "lora": b["lora"], "pos": "its", "subj": "it",
                              "sheet": str(sheets[0]) if sheets else b["sheet"], "wear": "", "worn_sheets": {},
                              "wear_back": f"the back of the {noun}", "back_detail": "", "creature": True}}
        st_ = self.statue_of(name)
        return {"look": look, "sheet": str(sheets[0]) if sheets else b["sheet"], "lora": b["lora"],
                "trigger": b["trigger"], "noun": noun, "slug": sl,
                "words": {"noun": noun, "trigger": b["trigger"], "lora": b["lora"],
                          "sheet": str(sheets[0]) if sheets else b["sheet"], "wear": wear, "worn_sheets": worn,
                          "as": look_person(look), **({"statue": st_["kind"]} if st_ else {}),
                          "wear_back": f"the back of {pos} {short} and the back of {pos} head",
                          "back_detail": f"the back of {pos} {short}"}}

    def wardrobe(self, name: str) -> list:
        """The person's changes of clothes over the chapter, on its clock (scenes/wardrobe.py timed rows): the book
        planner's wardrobe (its plan.json "wardrobe", with the shift for an outfit the story makes before it is worn,
        as the planner's other readers take it); [] when the book has none."""
        if not hasattr(self, "_ward"):
            self._ward = {}
            try:
                sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
                from tts_reader import video as V
                import characters as CH
                stem = self.timeline.name.split(".")[0]
                plan = json.loads((self.video / stem / "plan.json").read_text())
                paras = V.paragraphs((self.book / "chapters" / f"{stem}.txt").read_text())
                starts = V.paragraph_times(paras, json.loads(self.timeline.read_text()))
                plan = CH.made_outfits_shift(plan, paras)
                for nm in self.look.get("characters", {}):
                    k = V.wardrobe_key(plan, nm)
                    if k:
                        sids = [i for i in self.plan if not str(i).startswith("_")]
                        seen = {i: (self.plan.get(i) or [{}])[0].get("place") for i in sids if self.in_shot(nm, i)}
                        self._ward[nm] = WD.shown_in_action(WD.timed(plan["wardrobe"][k], starts), sids, seen)
            except Exception as e:                      # noqa: BLE001 - no wardrobe: everyone in their usual look
                log(f"the book's wardrobe could not be read ({e}); everyone is staged in their usual look")
        return self._ward.get(name, [])

    def in_shot(self, name: str, sid: str) -> bool:
        """The person is in the shot: listed by the plan, or its talk's speaker or listener, or one of its "who"."""
        sh_ = (self.plan.get(sid) or [{}])[0]
        return name in ({p.get("name") for p in sh_.get("people") or []} | {sh_.get("speaker"), sh_.get("listener")}
                        | set(sh_.get("who") or []))

    def outfit(self, name: str, sid: str) -> dict | None:
        """The wardrobe row in force for this person at this shot's time; None = their usual look."""
        return WD.at_shot(self.wardrobe(name), WD.shot_time(sid, (self.plan.get(sid) or [{}])[0].get("t")))

    def words_at(self, name: str, sid: str) -> dict:
        """The person's redraw words at this shot: their usual ones, or the outfit in force's (its dress, its sheet)."""
        pr = self.person(name)
        w = dict(pr["words"])
        r = None if pr.get("creature") else self.outfit(name, sid)
        if r:
            w.update(self.outfit_words(name, r))
        return w

    def outfit_words(self, name: str, r: dict) -> dict:
        pr = self.person(name)
        sys.path.insert(0, str(HERE.parents[1]))
        from tts_reader import video as V
        dress = V.worn_only(r["dress"]) or r["dress"]
        # what the variant's figure was drawn and built in (cast_char.spread_look: no headwear, nothing held): a hat
        # or helm reaches the key as a worn thing of the shot (place_spec's things), made with the face in view
        sys.path.insert(0, str(HERE / "img3d"))
        from cast_char import head_worn, spread_look
        # (a whole figure is shaped from its own drawing, so it is made in the outfit's headwear too: the outfit
        # with the thing off is another row of the wardrobe)
        whole = bool(getattr(self, "whole", True))
        head_on = whole and head_worn(dress)
        dress = spread_look("x, wearing " + dress, headwear=whole).partition("wearing ")[2] or dress
        dress = re.sub(r"\b(his|her|their)\s+usual\s+", r"\1 ", dress, flags=re.I)   # (the wardrobe's word)
        pos = "her" if pr["noun"] in ("woman", "girl") else "his"
        dress = dress[:1].lower() + dress[1:]
        short = WD.outer_garment(dress) or dress.split(",")[0]
        sheet = WD.sheet_for(pr["words"].get("worn_sheets") or {}, r["id"]) or pr["sheet"]
        return {"wear": dress, "sheet": sheet, "wear_back": f"the back of {pos} {short} and the back of {pos} head",
                "back_detail": f"the back of {pos} {short}", "head_on": head_on}

    def figure_id(self, name: str) -> str:
        if name not in self.cast:
            self.cast[name] = f"{self.person(name)['noun']}_{self.prefix}_{slug_of(name)}_auto_01"
            self.cast_p.write_text(json.dumps(self.cast, indent=1))
        return self.cast[name]

    # ------------------------------------------------------------ steps
    def step_shots(self, place):
        d = self.d(place)
        (d / "shots.txt").write_text("\n".join(self.shots_of(place)) + "\n")
        (d / "place.txt").write_text(place)
        return True

    def sheet_shown(self, place) -> list:
        """The names of the things the place's drawing shows, as its reader listed them ("Wooden stool; 1; near,
        left; ..." -> "Wooden stool"); [] for a place not drawn yet."""
        try:
            shows = json.loads((self.d(place) / "world_sheet.json").read_text()).get("shows") or []
        except (OSError, ValueError, AttributeError):
            return []
        return [n for n in (str(x).split(";")[0].strip() for x in shows) if n]

    def step_spec(self, place):
        d = self.d(place)
        try:                                 # (the spec of the plan before this one, for the looks it gave)
            before = json.loads((d / "place_spec.json").read_text())
        except (OSError, ValueError):
            before = {}
        rc = llm(f"spec_{self.places[place]['slug']}", d / "spec.log", [[
            PY, HERE / "scenes" / "place_spec.py", self.plan_p, d / "shots.txt", self.timeline, place,
            d / "place_spec.json", "--cache", d / "cache"] + self.period_args()])
        if not (d / "place_spec.json").exists() or rc not in (0, 1):    # (1: written with faults, reported there)
            return False
        # where the plan has people lying, by its own place phrases (the set builder gives each such place a bed)
        lying = list(dict.fromkeys(str(p.get("at")) for i in self.shots_of(place) for p in self.plan[i][0].get("people") or []
                                   if p.get("at") and lying_pose(p.get("pose"))))
        sp = json.loads((d / "place_spec.json").read_text())
        if not sp.get("kind"):
            # (no plan of the place came back at all: nothing can be built from it, and going on cost an hour and a
            #  half of drawing and pieces before the set builder said so, 12-27)
            log(f"{place}: no plan of the place came back ({'; '.join(sp.get('_faults') or ['no kind of place'])}); "
                f"the place stops here")
            return False
        sp["_lying_phrases"] = lying
        kept = keep_looks(before, sp)
        if kept:
            log(f"{place}: {kept} piece(s) keep the look they were first given")
        carried = keep_pieces(before, sp, self.sheet_shown(place))
        if carried:
            log(f"{place}: kept {len(carried)} piece(s) it was built with: {carried}")
        (d / "place_spec.json").write_text(json.dumps(sp, indent=1))
        return True

    def dressed(self, place, hero: Path) -> Path | None:
        """The place's picture drawn anew from its own picture, furnished to its owner's station (scenes/
        place_dress.py): only a rich or royal place; any other keeps the picture it has. The director's words
        furnish nothing: the hall of a ruler was drawn, and so built, as bare stone and trestle tables (11-20)."""
        d = self.d(place)
        slug = self.places[place]["slug"]
        if not (d / "place_spec.json").exists():
            return None
        llm(f"dress_{slug}", d / "dress.log", [[PY, HERE / "scenes" / "place_dress.py", d / "place_spec.json",
                                                d / "dress.json", "--cache", d / "cache"]])
        rec = json.loads((d / "dress.json").read_text()) if (d / "dress.json").exists() else {}
        if not rec.get("dressing"):
            return None
        from PIL import Image
        spec = json.loads((d / "place_spec.json").read_text())
        style = self.book / "art_style.txt"
        per = str(spec.get("period_words") or spec.get("period") or "").replace("_", " ").strip()
        words = DRESS_WORDS.format(
            station=rec["station"], use=rec.get("use") or "place", dressing="; ".join(rec["dressing"]),
            room=re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(spec.get("_director_room") or spec.get("room") or ""),
                        flags=re.I).strip(),
            period=f"Set in the {per} period: every object as it was then, nothing from a later time."
            if per and per != "not stated" else "",
            style=key_style(style.read_text()) if style.exists() else "")
        pid = f"concept_{self.prefix}_{slug}_d_{hashlib.sha1(words.encode()).hexdigest()[:6]}"
        pic = C.LIBRARY / "_refs" / pid / "picture.png"
        if not pic.exists():
            size = Image.open(hero).size
            line(C.IMAGE_STATION, "refs", f"draw_{pid}", d / "concept_draw.log",
                 [PY, HERE / "refs" / "ref_draw.py", "picture", pid, "--desc", words,
                  "--size", size[0], size[1], "--seed", 11, "--sources", hero])
        if pic.exists():
            log(f"{place}: its picture drawn dressed as a {rec['station']} place ({len(rec['dressing'])} things)")
            return pic
        return None

    def world_args(self, place) -> list:
        """How the place's set is built as a solid world, as the set builder's arguments: a place the book's own
        world holds (<book>/world.json) as a spot of it, else the place's own written world plan; [] with neither."""
        wf = self.book / "world.json"
        if wf.exists() and place in (json.loads(wf.read_text()).get("places") or {}):
            return ["--world", wf]
        wp = self.d(place) / "world_plan.json"
        return ["--world-plan", wp] if wp.exists() else []

    def period_args(self) -> list:
        """The book's own time and country (`bookcaster period`) for the steps that write a place: its things are
        of that time, whatever the shots' words slipped in (a stable of 4 BC had coopered barrels and a glass
        lantern because a shot line named them, 11-30)."""
        f = self.book / "period.txt"
        per = " ".join(f.read_text().split())[:200] if f.exists() else ""
        return ["--period", per] if per else []

    def mood(self) -> str:
        f = self.book / "mood.txt"
        return " ".join(f.read_text().split())[:400] if f.exists() else ""

    def sheet_measured(self, place, sp: dict, sheet):
        """A place in the open's drawing measured before its world is written (12-27): where each thing its reading
        lists stands (scenes/concept.py --shown boxes them, img3d/concept_depth.py --shown measures them by the
        depth model) and how far its view is open, into world_sheet_measured.json, which the plan's writer is
        given and held to (scenes/world_drawn.py). The writer placed every building, wall and tree by the lines'
        words ("near left", "middle distance") alone: a street drawn open to far hills had a wall built across it.
        Measured once a drawing; -> the file, or None for a room, or when the drawing could not be measured (its
        world is then written from its lines as before)."""
        if str(sp.get("kind") or "") != "outdoors":
            return None
        d = self.d(place)
        png, out, boxes = d / "world_sheet.png", d / "world_sheet_measured.json", d / "world_sheet_shown.json"
        if not png.exists():
            return None
        import concept as _CO_
        mark = _CO_.picture_mark(png)
        try:
            kept = json.loads(out.read_text())
            if kept.get("picture") == mark and kept.get("rev") == MEASURED_REV:
                return out
        except (OSError, ValueError):
            pass
        out.unlink(missing_ok=True)
        slug = self.places[place]["slug"]
        seeing("choose", f"shown_{slug}", d / "world_sheet_measured.log",
               [VENV_PY, HERE / "scenes" / "concept.py", "--shown", png, sheet, boxes, d / "place_spec.json"])
        if boxes.exists():
            line(C.IMAGE_STATION, "shape", f"sheet_measured_{slug}", d / "world_sheet_measured.log",
                 [os.environ.get("ASSETS_SHELL_PY") or PY, HERE / "img3d" / "concept_depth.py", "--shown", png, boxes, out])
        try:
            got = json.loads(out.read_text())
        except (OSError, ValueError):
            log(f"{place}: its drawing could not be measured (world_sheet_measured.log); its world is written from "
                f"what the drawing was read to show")
            return None
        out.write_text(json.dumps(dict(got, picture=mark, rev=MEASURED_REV), indent=1))
        log(f"{place}: its drawing measured: {len(got.get('things') or [])} thing(s) stand where it has them, "
            f"{len(got.get('parts') or [])} are parts of another")
        return out

    def world_plan(self, place) -> bool:
        """A place, in the open or indoors, is built as a solid world by default (indoors its shell is the world's
        own "room", seen through its open side): its plan (the big things of the place and round
        it, by kind, real size and position) is written by the directing model from the place's spec and hour
        (scenes/world_plan.py) and kept as the place's world_plan.json. A plan that still has faults is not kept:
        the place is then built from its picture."""
        d = self.d(place)
        wp, tmp = d / "world_plan.json", d / "world_plan.try.json"
        wp.unlink(missing_ok=True)
        try:
            sp = json.loads((d / "place_spec.json").read_text())
        except (OSError, ValueError):
            return False
        tod = self.place_time(place)
        sheet = self.world_sheet(place, sp, tod)
        shown = self.sheet_measured(place, sp, sheet) if sheet else None
        rc = llm(f"world_{self.places[place]['slug']}", d / "world_plan.log", [[
            PY, HERE / "scenes" / "world_plan.py", d / "place_spec.json", tmp, "--cache", d / "cache"]
            + (["--time", tod] if tod else [])
            # (the place's own drawing, read: the world is that drawing built)
            + (["--concept", sheet] if sheet else [])
            # (... and, of a place in the open, measured: each thing set down where the drawing has it)
            + (["--shown", shown] if shown else [])
            # (the feeling the film's maker asked for in its places: `bookcaster mood`)
            + (["--mood", self.mood()] if self.mood() else []) + self.period_args()])
        if rc or not tmp.exists():
            log(f"{place}: no solid world plan without faults (world_plan.log); built from its picture")
            return False
        tmp.replace(wp)
        log(f"{place}: built as a solid world of {len(json.loads(wp.read_text()).get('parts') or [])} parts")
        return True

    def world_sheet(self, place, sp: dict, tod: str):
        """A solid world's sheet: the place drawn full and dressed, in the book's style and the maker's mood
        (world_sheet.png), and what the drawing shows read from it line by line (world_sheet.json, which its
        world is written from). The keys take the drawing as their reference (run_of). -> the read file, or None
        when no drawing could be made or read (the world is then written from the place's words alone)."""
        d = self.d(place)
        s = sp.get("sheet", sp)
        style = self.book / "art_style.txt"
        per = str(s.get("period_words") or s.get("period") or "").replace("_", " ").strip()
        room = str(s.get("whole") or s.get("room") or "").strip()
        hour = f" at {tod}" if tod and tod != "day" else " by day" if tod else ""
        inside = str(s.get("kind") or "") not in ("", "outdoors")
        sty = key_style(style.read_text(), open_air=not inside) if style.exists() else ""
        # the book's own period (`bookcaster period`), else the place spec's
        pf = self.book / "period.txt"
        book_per = pf.read_text().strip() if pf.exists() else ""
        png, js = d / "world_sheet.png", d / "world_sheet.json"
        # a place's drawing, once drawn and read, is kept through a rebuild of its spec: it is what its set is built
        # from and measured against. Drawn again only when asked (`--rebuild sheet`: redo "sheet"). Its spec's words,
        # asked of the LLM again on every rebuild, drew a new drawing each time, and the set was judged against a
        # target that had moved (the quarters' drawing changed in 2 of 6 rebuilds, 12-05)
        # (... and when the film's maker asks something new of the place: `bookcaster dress`, scenes/dress.py)
        import dress as _DR_
        asked = _DR_.for_place(self.book, place)
        asked_f = d / "world_sheet.asked.txt"
        asked_was = asked_f.read_text() if asked_f.exists() else ""
        if asked != asked_was:
            log(f"{place}: the maker asks of it: {asked or '(nothing now)'}; its drawing is drawn again")
        again = "sheet" in self._redo(place, getattr(self, "redo_asked", ()))
        if asked == asked_was and sheet_kept(png, js, again):
            lacks = self.sheet_room(place, png)
            if lacks:                    # (a kept drawing is said, not drawn again: `--rebuild sheet` draws it)
                log(f"{place}: its world sheet lacks {'; '.join(lacks)} (kept as it is: --rebuild sheet draws it again)")
            return self.sheet_read(place, png, js, inside)
        said_f = d / "world_sheet.said.txt"
        said_f.unlink(missing_ok=True)
        llm(f"sheet_{self.places[place]['slug']}", d / "world_sheet_said.log", [[
            PY, HERE / "scenes" / "world_sheet.py", d / "place_spec.json", said_f, "--cache", d / "cache"]
            + (["--time", tod] if tod else []) + (["--mood", self.mood()] if self.mood() else [])
            + (["--asked", asked] if asked else [])
            + (["--period", book_per or per] if (book_per or (per and per != "not stated")) else [])])
        said = said_f.read_text().strip() if said_f.exists() else ""
        asked_f.write_text(asked) if asked else asked_f.unlink(missing_ok=True)
        if said:
            words = (SHEET_SAID_INSIDE if inside else SHEET_SAID).format(hour=hour, said=said, style=sty,
                                      period=f"in {book_per}, " if book_per else "")
        else:
            words = SHEET_WORDS.format(
                room=(f"{per[0].upper() + per[1:]}: " if per and per != "not stated" else "") + room,
                inside=re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(s.get("_director_room") or ""), flags=re.I).strip(),
                hour=hour, mood=f"Its feeling: {self.mood()}. " if self.mood() else "", style=sty)
        tag = hashlib.sha1(words.encode()).hexdigest()[:8]
        # (asked to be drawn again, it is: its words unchanged, `--rebuild sheet` kept the drawing it had and built
        # the set from it once more, 12-27. Its first picture is the library's own; what that lacks is asked for)
        if again or not (png.exists() and js.exists() and (d / "world_sheet.txt").exists()
                and (d / "world_sheet.txt").read_text() == words
                # (a sheet read before its land was asked for is read again: the land is laid from it)
                and json.loads(js.read_text()).get("land_read") == SHEET_LAND_READ
                # (a room's sheet read before it was asked whether it is seen straight on is read again)
                and (not inside or "back_yaw_deg" in json.loads(js.read_text()))):
            want = []                   # (what the drawing before this one lacked for the story: asked for by name)
            for k_, seed in enumerate(SHEET_SEEDS):
                png.unlink(missing_ok=True)
                js.unlink(missing_ok=True)
                desc = words + ((SHEET_NEEDS if inside else SHEET_NEEDS_OPEN).format(needs="; ".join(want)) if want else "")
                pid = (f"sheet_{self.prefix}_{self.places[place]['slug']}_{tag}" + (f"_s{seed}" if k_ else "")
                       + (f"_n{hashlib.sha1(desc.encode()).hexdigest()[:6]}" if want else ""))
                pic = C.LIBRARY / "_refs" / pid / "picture.png"
                if not pic.exists():
                    line(C.IMAGE_STATION, "refs", f"draw_{pid}", d / "world_sheet.log",
                         [PY, HERE / "refs" / "ref_draw.py", "picture", pid, "--desc", desc,
                          "--size", SHEET_SIZE[0], SHEET_SIZE[1], "--seed", seed])
                if not pic.exists():
                    log(f"{place}: no world sheet could be drawn (world_sheet.log); its world is written from its words")
                    return None
                shutil.copy2(pic, png)
                seeing("choose", f"sheet_{self.places[place]['slug']}", d / "world_sheet.log",
                     [VENV_PY, HERE / "scenes" / "concept.py", "--sheet", png, js] + (["--inside"] if inside else []))
                if not js.exists():
                    log(f"{place}: its world sheet could not be read (world_sheet.log); its world is written from its words")
                    return None
                # a room drawn into a corner, not straight on, is drawn again: its measure takes the back wall to
                # face the eye (the study's Victorian sheet looked into its corner, 12-04). Its turn is measured
                # from the drawing's depth (its back wall's line across the floor), not asked: the vision model
                # called a corner view straight on and a straight one not
                if inside:
                    yaw = self.sheet_yaw(place, png)
                    if yaw is not None:
                        js.write_text(json.dumps(dict(json.loads(js.read_text()), frontal=abs(yaw) <= SHEET_YAW_MOST,
                                                      back_yaw_deg=yaw), indent=1))
                square = not inside or json.loads(js.read_text()).get("frontal", True)
                # a drawing without room for what the story does there is drawn again, what it lacks asked for by
                # name (sheet_room): found only once its set was built, the quarters' one bunk for three cost 75
                # minutes of stopped staging and four rebuilds (12-07)
                lacks = self.sheet_room(place, png)
                if (square and not lacks) or k_ == len(SHEET_SEEDS) - 1:
                    if lacks:
                        log(f"{place}: its world sheet still lacks {'; '.join(lacks)}: built as it is drawn")
                    break
                if lacks:
                    want = lacks
                    log(f"{place}: its world sheet lacks {'; '.join(lacks)}: drawn again")
                else:
                    log(f"{place}: its world sheet is not seen straight on: drawn again")
            if said:                # (the set as it was described goes to the world's writer with what was read)
                js.write_text(json.dumps(dict(json.loads(js.read_text()), said=said), indent=1))
            (d / "world_sheet.txt").write_text(words)
        return self.sheet_read(place, png, js, inside)

    def sheet_room(self, place, png) -> list:
        """What a place's drawing lacks for what its story does there (scenes/concept.py room_for: a place to lie or
        sit for each person the plan lays or seats there, the things its people are put at, open floor for the most
        of them at once), asked of the drawing itself before anything is built from it; kept in
        world_sheet_room.json with the drawing it was asked of. -> the words that ask a drawing for each lack."""
        import concept as _CO_
        d = self.d(place)
        try:
            spec_ = json.loads((d / "place_spec.json").read_text())
        except (OSError, ValueError):
            spec_ = {}
        crowd = str(spec_.get("_crowd_size") or "")
        needs = _CO_.room_needs([self.plan[i][0].get("people") or [] for i in self.shots_of(place)], crowd)
        # (and the story's own fixed things of the place: the drawing must show them, concept.fixed_things)
        things = _CO_.fixed_things(spec_)
        if things:
            needs["things"] = things
        if str(spec_.get("kind") or "") == "outdoors":
            needs["open"] = True
        if not _CO_.room_asks(needs):
            return []
        nf, out = d / "world_sheet_needs.json", d / "world_sheet_room.json"
        mark = {"picture": _CO_.picture_mark(png), "needs": needs, "rev": _CO_.ROOM_REV}
        try:
            kept = json.loads(out.read_text())
        except (OSError, ValueError):
            kept = {}
        if kept.get("of") != mark:
            nf.write_text(json.dumps(needs, indent=1))
            out.unlink(missing_ok=True)
            seeing("choose", f"room_{self.places[place]['slug']}", d / "world_sheet.log",
                   [VENV_PY, HERE / "scenes" / "concept.py", "--room-for", png, nf, out])
            try:
                kept = dict(json.loads(out.read_text()), of=mark)
            except (OSError, ValueError):              # (a check that cannot run stops nothing)
                log(f"{place}: its world sheet was not asked whether it has room for its story (world_sheet.log)")
                return []
            out.write_text(json.dumps(kept, indent=1))
        return list(kept.get("lacks") or [])

    def sheet_read(self, place, png, js, inside: bool):
        """A drawn sheet read as far as this version reads one, the drawing itself unchanged: read again when it was
        read another way (its land, whether it is seen straight on), and where its surfaces are bare. -> js"""
        d = self.d(place)
        old = json.loads(js.read_text())
        if old.get("land_read") != SHEET_LAND_READ:
            seeing("choose", f"sheet_{self.places[place]['slug']}", d / "world_sheet.log",
                 [VENV_PY, HERE / "scenes" / "concept.py", "--sheet", png, js] + (["--inside"] if inside else []))
            if not js.exists():
                js.write_text(json.dumps(old, indent=1))
            # (what the sheet was drawn from, and how it was found turned, stay as they were)
            js.write_text(json.dumps(dict(json.loads(js.read_text()), **{k: old[k] for k in
                                     ("said", "frontal", "back_yaw_deg") if k in old}), indent=1))
        if inside and "back_yaw_deg" not in json.loads(js.read_text()):
            yaw = self.sheet_yaw(place, png)
            if yaw is not None:
                js.write_text(json.dumps(dict(json.loads(js.read_text()), frontal=abs(yaw) <= SHEET_YAW_MOST,
                                              back_yaw_deg=yaw), indent=1))
        said = json.loads(js.read_text()).get("said")
        said_f = d / "world_sheet.said.txt"
        if said and not said_f.exists():
            said_f.write_text(said)
        import concept as _CO_                    # (scenes/: its reading's version)
        if inside and (json.loads(js.read_text()).get("bare") or {}).get("checked") != _CO_.BARE_REV:
            # (where the room's walls, their lower band and its floor are seen bare: its surfaces are cut from there)
            seeing("choose", f"bare_{self.places[place]['slug']}", d / "world_sheet.log",
                 [VENV_PY, HERE / "scenes" / "concept.py", "--bare", png, js])
        if inside:
            self.sheet_surfaces(place)
        log(f"{place}: its world sheet shows {len(json.loads(js.read_text()).get('shows') or [])} thing(s)")
        return js

    def sheet_surfaces(self, place) -> None:
        """A drawn room's wall and floor, each drawn alone as a flat surface from the room's drawing (the image
        model, the drawing its reference) and laid as a seamless tile: world_sheet_swatches/<part>_tile.png, which
        the set's walls and floor wear (sets/place_build.py bare_walls). Cut straight from the drawing, a surface
        was a patch a few dozen pixels across, smeared over the walls: a hall of dark hewn timber stood in pale
        plaster, a steel cabin in flat grey (12-05). Drawn once a sheet; a part not drawn keeps its cut patch."""
        d = self.d(place)
        sheet, sw = d / "world_sheet.png", d / "world_sheet_swatches"
        if not sheet.exists():
            return
        said_f = d / "world_sheet.said.txt"
        said = said_f.read_text() if said_f.exists() else ""
        sys.path.insert(0, str(HERE / "scenes"))
        import world_land as WLD
        mark = {k: hashlib.sha1(sheet.read_bytes()[:65536] + f"surfaces {r}".encode()).hexdigest()[:10]
                for k, r in ROOM_SURFACE_REV.items()}
        want = {k: sw / f"{k}_drawn_{mark[k]}.png" for k in ("wall", "floor")}
        todo = {k: f for k, f in want.items() if not f.exists()}
        if todo:
            sw.mkdir(parents=True, exist_ok=True)
            jf = d / "sheet_surfaces.jsonl"
            jf.write_text("".join(json.dumps(
                {"id": f"surface_{self.places[place]['slug']}_{k}", "seed": 7, "path": str(f), "size": [1024, 1024],
                 "refs": [str(sheet)], "prompt": surface_prompt(k, WLD.said_statement(said, k))}) + "\n"
                for k, f in todo.items()))
            draw_jobs([jf], f"surfaces_{self.places[place]['slug']}", d)
        for k, f in want.items():
            tile = sw / f"{k}_tile.png"
            if not f.exists():
                tile.unlink(missing_ok=True)       # (not drawn: the cut patch, as before)
                continue
            lay_tile(place, k, f, tile)
        got = [k for k in want if (sw / f"{k}_tile.png").exists()]
        if got:
            log(f"{place}: its {' and '.join(got)} drawn as surface(s) from its drawing")

    def sheet_materials(self, place) -> None:
        """A world in the open: each material its plan builds most of (walls, huts, roofs, cloth: DRAWN_MATERIALS),
        drawn alone as a flat surface from the place's drawing and laid as a seamless tile,
        world_sheet_swatches/mat_<material>_tile.png, which the set's solids of it wear (sets/place_build.py
        solid_world_stage), as a room's walls and floor wear theirs (sheet_surfaces). (In their kit's flat colour, a
        sheepfold's drystone walls and two stone huts stood smooth pink boxes, 12-13.) Drawn once a sheet."""
        d = self.d(place)
        sheet, wp, sw = d / "world_sheet.png", d / "world_plan.json", d / "world_sheet_swatches"
        if not (sheet.exists() and wp.exists()):
            return
        plan = json.loads(wp.read_text())
        if plan.get("inside"):
            return
        sys.path.insert(0, str(HERE / "sets")) if str(HERE / "sets") not in sys.path else None
        import world_parts as _WP_
        try:
            w = _WP_.build(plan)
        except Exception as exc:          # (a plan that cannot be built here is not drawn for)
            log(f"{place}: its materials were not drawn ({type(exc).__name__}: {str(exc)[:100]})")
            return
        own = plan.get("materials") or {}
        area, on = {}, {}
        for e in w["structure"]:
            m = str(e.get("material") or "")
            # (not what lies scattered over the land: its colour is the drawing's there already, world_land)
            base = "" if m.startswith("also_") else m if m in DRAWN_MATERIALS else str((own.get(m) or {}).get("like") or "")
            sz = [float(v) for v in e.get("size_m") or []]
            if base not in DRAWN_MATERIALS or not sz:
                continue
            a = 2 * (sz[0] + sz[1]) * sz[2] + sz[0] * sz[1] if len(sz) >= 3 else sz[0] * sz[1] if len(sz) == 2 else sz[0]
            area[m] = area.get(m, 0.0) + a
            nm = re.sub(r"(_(roof|gable|north|south|east|west|\d+))+$", "", str(e.get("name") or "")).replace("_", " ")
            if nm and nm not in on.setdefault(m, []):
                on[m].append(nm)
        most = sorted(area, key=lambda m: -area[m])[:MATERIALS_DRAWN_MOST]
        if not most:
            return
        words = {m: _WP_.MATERIAL_WORDS.get(m) or _WP_.MATERIAL_WORDS.get(str((own.get(m) or {}).get("like") or ""), m)
                 for m in most}
        mark = {m: hashlib.sha1(sheet.read_bytes()[:65536] + f"material {SURFACE_REV} {m} {words[m]}".encode()).hexdigest()[:10]
                for m in most}
        want = {m: sw / f"mat_{m}_drawn_{mark[m]}.png" for m in most}
        todo = {m: f for m, f in want.items() if not f.exists()}
        if todo:
            sw.mkdir(parents=True, exist_ok=True)
            jf = d / "sheet_materials.jsonl"
            jf.write_text("".join(json.dumps(
                {"id": f"material_{self.places[place]['slug']}_{m}", "seed": 7, "path": str(f), "size": [1024, 1024],
                 "refs": [str(sheet)], "prompt": material_prompt(words[m], on.get(m) or [])}) + "\n"
                for m, f in todo.items()))
            draw_jobs([jf], f"materials_{self.places[place]['slug']}", d)
        got = [m for m, f in want.items() if f.exists() and lay_tile(place, m, f, sw / f"mat_{m}_tile.png")]
        for m in set(most) - set(got):
            (sw / f"mat_{m}_tile.png").unlink(missing_ok=True)
        if got:
            log(f"{place}: its {', '.join(got)} drawn as surface(s) from its drawing")

    def sheet_sky(self, place) -> None:
        """A world in the open by day whose drawing shows a sky that is not a clear blue one: that sky drawn alone
        from the drawing and laid as world_sheet_swatches/sky_tile.png, which the set's far walls shine with
        (sets/sky_picture.py; place_build.py solid_world_stage). Drawn once a sheet; one that is no sky is not
        worn, and the place stands under air of the sky's colour as before."""
        d = self.d(place)
        sheet, wp, sw = d / "world_sheet.png", d / "world_plan.json", d / "world_sheet_swatches"
        if not (sheet.exists() and wp.exists()) or json.loads(wp.read_text()).get("inside"):
            return
        sys.path.insert(0, str(HERE / "sets")) if str(HERE / "sets") not in sys.path else None
        import place_build as _PB_
        import sky_picture as SKP
        tile = sw / SKP.NAME
        if not _PB_.drawn_sky(sheet):
            tile.unlink(missing_ok=True)
            return
        mark = hashlib.sha1(sheet.read_bytes()[:65536] + f"sky {SKP.REV}".encode()).hexdigest()[:10]
        f = sw / f"sky_drawn_{mark}.png"
        if not f.exists():
            sw.mkdir(parents=True, exist_ok=True)
            jf = d / "sheet_sky.jsonl"
            jf.write_text(json.dumps({"id": f"sky_{self.places[place]['slug']}", "seed": 7, "path": str(f),
                                      "size": SKP.SIZE, "refs": [str(sheet)], "prompt": SKP.prompt()}) + "\n")
            draw_jobs([jf], f"sky_{self.places[place]['slug']}", d)
        got = SKP.lay(f, tile) if f.exists() else None
        if not got:
            tile.unlink(missing_ok=True)
            log(f"{place}: its sky was not drawn alone as a sky: air of its colour, as before")
            return
        log(f"{place}: its sky drawn alone from its drawing" + (f" ({got['cut']:.0%} under it cut off)" if got["cut"] else ""))

    def step_concept(self, place):
        d = self.d(place)
        # a place of a solid world takes nothing from a picture: none is read for it
        # (four minutes of reading and measuring a picture the build then set aside, 11-28)
        wf = self.book / "world.json"
        hero = self.video / "heroes" / f"{slug_of(place)}.png"
        own = wf.exists() and place in (json.loads(wf.read_text()).get("places") or {})
        if own or self.world_plan(place):
            # kept beside the place, the keys' reference for its finish (run_of): the sheet its world was written
            # from, else its plan-time picture
            sheet = d / "world_sheet.png"
            if not own and sheet.exists():
                shutil.copy2(sheet, d / "concept.png")
            elif hero.exists():
                shutil.copy2(hero, d / "concept.png")
            return True
        # (a place whose world plan kept faults is built from its picture: its own drawing, the world sheet drawn and
        # read for it, when it has one; the plan-time picture only when not. The sitting room's plan failed one
        # rebuild and the room, its set and every key went back to an October picture of another room: wood panels,
        # red curtains, leather sofas, 12-10)
        if (d / "world_sheet.png").exists():
            hero = d / "world_sheet.png"
            log(f"{place}: built from its own drawing (world_sheet.png), its world plan having faults")
        if not hero.exists():
            log(f"{place}: no concept picture ({hero.name}); built from the spec alone")
            return True
        if hero.resolve() != (d / "concept.png").resolve():
            shutil.copy2(hero, d / "concept.png")
        slug = self.places[place]["slug"]
        # (a place of wealth or rule: its picture drawn anew, dressed; its own drawing already is)
        dressed = self.dressed(place, hero) if hero.name != "world_sheet.png" else None
        if dressed:
            shutil.copy2(dressed, d / "concept.png")
        read = lambda n: seeing("choose", f"concept_{slug}{n}", d / "concept.log",          # noqa: E731
                              [VENV_PY, HERE / "scenes" / "concept.py", d / "concept.png", d / "place_spec.json",
                               d / "concept.json"])
        read("")
        if not (d / "concept.json").exists():
            return False
        # a cabin's picture with more seats abreast than the book's place has: the cabin is shaped from the picture,
        # so the concept is drawn anew from the place's own words with the book's seats (a second seat in view was
        # filled with a second pilot, 11-13; drawn from the old picture, its seats stayed and one more was added),
        # and read again; the first picture that reads right is the concept
        spec = json.loads((d / "place_spec.json").read_text())
        want = sum(1 for q in spec.get("pieces") or [] if "seat" in q.get("kind", "") or "chair" in q.get("kind", ""))
        con = json.loads((d / "concept.json").read_text())
        if con.get("space") == "cockpit" and want and int(con.get("seats_abreast") or 1) > want:
            from PIL import Image
            size = Image.open(hero).size
            style = self.book / "art_style.txt"
            words = SEATS_WORDS.format(
                room=str(spec.get("room") or "").strip(),
                inside=re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(spec.get("_director_room") or ""), flags=re.I).strip(),
                seats="a single seat in the middle, for one person" if want == 1 else f"{want} seats",
                style=key_style(style.read_text()) if style.exists() else "")
            for n in range(CONCEPT_TRIES):
                pid = f"concept_{self.prefix}_{slug}_w{n}"
                pic = C.LIBRARY / "_refs" / pid / "picture.png"
                line(C.IMAGE_STATION, "refs", f"draw_{pid}", d / "concept_draw.log",
                     [PY, HERE / "refs" / "ref_draw.py", "picture", pid, "--desc", words,
                      "--size", size[0], size[1], "--seed", 11 + n])
                if not pic.exists():
                    continue
                shutil.copy2(pic, d / "concept.png")
                (d / "concept.json").unlink()
                read(f"_{n}")
                got = json.loads((d / "concept.json").read_text()) if (d / "concept.json").exists() else {}
                log(f"{place}: concept drawn anew with {want} seat(s), seed {11 + n}: reads "
                    f"{got.get('space')}, {got.get('seats_abreast')} abreast")
                if got.get("space") == "cockpit" and int(got.get("seats_abreast") or 1) <= want:
                    break
            else:
                log(f"{place}: no picture with {want} seat(s) in {CONCEPT_TRIES} tries")
                return False
        con = json.loads((d / "concept.json").read_text())
        # (11-26: not a made floor in the open, the concept's "ground": "built": it is built as a room is, from the
        # picture it has, and no land round it is made from its picture)
        if (con.get("space") == "outdoors" or spec.get("kind") == "outdoors") and con.get("ground") != "built" and \
                (con.get("view") == "part" or con.get("cut") or str(spec.get("whole") or "").strip()):
            # (the picture of a place in the open was one door in a wall: the world made from it was bare land with
            # no building, and every key drew another background, 11-18)
            from PIL import Image
            size = Image.open(hero).size
            style = self.book / "art_style.txt"
            # (the whole place in the spec's own words, when it has them: the set sheet's may name one part only)
            room = str(spec.get("whole") or spec.get("room") or "").strip()
            per = str(spec.get("period_words") or spec.get("period") or "").replace("_", " ").strip()
            words = OPEN_ROUND_WORDS.get(str(con.get("around") or ""), OPEN_WORDS).format(
                room=(f"{per[0].upper() + per[1:]}: " if per and per != "not stated" else "") + room,
                inside=re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(spec.get("_director_room") or ""), flags=re.I).strip(),
                style=key_style(style.read_text(), open_air=True) if style.exists() else "")
            for n in range(CONCEPT_TRIES):
                pid = f"concept_{self.prefix}_{slug}_v{n}_{hashlib.sha1(words.encode()).hexdigest()[:6]}"
                pic = C.LIBRARY / "_refs" / pid / "picture.png"
                if not pic.exists():         # (its id is its words: drawn once, a later run reads it again)
                    line(C.IMAGE_STATION, "refs", f"draw_{pid}", d / "concept_draw.log",
                         [PY, HERE / "refs" / "ref_draw.py", "picture", pid, "--desc", words,
                          "--size", size[0], size[1], "--seed", 11 + n])
                if not pic.exists():
                    continue
                shutil.copy2(pic, d / "concept.png")
                (d / "concept.json").unlink()
                read(f"_v{n}")
                got = json.loads((d / "concept.json").read_text()) if (d / "concept.json").exists() else {}
                log(f"{place}: drawn as the whole place, seed {11 + n}: reads {got.get('space')}, {got.get('view')}"
                    f"{', a building cut by the edge' if got.get('cut') else ''}")
                if got:
                    got["land"] = room             # the land's words: the place's own, not the one part's
                    (d / "concept.json").write_text(json.dumps(got, indent=1))
                # (a building the edge cuts is still one piece made from the picture: the first whole view is kept)
                if got.get("view") == "whole" and got.get("space") == "outdoors":
                    break
            else:
                log(f"{place}: no picture of the whole place in {CONCEPT_TRIES} tries; the last one is kept")
        if (d / "concept.json").exists():
            if json.loads((d / "concept.json").read_text()).get("ground") == "built":
                log(f"{place}: in the open on a made floor: built as a room with no roof, its world round it")
            self.concept_depth(place)
        return (d / "concept.json").exists()

    def concept_depth(self, place) -> None:
        """A room's concept picture measured (img3d/concept_depth.py, the depth model at the image station): the
        room's size and each piece's place, into concept.json's "depth" for the set builder. A picture that cannot
        be measured leaves the builder to the room kind's table and free spots, as before."""
        d = self.d(place)
        con = json.loads((d / "concept.json").read_text())
        if con.get("space") not in ("room", "outdoors"):   # (a place in the open: where what stands on it stands)
            return
        spec = json.loads((d / "place_spec.json").read_text())
        con["_spec_kinds"] = {p["id"]: p.get("kind") for p in spec.get("pieces") or []}
        (d / "concept.json").write_text(json.dumps(con, indent=1))
        (d / "concept_depth.json").unlink(missing_ok=True)
        py = os.environ.get("ASSETS_SHELL_PY") or PY
        line(C.IMAGE_STATION, "shape", f"concept_depth_{self.places[place]['slug']}", d / "concept_depth.log",
             [py, HERE / "img3d" / "concept_depth.py", d / "concept.png", d / "concept.json", d / "concept_depth.json"])
        if (d / "concept_depth.json").exists():
            con["depth"] = json.loads((d / "concept_depth.json").read_text())
            (d / "concept.json").write_text(json.dumps(con, indent=1))
            log(f"{place}: the concept measured: room {con['depth']['room_m']}, {len(con['depth']['things'])} things placed")
        else:
            log(f"{place}: the concept could not be measured (concept_depth.log)")

    def place_time(self, place) -> str:
        """The place's time of day ("day", "dusk", "night", or "" when the story does not say), asked of the
        directing model once (scenes/place_spec.py time_of_day) and kept in the place's place_time.json."""
        d = self.d(place)
        # (the book's own word first: BOOK/place_times.json {place: day | dusk | night}, written by whoever knows
        # the story; the model read a night scene's shed as no time at all, 11-19)
        said = self.book / "place_times.json"
        if said.exists():
            try:
                t = str(json.loads(said.read_text()).get(place) or "").strip().lower()
                if t in ("day", "dusk", "night"):
                    return t
            except ValueError:
                log(f"{said} cannot be read; the model's answers are used")
        tp = d / "place_time.json"
        if not tp.exists():
            llm(f"time_{self.places[place]['slug']}", d / "time.log", [[
                PY, HERE / "scenes" / "place_spec.py", self.plan_p, d / "shots.txt", self.timeline, place, tp,
                "--cache", d / "cache", "--time-only"]])
        try:
            return str(json.loads(tp.read_text()).get("time") or "")
        except (OSError, ValueError):
            return ""

    def _build(self, place, *extra) -> int:
        d = self.d(place)
        con = ["--concept", d / "concept.json"] if (d / "concept.json").exists() else []
        # the story's solid world (<book>/world.json, sets/world_parts.py): a place it holds is built as a spot of
        # it, from every side, and takes nothing from a picture
        con = self.world_args(place) or con
        tod = self.place_time(place) if "--time" in extra else ""
        extra = tuple(x for x in extra if x != "--time") + (("--time", tod) if tod else ())
        sty = ["--style", self.book / "art_style.txt"] if (self.book / "art_style.txt").exists() else []
        # (the things the place's picture was drawn dressed with: each one placed in the set or said where it is)
        drs = ["--dress", d / "dress.json"] if con and con[0] == "--concept" and (d / "dress.json").exists() else []
        # the place's pieces built from plain solids (solid_pieces): each carries its shape into every build
        sol = ["--solid-pieces", d / "solid_pieces.json"] if (d / "solid_pieces.json").exists() else []
        # each piece's own picture cut from the place's sheet (sheet_props): what its shape is made from
        srp = (["--sheet-props", d / "world_sheet_props.json"] if (d / "world_sheet_props.json").exists()
               and "--world-plan" in [str(x) for x in con] else []) + \
            (["--sheet-looks", d / "world_sheet_looks.json"] if self.looks_kept(place)
             and "--world-plan" in [str(x) for x in con] else []) + \
            (["--sheet-depth", d / "world_sheet_depth.json"] if (d / "world_sheet_depth.json").exists()
             and "--world-plan" in [str(x) for x in con] else []) + \
            (["--sheet-fit", d / "world_sheet_fit.json"] if (d / "world_sheet_fit.json").exists()
             and (d / "world_sheet_depth.json").exists() and "--world-plan" in [str(x) for x in con] else [])
        return sh([PY, HERE / "sets" / "place_build.py", d / "place_spec.json", self.places[place]["set"]] + con
                  + drs + sty + sol + srp + list(extra), d / "place_build.log")

    def solid_pieces(self, place, kinds=None) -> int:
        """The things that stand in a place are built from plain solids by default, indoors and out: each one's
        parts (boxes, bars, balls at real size) are named by the directing model and its shape written from them
        (places/piece_parts.py), so nothing is drawn and no shape model is run for it. -> how many are. A piece
        with no plan without faults is drawn and shaped from its picture as before."""
        d = self.d(place)
        sp, tmp = d / "solid_pieces.json", d / "solid_pieces.try.json"
        # the flat things already laid as slabs with their pictures (flat_pieces: no parts) stay listed. Dropped
        # with the list, the bedroom's rug was shaped from its picture at a slant and stood a table on four legs
        # across the middle of the floor (12-08)
        try:
            flat = {k: v for k, v in json.loads(sp.read_text()).items() if isinstance(v, dict) and v.get("parts") == []}
        except (OSError, ValueError, AttributeError):
            flat = {}
        sp.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
        if self._build(place, "--emit", d / "place_spec_c.json"):
            return 0
        llm(f"parts_{self.places[place]['slug']}", d / "solid_pieces.log", [[
            PY, HERE / "places" / "piece_parts.py", d / "place_spec_c.json", tmp, "--dir", d / "solid",
            "--cache", d / "cache"]])
        if not tmp.exists():
            log(f"{place}: no piece could be planned as solids (solid_pieces.log); made from their pictures")
            if flat:
                sp.write_text(json.dumps(flat, indent=1))
            return 0
        if kinds is not None:
            # only the pieces that could not be made from their pictures (kinds: theirs). One cot refused, the
            # quarters' bunk, locker, shelf and table, all made from their pictures, were built from blocks with
            # it: a red locker and a rail bed in a room drawn grey (12-08)
            try:
                kd = {p.get("id"): p.get("kind") for p in
                      (json.loads((d / "place_spec_c.json").read_text()).get("pieces") or [])}
                got = {k: v for k, v in json.loads(tmp.read_text()).items() if kd.get(k) in kinds}
            except (OSError, ValueError, AttributeError):
                got = None
            if got is not None:
                if not got:
                    tmp.unlink(missing_ok=True)
                    if flat:
                        sp.write_text(json.dumps(flat, indent=1))
                    return 0
                tmp.write_text(json.dumps(got, indent=1))
        if flat:
            try:
                tmp.write_text(json.dumps({**flat, **{k: v for k, v in json.loads(tmp.read_text()).items()
                                                      if k not in flat}}, indent=1))
            except (OSError, ValueError, AttributeError):
                pass
        tmp.replace(sp)
        return len([v for v in json.loads(sp.read_text()).values() if not (isinstance(v, dict) and v.get("parts") == [])])

    def flat_pieces(self, place) -> int:
        """A place's flat things (a rug, a mat: a kind far lower than its footprint) are a slab of their size with
        a picture of each drawn for it from straight above (places/piece_parts.py flat_mesh), listed with the
        solid pieces: no shape model is run for them (12-04: shaped from its picture at a slant, the study's rug
        came out first 3 cm across, then a board). -> how many."""
        d = self.d(place)
        # (the place's pieces as they are built now, its sheet measured: a rug as big as its drawing has it, 12-04)
        if self._build(place, "--emit", d / "place_spec_c.json"):
            return 0
        try:
            spec = json.loads((d / "place_spec_c.json").read_text())
        except (OSError, ValueError):
            return 0
        sys.path.insert(0, str(HERE / "places"))
        import piece_parts as PP
        import pieces as PC
        K = PC.kinds()
        pf = self.book / "period.txt"
        per = pf.read_text().strip() if pf.exists() else ""
        sp = d / "solid_pieces.json"
        listed = json.loads(sp.read_text()) if sp.exists() else {}
        n = 0
        for p in (spec.get("sheet", spec)).get("pieces") or []:
            k = K.get(p.get("kind")) or {}
            sz = k.get("size_m")
            if not p.get("id") or k.get("placement") != "floor" or not sz or float(sz[2]) >= FLAT_K * max(sz[:2]):
                continue
            look = str(p.get("look") or "").split(";")[0].strip()
            words = FLAT_WORDS.format(kind=str(p["kind"]).replace("_", " "), look=look,
                                      period=f", {per}" if per else "")
            # (the very one its room's drawing shows, drawn from its own picture there: by its words the king's
            # hall's red and gold patterned rug lay as a plain brown mat, 12-06)
            # (12-06, later: off again, FLAT_FROM_CUT. Drawn with its cut beside the words, the picture kept the cut's
            # slant and whatever stood on the rug: the study's rug, right by its words, lay as a skewed part of one)
            src = p.get("source") if FLAT_FROM_CUT and p.get("source") and Path(str(p["source"])).exists() else None
            if src:
                words = FLAT_DRAWN_WORDS.format(kind=str(p["kind"]).replace("_", " ")) + " " + words
            pid = f"flat_{self.prefix}_{self.places[place]['slug']}_{p['id']}_" + hashlib.sha1(
                (words + (Path(src).read_bytes()[:65536].hex() if src else "")).encode()).hexdigest()[:8]
            pic = C.LIBRARY / "_refs" / pid / "picture.png"
            if not pic.exists():
                line(C.IMAGE_STATION, "refs", f"draw_{pid}", d / "flat_pieces.log",
                     [PY, HERE / "refs" / "ref_draw.py", "picture", pid, "--desc", words, "--size", 1024, 1024,
                      "--seed", 11] + (["--sources", src] if src else []))
            if not pic.exists():
                log(f"{place}: no picture of its {p['kind']} could be drawn (flat_pieces.log); shaped from its own")
                continue
            size = [float(v) for v in sz]
            seen = p.get("_seen_size_m")
            if seen and len(seen) == 3:
                # as wide and long as the drawing has it, within reason of its kind; as thin as its kind
                size[:2] = [round(min(FLAT_SEEN_K[1] * k, max(FLAT_SEEN_K[0] * k, float(v))), 2)
                            for v, k in zip(sorted(seen[:2], reverse=True), sorted(sz[:2], reverse=True))]
            glb = d / "flat" / f"{p['id']}_{pid[-8:]}_{size[0]:.2f}x{size[1]:.2f}.glb"
            if not glb.exists():
                PP.write_glb(PP.flat_mesh(size, pic), glb)
            listed[p["id"]] = {"glb": str(glb), "size_m": size, "parts": []}
            n += 1
        if n:
            sp.write_text(json.dumps(listed, indent=1))
            log(f"{place}: {n} flat thing(s) laid as a slab with their own picture")
        return n

    def upright_pieces(self, place) -> int:
        """A place's structural uprights (a mast, a post, a pillar, a column: UPRIGHT_RX the head of its look) are a
        plain round timber of their height, listed with the solid pieces: no drawing and no shape model. Drawn from
        its words, a cabin's "mast post, a thick vertical timber rising through the cabin" was made a model boat and
        stood in the middle of the room (12-14), as a deck's mast was a whole ship (12-10). -> how many."""
        d = self.d(place)
        try:
            spec = json.loads((d / "place_spec_c.json").read_text())
        except (OSError, ValueError):
            return 0
        sys.path.insert(0, str(HERE / "places"))
        import piece_parts as PP
        sp = d / "solid_pieces.json"
        listed = json.loads(sp.read_text()) if sp.exists() else {}
        room = spec.get("_room_m") or (spec.get("sheet", spec)).get("_room_m") or []
        n = 0
        for p in (spec.get("sheet", spec)).get("pieces") or []:
            look = str(p.get("look") or "")
            # (its own name only: the first words before a comma, never what it hangs from: "a hammock slung from
            # posts" is no post)
            head = " ".join(re.split(r"[,;(]", look, maxsplit=1)[0].split()[:UPRIGHT_HEAD_WORDS])
            if p.get("id") and p["id"] not in listed and p.get("_board") and len(p.get("_seen_size_m") or []) == 3:
                # (a board to walk on, laid by the set's builder (place_build.py boards_laid): a plain plank of
                # that size. Shaped from its picture, a harbour's ramp to its ship was a table, 12-15)
                sz = [round(float(v), 2) for v in p["_seen_size_m"]]
                parts = [{"shape": "box", "name": "board", "at": [0.0, 0.0, 0.0], "size_m": sz, "yaw_deg": 0,
                          "material": "timber"}]
                glb = d / "solid" / f"{p['id']}_board_{sz[0]:.2f}x{sz[1]:.2f}_timber.glb"
                m = PP.mesh(parts)
                if not glb.exists():
                    glb.parent.mkdir(parents=True, exist_ok=True)
                    PP.write_glb(m, glb)
                listed[p["id"]] = {"glb": str(glb), "size_m": m["size_m"], "parts": 1}
                n += 1
                continue
            if p.get("id") and p["id"] not in listed and p.get("_plain") and len(p.get("_seen_size_m") or []) == 3:
                parts = plain_parts(p["_seen_size_m"], p.get("_drawn_colour"))
                tag = "x".join(f"{float(v):.2f}" for v in p["_seen_size_m"]) + str(parts[0].get("color", ""))[1:]
                glb = d / "solid" / f"{p['id']}_plain_{parts[0]['shape']}_{tag}.glb"
                m = PP.mesh(parts)
                if not glb.exists():
                    glb.parent.mkdir(parents=True, exist_ok=True)
                    PP.write_glb(m, glb)
                listed[p["id"]] = {"glb": str(glb), "size_m": m["size_m"], "parts": 1}
                n += 1
                continue
            if not p.get("id") or p["id"] in listed or not re.search(UPRIGHT_RX, head, re.I):
                continue
            # (a post that stands free, with its own cut of the drawing to be shaped from, is made as any piece is:
            # as a plain timber a quay's mooring post, drawn weathered with its rope and wreath, stood a bare
            # cylinder beside the singer in every key, 12-15. A mast, and what runs through a room, stay plain: a
            # mast's picture shapes a boat)
            if p.get("source") and Path(str(p["source"])).exists() and not re.search(UPRIGHT_THROUGH_RX, look, re.I) \
                    and not re.search(UPRIGHT_PLAIN_RX, head, re.I):
                continue
            seen = p.get("_seen_size_m") if isinstance(p.get("_seen_size_m"), list) else None
            h = float(seen[2]) if seen and len(seen) == 3 else 0.0
            if re.search(UPRIGHT_THROUGH_RX, look, re.I) and len(room) >= 3:
                h = max(h, float(room[2]))                    # (through the room, floor to ceiling)
            h = h or UPRIGHT_H_M
            dia = round(min(UPRIGHT_D_M[1], max(UPRIGHT_D_M[0], min(seen[:2]) if seen else UPRIGHT_D_M[0])), 2)
            mat = next((m for rx, m in UPRIGHT_MATS if re.search(rx, look, re.I)), "timber")
            # (in the colour its drawing has it, where that was taken: the kit's timber is an orange brown no
            # weathered post is, and a quay's mooring post stood so beside its singer in every key, 12-15)
            col = p.get("_drawn_colour") if re.fullmatch(r"#[0-9a-fA-F]{6}", str(p.get("_drawn_colour") or "")) else None
            parts = [{"shape": "pole", "name": "upright", "from": [0.0, 0.0, 0.0], "to": [0.0, 0.0, round(h, 2)], "diameter_m": dia,
                      "material": mat, **({"color": col} if col else {})},
                     # (its head a little proud of it: a post is cut, not drawn out of a pipe)
                     {"shape": "pole", "name": "head", "from": [0.0, 0.0, round(h - 0.08, 2)], "to": [0.0, 0.0, round(h, 2)],
                      "diameter_m": round(dia * 1.08, 3), "material": mat, **({"color": col} if col else {})}]
            glb = d / "solid" / f"{p['id']}_upright_{h:.2f}x{dia:.2f}_{mat}{'_' + col[1:] if col else ''}.glb"
            m = PP.mesh(parts)
            if not glb.exists():
                glb.parent.mkdir(parents=True, exist_ok=True)
                PP.write_glb(m, glb)
            listed[p["id"]] = {"glb": str(glb), "size_m": m["size_m"], "parts": len(parts)}
            n += 1
        if n:
            sp.write_text(json.dumps(listed, indent=1))
            log(f"{place}: {n} upright(s) and board(s) built as plain timbers")
        return n

    def sheet_props(self, place) -> None:
        """Each piece of a place whose world was written from its drawn sheet is cut out of that sheet where the
        sheet shows it (scenes/concept.py sheet_props), to be shaped from its own picture: world_sheet_props.json,
        which the set builder reads. Looked for once for a sheet and its list of pieces."""
        d = self.d(place)
        sheet, out = d / "world_sheet.png", d / "world_sheet_props.json"
        if not (sheet.exists() and (d / "world_plan.json").exists()):
            out.unlink(missing_ok=True)
            return
        out.unlink(missing_ok=True)                      # (the list is made of the pieces as built without it)
        if self._build(place, "--emit", d / "place_spec_c.json"):
            return
        # (the things taken from the drawing itself, "_drawn", are no part of the list they are looked for by)
        ids = sorted(str(p.get("id")) + "|" + str(p.get("look")) for p in json.loads((d / "place_spec_c.json").read_text()).get("pieces") or []
                     if not p.get("_drawn"))
        # (SHEET_CUT_REV: raised when the cutting changes, so a sheet's pieces are cut again by it)
        tag = hashlib.sha1((sheet.read_bytes()[:65536] + "\n".join(ids + [f"rev {SHEET_CUT_REV}"]).encode())).hexdigest()[:10]
        kept = d / f"world_sheet_props.{tag}.json"
        if not kept.exists():
            seeing("choose", f"props_{self.places[place]['slug']}", d / "world_sheet_props.log",
                 [VENV_PY, HERE / "scenes" / "concept.py", "--props", sheet, d / "place_spec_c.json", kept])
        if not kept.exists():            # (said: the set is then built with none of its drawing's own things)
            log(f"{place}: its pieces could not be found in its drawing (world_sheet_props.log): none is shaped "
                f"from its own picture, and the set is not measured from the drawing")
        cuts = kept.with_suffix("")
        if kept.exists() and (cuts / "boxes.json").exists() and not (cuts / "outlines.npz").exists():
            # (each cut covered where the other things' outlines lie, not their boxes: concept.py recut)
            line(C.IMAGE_STATION, "shape", f"sheet_outlines_{self.places[place]['slug']}", d / "world_sheet_outlines.log",
                 [os.environ.get("ASSETS_SHELL_PY") or PY, HERE / "img3d" / "sheet_fit.py", "--outlines", sheet,
                  cuts / "boxes.json", cuts / "outlines.npz"])
            if (cuts / "outlines.npz").exists():
                sh([VENV_PY, HERE / "scenes" / "concept.py", "--recut", sheet, cuts], d / "world_sheet_outlines.log")
        if kept.exists():
            shutil.copy2(kept, out)
            log(f"{place}: {len(json.loads(out.read_text()))} piece(s) are shaped from their own picture in its sheet")
        self.sheet_depth(place, kept.with_suffix("") / "boxes.json")
        # (the things' fits kept with the sheet's cuts: a sheet read anew is fitted anew)
        fitk = kept.with_suffix("") / f"fit{SHEET_FIT_REV}.json"
        if fitk.exists() and (d / "world_sheet_depth.json").exists():
            shutil.copy2(fitk, d / "world_sheet_fit.json")
        else:
            (d / "world_sheet_fit.json").unlink(missing_ok=True)
        self._fit_kept = getattr(self, "_fit_kept", {})
        self._fit_kept[place] = fitk

    def sheet_fit(self, place) -> bool:
        """Each made thing of a room stood where the room's drawing has it (img3d/sheet_fit.py at the image station:
        its model turned, sized and placed on its own outline in the drawing and on the drawing's points), into
        world_sheet_fit.json, which the set builder stands the things by (sets/place_build.py fitted_pieces,
        as_fitted). A thing is fitted once for its box in the sheet and its look. -> whether the fits changed: any
        was fitted now, or one fitted before is no thing of the drawing's any more (the things' sizes are their
        fits' and the room's scale is its things': the pieces are looked through again, and one made at another
        size made at it. 12-08: the hangar's drawing was read to show its crate no more, the fit kept for it went,
        the room's scale moved by a sixth with nothing fitted anew, and its set asked for fourteen models at sizes
        nothing had been made at)."""
        d = self.d(place)
        fitk = getattr(self, "_fit_kept", {}).get(place)
        dep, out, models = d / "world_sheet_depth.json", d / "world_sheet_fit.json", d / "world_sheet_models.json"
        if not fitk or not dep.exists() or not (d / "world_sheet.png").exists():
            return False
        if str(json.loads((d / "place_spec.json").read_text()).get("kind") or "") == "outdoors":
            return False                # (a place in the open is measured, not fitted: measured_in_the_open)
        models.unlink(missing_ok=True)
        if self._build(place, "--models-out", models) or not models.exists():
            return False
        want = json.loads(models.read_text()).get("things") or {}
        try:
            had = json.loads(fitk.read_text()).get("things") or {}
        except (OSError, ValueError):
            had = {}
        key = lambda t: json.dumps([t.get("box"), t.get("look")])   # noqa: E731
        have = {k: t for k, t in had.items() if k in want and t.get("_key") == key(want[k])}
        todo = {k: t for k, t in want.items() if k not in have}
        if todo:
            part, tj = d / "world_sheet_fit.part.json", d / "world_sheet_fit.todo.json"
            part.unlink(missing_ok=True)
            tj.write_text(json.dumps({"things": todo}, indent=1))
            py = os.environ.get("ASSETS_SHELL_PY") or PY
            line(C.IMAGE_STATION, "shape", f"sheet_fit_{self.places[place]['slug']}", d / "world_sheet_fit.log",
                 [py, HERE / "img3d" / "sheet_fit.py", d / "world_sheet.png", dep, tj, part])
            try:
                got = json.loads(part.read_text()).get("things") or {}
            except (OSError, ValueError):
                got = {}
            have.update({k: dict(t, _key=key(todo[k])) for k, t in got.items() if k in todo})
            log(f"{place}: {len(got)} of {len(todo)} thing(s) stood on the drawing by their models (world_sheet_fit.log)")
        self.sheet_held(place, d / "world_sheet.png", want, have)
        stage = self.sheet_stage(place, want, have)
        fitk.write_text(json.dumps({"things": have, "frame": "set", **({"stage": stage} if stage else {})}, indent=1))
        shutil.copy2(fitk, out)
        return fits_changed(had, have, todo)

    def sheet_stage(self, place, want: dict, have: dict) -> dict:
        """Where the director wants the room's loose furniture for the scene played in it (scenes/blocking.py: one
        closed question a thing, of the directing model, from the room as its drawing has it and the place's shots'
        own words). -> {thing: {"to", "said"}}, kept with the fit; the set builder moves them (place_build
        fit_staged). Nothing where it cannot be asked."""
        d = self.d(place)
        try:
            room = json.loads((d / "world_sheet_depth.json").read_text())["room_m"]
        except (OSError, ValueError, KeyError):
            return {}
        name = lambda k: str(want[k].get("look") or "thing").split(";")[0].split(",")[0][:60]      # noqa: E731
        fixed = lambda t: bool(t.get("held") in ("built", "wall", "ceiling", "on") or t.get("_on_wall")   # noqa: E731
                               or (t.get("flat") and t.get("at_wall")) or float(t.get("z") or 0.0) >= HELD_FROM_M
                               or float(t["size_m"][2]) < 0.25)
        things = [{"id": k, "name": name(k), "xy": t["xy"], "size_m": t["size_m"], "fixed": fixed(t)}
                  for k, t in have.items() if k in want]
        said, seen = [], set()
        for i in self.shots_of(place):
            s0 = self.plan[i][0]
            for w in (s0.get("action"), s0.get("moment")):
                w = " ".join(str(w or "").split())
                if w and w not in seen:
                    seen.add(w)
                    said.append(w)
        scene = " ".join(said)[:STAGE_SCENE_CHARS]
        if not scene or not any(not t["fixed"] for t in things):
            return {}
        jf, out = d / "world_sheet_stage.todo.json", d / "world_sheet_stage.json"
        jf.write_text(json.dumps({"room_m": room, "things": things, "scene": scene}, indent=1))
        out.unlink(missing_ok=True)
        llm(f"stage_{self.places[place]['slug']}", d / "world_sheet_stage.log", [[
            PY, HERE / "scenes" / "blocking.py", jf, out, "--cache", d / "cache_blocking"]])
        try:
            got = json.loads(out.read_text())
        except (OSError, ValueError):
            log(f"{place}: the director was not asked where its furniture should stand (world_sheet_stage.log)")
            return {}
        moves = got.get("moves") or {}
        log(f"{place}: the director, of its furniture for the scene: "
            + (", ".join(f"{name(k)} {m['said']}" for k, m in moves.items() if k in want) or "all as its drawing has it")
            + f" ({len(got.get('asked') or {})} asked)")
        return moves

    def sheet_held(self, place, png, want: dict, have: dict) -> None:
        """What holds up each thing its fit stood off the floor, asked of the drawing once for each (scenes/concept.py
        held_by) and kept with its fit ("held"): the set builder stands it by that (sets/place_build.py fit_held).
        A question that cannot be asked moves nothing."""
        import concept as _CO_
        d = self.d(place)
        ask = [{"id": k, "name": str(want[k].get("look") or "thing").split(";")[0].split(",")[0][:60], "box": want[k]["box"]}
               for k, t in have.items() if k in want and want[k].get("box") and t.get("held_rev") != _CO_.HELD_REV
               and (float(t.get("z") or 0.0) >= HELD_FROM_M or askew(t))]
        if not ask:
            return
        tj, out = d / "world_sheet_held.todo.json", d / "world_sheet_held.json"
        tj.write_text(json.dumps(ask, indent=1))
        out.unlink(missing_ok=True)
        seeing("choose", f"held_{self.places[place]['slug']}", d / "world_sheet.log",
               [VENV_PY, HERE / "scenes" / "concept.py", "--held", png, tj, out])
        try:
            got = json.loads(out.read_text())
        except (OSError, ValueError):
            log(f"{place}: its drawing was not asked what holds {len(ask)} raised thing(s) up (world_sheet.log)")
            return
        for k, r in got.items():
            if k in have:
                have[k].update(held=r.get("held"), held_said=r.get("a"), held_rev=_CO_.HELD_REV)
        log(f"{place}: what holds its raised things up, by its drawing: "
            + ", ".join(f"{a_['name']} {got.get(a_['id'], {}).get('held')}" for a_ in ask))

    def sheet_yaw(self, place, png):
        """How far a room's sheet turns its back wall from square to the eye (degrees, img3d/concept_depth.py on the
        room alone), or None when it cannot be measured."""
        d = self.d(place)
        cj, out = d / "world_sheet_room.json", d / "world_sheet_yaw.json"
        cj.write_text(json.dumps({"space": "room", "spec": {}}))
        out.unlink(missing_ok=True)
        py = os.environ.get("ASSETS_SHELL_PY") or PY
        line(C.IMAGE_STATION, "shape", f"sheet_yaw_{self.places[place]['slug']}", d / "world_sheet_depth.log",
             [py, HERE / "img3d" / "concept_depth.py", png, cj, out])
        try:
            return float(json.loads(out.read_text())["back_yaw_deg"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def sheet_depth(self, place, boxes) -> None:
        """A room's world sheet measured (img3d/concept_depth.py, the depth model at the image station): the room's
        width, depth and height and where each thing stands and how big it is, as the drawing has them, into
        world_sheet_depth.json, which the set builder lays the room out by (sets/place_build.py with_world). The
        language model's plan guessed them from words: the study was 8 m by 6.5, its bookcases on the side walls
        and its fireplace small and far, its drawing's room half that, 12-04. Measured once per sheet and its
        boxes; a sheet that cannot be measured is laid out from its plan, as before."""
        d = self.d(place)
        out = d / "world_sheet_depth.json"
        s = json.loads((d / "place_spec.json").read_text())
        # (a place in the open is measured too, for where its things stand and how big: placed by its plan's spots
        # alone, a ship deck's things stood all at its middle, 12-14. sets/place_build.py measured_in_the_open)
        if not str(s.get("kind") or "") or not Path(boxes).exists():
            out.unlink(missing_ok=True)
            return
        # (DEPTH_REV: raised when the measuring changes, so each sheet is measured again by it, its cuts kept)
        kept = Path(boxes).with_name(f"depth{DEPTH_REV}.json" if DEPTH_REV else "depth.json")
        if not kept.exists():
            py = os.environ.get("ASSETS_SHELL_PY") or PY
            line(C.IMAGE_STATION, "shape", f"sheet_depth_{self.places[place]['slug']}", d / "world_sheet_depth.log",
                 [py, HERE / "img3d" / "concept_depth.py", d / "world_sheet.png", boxes, kept])
        if kept.exists():
            dp = json.loads(kept.read_text())
            # (with where the drawing shows each piece: the set's blocks are fitted to those, sets/blocks.py)
            try:
                bj = json.loads(Path(boxes).read_text())
                dp["boxes"] = {k: v["box"] for k, v in (bj.get("spec") or {}).items()
                               if isinstance(v, dict) and v.get("box")}
                # (and the windows': a wall's bare patch is cut clear of them too)
                dp["boxes"].update({f"_window{i}": w["box"] for i, w in enumerate(bj.get("seen") or []) if w.get("box")})
                dp["facings"] = bj.get("facing") or {}        # (which way each seat faces, as the drawing has it)
                import concept as _CO_                        # (their sizes as the sheet's lines are read now)
                dp["unseen"] = _CO_.unseen_in(bj)             # (the pieces the drawing does not show)
                dp["asked"] = sorted(bj.get("_spec_kinds") or {})      # (every piece the drawing was looked through for)
                dp["drawn"] = bj.get("things") or []          # (everything the drawing shows, thing by thing)
                dp["drawn"] = _CO_.said_anew(dp["drawn"], _CO_.things_lines(d / "world_sheet.png"))
                import world_plan as _WP_                     # (what someone lies in, built once: the story's own)
                gone = _WP_.bed_drawn_once(dp["drawn"], s, dp["boxes"])
                if gone:
                    log(f"{place}: what someone lies in is the story's own piece, built once: left out {gone}")
            except (OSError, ValueError):
                pass
            out.write_text(json.dumps(dp, indent=1))
            log(f"{place}: its sheet measured: room {dp.get('room_m')}, {len(dp.get('things') or {})} thing(s) placed")
        else:
            out.unlink(missing_ok=True)
            log(f"{place}: its sheet could not be measured (world_sheet_depth.log); laid out from its plan")

    def step_pieces(self, place):
        d = self.d(place)
        # the things of a place are real props, drawn and shaped (user, 11-30); what cannot be made so is built
        # from plain solids, as every piece was for a while (STORY_SOLID_PIECES=1: solids first again)
        if REAL_PROPS:
            (d / "solid_pieces.json").unlink(missing_ok=True)
            self.sheet_materials(place)
            self.sheet_sky(place)
            self.sheet_props(place)
            self.flat_pieces(place)
            self.upright_pieces(place)
            self._build(place, "--emit", d / "place_spec_c.json")
            rc = sh([PY, HERE / "places" / "generate.py", d / "place_spec_c.json"], d / "generate.log")
            if self.sheet_fit(place):
                # (each thing's size is its fit's now, and the room's scale its things': one made at another size
                # is made at it)
                self._build(place, "--emit", d / "place_spec_c.json")
                rc = sh([PY, HERE / "places" / "generate.py", d / "place_spec_c.json"], d / "generate.log")
            if not rc:
                return True
            log(f"{place}: some pieces were not made from their pictures (generate.log); those are built from plain solids")
        n = self.solid_pieces(place, not_made(d / "generate.log") if REAL_PROPS else None)
        self._build(place, "--emit", d / "place_spec_c.json")
        rc = sh([PY, HERE / "places" / "generate.py", d / "place_spec_c.json"], d / "generate.log")
        if n:
            # a solid piece that was not made (its checks, what its kind must afford) is made from its picture
            sh([PY, HERE / "places" / "piece_parts.py", d / "place_spec_c.json", d / "solid_pieces.json", "--check"],
               d / "solid_check.log")
            kept = len([v for v in json.loads((d / "solid_pieces.json").read_text()).values()
                        if not (isinstance(v, dict) and v.get("parts") == [])])     # (the flat slabs are not these)
            log(f"{place}: {kept} piece(s) built from plain solids" + (f", {n - kept} not made so: from their pictures" if kept < n else ""))
            if kept < n:
                self._build(place, "--emit", d / "place_spec_c.json")
                rc = sh([PY, HERE / "places" / "generate.py", d / "place_spec_c.json"], d / "generate.log")
        if rc:
            log(f"{place}: some pieces were not made (generate.log); the set is built with what there is")
        return True

    def step_set(self, place):
        d = self.d(place)
        if self._build(place, "--write", "--time"):
            return False
        rep = json.loads((self.set_dir(place) / "place_build_report.json").read_text())
        gone = [ph for ph, at in (rep.get("named_places") or {}).items() if not at]
        if gone:                         # a place the plan sends people to is not in the room: not a set to stage in
            log(f"{place}: the set lacks the plan's places {gone}: {(rep.get('unmet') or [])[:3]}")
            return False
        if "world" in rep and not (rep["world"] or {}).get("world"):    # a place in the open without its land and sky
            log(f"{place}: the place's world is missing: {(rep['world'] or {}).get('why')}")
            return False
        self.set_light(place, None)      # (as lit as its drawing: what earlier builds of it found, set first)
        self.set_colour(place, None)
        # (the stills of the set as it was built before are not this set's: a build that took no drawing-eye still
        # was judged, lit and painted by the one an earlier build left there, another set altogether, 12-28)
        for q in (self.set_dir(place) / "ue").glob("*_wide_*.png"):
            q.unlink(missing_ok=True)
        if sh([PY, HERE / "sets" / "build_set.py", self.set_dir(place) / "spec.json"], d / "build_set.log"):
            return False
        # (both measured of the one still, before either is moved)
        off, warm = self.light_off(place), self.colour_off(place)
        if self.set_light(place, off) | self.set_colour(place, warm):
            if sh([PY, HERE / "sets" / "build_set.py", self.set_dir(place) / "spec.json"], d / "build_set.log"):
                return False
            now = self.light_off(place)
            log(f"{place}: built again at that exposure: now {now if now is not None else 0.0:+.1f} stop(s) from its drawing")
        # a set whose own stills are nearly black is no set to stage in (three rooms lit only by a sky light that
        # does not reach inside staged every shot black, 11-16)
        from PIL import Image
        lums = [sum(Image.open(q).convert("L").resize((64, 36)).getdata()) / (64 * 36)
                for q in sorted((self.set_dir(place) / "ue").glob("*.png"))]
        if lums and max(lums) < KEY_DARK:
            log(f"{place}: the set's own stills are nearly black (brightest {max(lums):.1f} of 255)")
            return False
        self.wide_check(place)
        return True

    def eye_stills(self, place) -> list:
        """The set's stills to measure against its drawing: its drawing-eye still, or, for a set with none (a world
        in the open, not measured from its drawing), its wide stills together. (Without, an open field at night was
        never measured: its ground stood lit as by day under a black sky while its drawing is dark and firelit,
        12-13.)"""
        ue = self.set_dir(place) / "ue"
        eye = sorted(ue.glob("*_wide_eye.png"))
        return eye[:1] or sorted(q for q in ue.glob("*_wide_[0-9].png"))

    def light_off(self, place) -> float | None:
        """By how many stops the set's drawing-eye still is lighter than the place's drawing (sets/set_match.py
        ev_off), or None where there is nothing to compare."""
        eyes = self.eye_stills(place)
        sheet = self.d(place) / "world_sheet.png"
        if not eyes or not sheet.exists():
            return None
        try:
            sys.path.insert(0, str(HERE / "sets"))
            import set_match as SM
            if "_wide_eye" not in eyes[0].name:
                # (wide stills of a world in the open: their ground against the drawing's, the sky apart. Taken
                # whole, a night field's black sky outweighed its ground lit as by day, and the set was "as light as
                # its drawing", 12-13)
                from PIL import Image
                low = lambda q: (lambda im: im.crop((0, int(im.height * (1 - GROUND_SHARE)), im.width, im.height)))(
                    Image.open(q).convert("RGB"))
                return round(sum(SM.ev_off(low(sheet), low(e)) for e in eyes) / len(eyes), 2)
            return round(sum(SM.ev_off(sheet, e) for e in eyes) / len(eyes), 2)
        except Exception as exc:             # (a measure that cannot be made changes nothing)
            log(f"{place}: its set's light was not measured ({type(exc).__name__}: {str(exc)[:100]})")
            return None

    def set_light(self, place, off) -> bool:
        """The set's exposure moved so its still is as light as its drawing. off None: the shift earlier builds
        found (set_light.json) is written into the set's spec. off a number of stops: when it is LIGHT_OFF_EV or
        more, the kept shift moves by it (LIGHT_SHIFT_MOST at most either way) and is written; True then: the
        set is to be built again. (The rules lit each room by its kind and its words: one hall stood two stops
        lighter than its drawing, one cabin half a stop darker, 12-05. The lights stay as they are: the eye's
        exposure moves.)"""
        d, sp_p = self.d(place), self.set_dir(place) / "spec.json"
        keep = d / "set_light.json"
        try:
            shift = float(json.loads(keep.read_text()).get("ev_shift") or 0.0) if keep.exists() else 0.0
            spec = json.loads(sp_p.read_text())
        except (OSError, ValueError):
            return False
        if off is not None:
            if abs(off) < LIGHT_OFF_EV:
                return False
            new = max(-LIGHT_SHIFT_MOST, min(LIGHT_SHIFT_MOST, shift + off))
            if abs(new - shift) < 0.05:
                return False
            log(f"{place}: its set is {off:+.1f} stop(s) from its drawing's light: exposure moved by {new - shift:+.1f} "
                f"({new:+.1f} in all)")
            shift = new
            keep.write_text(json.dumps({**json.loads(keep.read_text() if keep.exists() else "{}"),
                                        "ev_shift": round(shift, 2)}))
        if not shift:
            return False
        base = float(spec.get("_exposure_built", spec.get("exposure_ev100") or 5.0))
        spec.update(_exposure_built=base, exposure_ev100=round(base + shift, 2))
        sp_p.write_text(json.dumps(spec, indent=1))
        return True

    def colour_off(self, place) -> float | None:
        """How much warmer the set's drawing-eye still is than the place's drawing: its middle red over its middle
        blue, over the drawing's (1.0: as warm), or None where there is nothing to compare."""
        eyes = self.eye_stills(place)
        sheet = self.d(place) / "world_sheet.png"
        if not eyes or not sheet.exists():
            return None
        try:
            return sum(warmth(e) for e in eyes) / len(eyes) / warmth(sheet)
        except Exception as exc:             # (a measure that cannot be made changes nothing)
            log(f"{place}: its set's colour was not measured ({type(exc).__name__}: {str(exc)[:100]})")
            return None

    def set_colour(self, place, warm) -> bool:
        """The set's lights made cooler or warmer so its still is as warm as its drawing, as its exposure is moved
        (set_light). warm None: what earlier builds found (set_light.json "kelvin_mul") is written into the set's
        spec. warm a ratio: off by WARM_OFF or more, the lights' colour temperatures are all multiplied by it more
        (within KELVIN_MUL), True then: the set is to be built again. (Each light's colour came from rules and
        words: the stable and the forge, lit by flame lamps alone, stood orange where their drawings are tan and
        grey, 12-06.)"""
        d, sp_p = self.d(place), self.set_dir(place) / "spec.json"
        keep = d / "set_light.json"
        try:
            kept = json.loads(keep.read_text()) if keep.exists() else {}
            mul = float(kept.get("kelvin_mul") or 1.0)
            spec = json.loads(sp_p.read_text())
        except (OSError, ValueError):
            return False
        if warm is not None:
            if abs(math.log(max(warm, 1e-3))) < math.log(1.0 + WARM_OFF):
                return False
            # (by half the way, in ratio: a still's red over blue moves faster than its lights' colour does. Moved
            # the whole way at once, an orange stable and forge stood blue-grey at the next build, 12-06)
            new = max(KELVIN_MUL[0], min(KELVIN_MUL[1], mul * warm ** WARM_STEP))
            if abs(new - mul) < 0.03:
                return False
            log(f"{place}: its set is {warm:.2f} times as warm as its drawing: its lights' colour moved by "
                f"{new / mul:.2f} ({new:.2f} in all)")
            mul = new
            keep.write_text(json.dumps({**kept, "kelvin_mul": round(mul, 3)}))
        if abs(mul - 1.0) < 0.03:
            return False
        for l in spec.get("lights") or []:
            # (not its flames: a lamp's and a fire's light keep a flame's colour, and the rest balances the room)
            if isinstance(l.get("kelvin"), (int, float)) and not l.get("flame"):
                base = float(l.get("_kelvin_built", l["kelvin"]))
                l.update(_kelvin_built=base, kelvin=int(max(1500, min(12000, base * mul))))
        sp_p.write_text(json.dumps(spec, indent=1))
        return True

    def wide_check(self, place) -> dict:
        """The set's wide pictures looked at (sets/wide_check.py: too dark, nearly empty), the measures and the
        verdict kept in its place_build_report.json, a failed set said loudly. It stops nothing: sets that
        rendered nearly black or as bare ground were recorded "ok" and staged in unseen (11-27)."""
        try:
            sys.path.insert(0, str(HERE / "sets"))
            import wide_check as WC
            res = WC.check_set(self.set_dir(place) / "ue")
            rp = self.set_dir(place) / "place_build_report.json"
            rp.write_text(json.dumps({**json.loads(rp.read_text()), "wide_check": res}, indent=1))
        except Exception as exc:         # (a check that cannot run is no reason to lose the set)
            log(f"{place}: the set's wide pictures were not checked ({type(exc).__name__}: {str(exc)[:120]})")
            return {}
        if WC.fault_line(place, res):
            log(WC.fault_line(place, res))
        self.set_match(place)
        self.set_seen(place)
        self.set_like(place)
        self.set_paint(place)
        return res

    def set_match(self, place) -> None:
        """The set's drawing-eye still beside the place's drawing, by numbers (sets/set_match.py: the whole
        picture's and each drawn thing's light, colour and shape, and one score): kept as set_match.json, one line
        to set_match_history.jsonl a build, so a room is seen to get better or worse. It stops nothing."""
        d = self.d(place)
        eye = next(iter(sorted((self.set_dir(place) / "ue").glob("*_wide_eye.png"))), None)
        sheet, dep, out = d / "world_sheet.png", d / "world_sheet_depth.json", d / "set_match.json"
        if not eye or not sheet.exists() or not dep.exists():
            return
        out.unlink(missing_ok=True)
        sh([VENV_PY, HERE / "sets" / "set_match.py", sheet, eye, dep, out], d / "set_match.log")
        try:
            res = json.loads(out.read_text())
        except (OSError, ValueError):
            log(f"{place}: its set was not measured against its drawing (set_match.log)")
            return
        w = res["whole"]
        with open(d / "set_match_history.jsonl", "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M"), "score": res["score"], **w,
                                "things": len(res["things"])}) + "\n")
        worst = ", ".join(f"{res['things'][k].get('name')} ({res['things'][k]['shape']:+.2f})" for k in res["worst"][:3])
        log(f"{place}: its set against its drawing: score {res['score']:.0f} of 100 (light {w['light']:+.0f}, colour "
            f"{w['colour']:.0f}, shape {w['shape']:+.2f}); least alike: {worst}")

    def set_like(self, place) -> None:
        """Each piece the drawing boxes set beside the model made for it (scenes/concept.py set_like): one that is not
        the same kind of thing built the same way is said, and its shape in the drawing's own words kept in
        world_sheet_looks.json, for the next build to make it again from them (sets/place_build.py --sheet-looks),
        once a piece (a piece already given its words is only said). It stops nothing (12-04: the quarters'
        fold-down table on a wall bracket was built as a trestle table, and only the user saw it)."""
        d = self.d(place)
        sheet, out, lk = d / "world_sheet.png", d / "set_like.json", d / "world_sheet_looks.json"
        rp = self.set_dir(place) / "place_build_report.json"
        if not sheet.exists() or not rp.exists():
            return
        out.unlink(missing_ok=True)
        seeing("choose", f"like_{self.places[place]['slug']}", d / "set_like.log",
             [VENV_PY, HERE / "scenes" / "concept.py", "--set-like", sheet, self.set_dir(place), C.LIBRARY,
              d / "set_like", out])
        try:
            res = json.loads(out.read_text())
            rp.write_text(json.dumps({**json.loads(rp.read_text()), "set_like": res}, indent=1))
        except (OSError, ValueError):
            log(f"{place}: the set's pieces were not set beside their drawing (set_like.log)")
            return
        bad = {k: r for k, r in res.items() if not r.get("like")}
        if not bad:
            return
        log(f"{place}: unlike its drawing: " + "; ".join(f"{r['name']} ({r.get('why', '')[:80]})" for r in bad.values()))
        have = self.looks_kept(place)
        # (a piece made again and still not the drawing's thing: the shape model does not make it. The next build
        # has it as a plain solid of the size and colour the drawing measures (upright_pieces, "_plain"), which
        # is what a hand-written rule did for one named thing at a time: a quay's ramp made a table twice, 12-15)
        again = plain_next(have, bad)
        if again:
            have = {**have, "_plain": sorted(set(have.get("_plain") or []) | set(again))}
            lk.write_text(json.dumps(have, indent=1))
            log(f"{place}: {len(again)} piece(s) made again and still unlike: plain solids of their drawn size "
                f"next: {', '.join(again)}")
        new = {k: r["look"] for k, r in bad.items() if r.get("look") and k not in have}
        if new:
            import concept as _CO_
            kinds = {str(p.get("id")): str(p.get("kind")) for p in self.spec_pieces(place)}
            lk.write_text(json.dumps({**have, **new, "_picture": _CO_.picture_mark(sheet),
                                      "_kinds": {**(have.get("_kinds") or {}), **{k: kinds.get(k, "") for k in new}}},
                                     indent=1))
            log(f"{place}: {len(new)} piece(s) to be made again from the drawing's words: {', '.join(new)}")

    def spec_pieces(self, place) -> list:
        try:
            return json.loads((self.d(place) / "place_spec.json").read_text()).get("pieces") or []
        except (OSError, ValueError):
            return []

    def looks_kept(self, place) -> dict:
        """The words kept for the pieces a set check found unlike their drawing (world_sheet_looks.json), where they
        are still that drawing's and those pieces': {} and the file set aside when it was written of another
        drawing or before drawings were marked, and without the pieces whose kind has changed since. Kept by piece
        id alone, the quarters' words outlived their drawing: its new drawing's bed, fitted at 0.90, was to be made
        again and left out of the set, and its chair, given an old locker's words ("a wall-mounted metal cabinet
        with a hinged door"), was matched to the drawing's door and stood there as a closet (the user, 12-07)."""
        import concept as _CO_
        d = self.d(place)
        lk = d / "world_sheet_looks.json"
        try:
            have = json.loads(lk.read_text())
        except (OSError, ValueError):
            return {}
        if have.get("_picture") != _CO_.picture_mark(d / "world_sheet.png"):
            lk.replace(d / "world_sheet_looks.old.json")
            log(f"{place}: the words kept for pieces unlike an earlier drawing are set aside (world_sheet_looks.old.json)")
            return {}
        kinds = {str(p.get("id")): str(p.get("kind")) for p in self.spec_pieces(place)}
        was = have.get("_kinds") or {}
        gone = [k for k in have if not k.startswith("_") and was.get(k) != kinds.get(k)]
        if gone:
            have = {k: v for k, v in have.items() if k not in gone}
            have["_kinds"] = {k: v for k, v in was.items() if k not in gone}
            lk.write_text(json.dumps(have, indent=1))
        return have if any(not k.startswith("_") for k in have) else {}

    def set_paint(self, place) -> None:
        """The set's drawing-eye still painted as a key would be (tools/qwen_image.py: the still as the start, its
        outlines as the control, the place's own drawing as the reference, the drawing's words and the book's art
        style), beside the set as <id>_wide_eye_painted.png: what a key of this set looks like, to be set beside the
        drawing (12-04 user: "try 'painting' the 3d frame as the keyframe generator will"). It stops nothing."""
        d = self.d(place)
        ue = self.set_dir(place) / "ue"
        eye = next(iter(sorted(ue.glob("*_wide_eye.png"))), None)
        words_f, sheet = d / "world_sheet.txt", d / "world_sheet.png"
        if not eye or not words_f.exists() or not sheet.exists():
            return
        out = eye.with_name(eye.stem + "_painted.png")
        out.unlink(missing_ok=True)
        job = {"id": f"setpaint_{self.places[place]['slug']}", "prompt": words_f.read_text().strip(), "seed": 7,
               "path": str(out), "size": list(SHEET_SIZE), "refs": [str(sheet)],
               "control": {"image": str(eye), "type": "canny", "scale": SET_PAINT_CONTROL},
               "init": {"image": str(eye), "strength": SET_PAINT_STRENGTH}}
        jf = d / "set_paint.jsonl"
        jf.write_text(json.dumps(job) + "\n")
        draw_jobs([jf], f"setpaint_{self.places[place]['slug']}", d)
        log(f"{place}: its set painted as a key would be: {out.name}" if out.exists()
            else f"{place}: its set could not be painted (setpaint logs)")

    def set_seen(self, place) -> None:
        """The things the place's drawing shows, looked for in its set's wide pictures (scenes/concept.py
        set_seen): what none shows is said, and kept in its place_build_report.json. It stops nothing."""
        d = self.d(place)
        sheet, out = d / "world_sheet.json", d / "set_seen.json"
        rp = self.set_dir(place) / "place_build_report.json"
        if not sheet.exists():
            return
        out.unlink(missing_ok=True)
        seeing("choose", f"seen_{self.places[place]['slug']}", d / "set_seen.log",
             [VENV_PY, HERE / "scenes" / "concept.py", "--set-seen", self.set_dir(place) / "ue", sheet, out])
        try:
            res = json.loads(out.read_text())
            rp.write_text(json.dumps({**json.loads(rp.read_text()), "set_seen": res}, indent=1))
        except (OSError, ValueError):
            log(f"{place}: the set was not looked over for its drawing's things (set_seen.log)")
            return
        if res.get("missing"):
            log(f"{place}: its drawing shows what its set does not: {', '.join(res['missing'])}")

    def _cast_cmd(self, name):
        fid, pr = self.figure_id(name), self.person(name)
        w = self.work / "cast" / pr["slug"]
        w.mkdir(parents=True, exist_ok=True)
        return fid, w, [PY, HERE / "img3d" / "cast_char.py", "--id", fid, "--sheet", pr["sheet"], "--look", pr["look"],
                        "--lora", pr["lora"], "--trigger", pr["trigger"], "--work", w / "w",
                        "--scene-tool", HERE / "scenes"] + (
                            # (what the usual look puts on the head is part of a whole figure, as it is of a
                            # wardrobe variant's: built bare-headed, a man's hat was the redraw's to invent in
                            # every key, and it wore it in the wide shots and not in the close ones, 11-27)
                            ["--whole", "--headwear"] if getattr(self, "whole", True) else ["--metahuman"])

    def _head_due(self, name, w) -> bool:
        """Whether this person's usual look puts a thing on their head that their whole figure was not made in."""
        if not getattr(self, "whole", True) or (w / "headwear_drawn").exists():
            return False
        sys.path.insert(0, str(HERE / "img3d")) if str(HERE / "img3d") not in sys.path else None
        from cast_char import head_worn
        return head_worn(str(self.person(name)["look"]).partition("wearing ")[2])

    def _head_mark(self, name, w) -> None:
        if self._head_due(name, w) and self._built(name):
            (w / "headwear_drawn").write_text(time.strftime("%F %T"))

    def _variant_cmd(self, name, r):
        """A wardrobe variant's figure: the same person on the base figure's MetaHuman, drawn in the outfit (the
        book's own sheet of them in it when it has one, else the usual sheet with the outfit's words), recorded as
        a variant of the base figure (staging_pass.variants offers it)."""
        base, pr = self.figure_id(name), self.person(name)
        bw = self.work / "cast" / pr["slug"] / "w"
        bj = json.loads((C.LIBRARY / "character" / base / "character.json").read_text())
        mh = str(bj.get("rebuild_from") or "").rsplit("/", 1)[-1]
        ch = json.loads((bw / "choices.json").read_text()) if (bw / "choices.json").exists() else {}
        bp = (ch.get("mh_build") or {}).get("blueprint") or f"/Game/MetaHumans/{mh}/BP_{mh}"
        fbx = bw / "fbx"                                 # (the base build's body and head of that MetaHuman)
        if ch.get("body_library"):                       # (a base figure on the library's body of its kind)
            fbx = C.LIBRARY / "presets" / "bodies" / mh / "fbx"
        ow = self.outfit_words(name, r)
        vid = WD.variant_id(base, r["id"])
        w = self.work / "cast" / pr["slug"] / r["variant"]
        w.mkdir(parents=True, exist_ok=True)
        return vid, w, [PY, HERE / "img3d" / "cast_char.py", "--id", vid, "--sheet", ow["sheet"],
                        "--look", WD.variant_look(pr["look"], ow["wear"]), "--lora", pr["lora"], "--trigger",
                        pr["trigger"], "--work", w / "w", "--scene-tool", HERE / "scenes", "--mh", mh, "--mh-fbx", fbx,
                        "--mh-blueprint", bp, "--variant-of", base] + (
                            ["--whole", "--headwear"] if getattr(self, "whole", True) else ["--metahuman"])

    def _cast_variants(self, place, name) -> dict:
        """The person's wardrobe variants worn in this place's shots (each built once for the book):
        {variant: (figure id or None when its build failed, the row)}."""
        out = {}
        for i in self.shots_of(place):
            # (in the shot: listed by the plan, or its talk's speaker or listener, or one of its "who": a talk shot
            # lists nobody, and an outfit first worn in talk shots was never built, so its wearer was drawn in his
            # usual clothes, 11-17)
            sh_ = self.plan[i][0]
            if name not in {p["name"] for p in sh_.get("people") or []} | {sh_.get("speaker"), sh_.get("listener")} \
                    | set(sh_.get("who") or []):
                continue
            r = self.outfit(name, i)
            if not r or r["variant"] in out:
                continue
            vid, w, cmd = self._variant_cmd(name, r)
            ok = (C.LIBRARY / "character" / vid / "character.json").exists()
            if not ok and not failed_before(w, self.look["characters"][name]):
                log(f"{place}: {name}'s figure in {r['id']} ({vid})")
                self._fit_mark(w)                # (built now with every fitting rule)
                if sh(cmd + ["--until", "seats"], w / "run.log") and \
                        not (C.LIBRARY / "character" / vid / "character.json").exists():
                    sh(cmd + ["--from", "draw", "--until", "seats"], w / "run.log")
                ok = (C.LIBRARY / "character" / vid / "character.json").exists()
                if ok:
                    (w / "sheet_used.txt").write_text(str(self.outfit_words(name, r).get("sheet") or ""))
                if not ok:
                    log(f"{place}: no figure for {name} in {r['id']} ({vid}); see {w / 'run.log'}")
                    fail_mark(w, self.look["characters"][name])
            # (a variant built from another sheet of the outfit than the book has now is drawn and shaped again,
            # once: Helen's veiled sheet was drawn anew with the veil over her face, and her figure kept the bare
            # face of the old one, 12-10)
            sheet_now = str(self.outfit_words(name, r).get("sheet") or "")
            used_f = w / "sheet_used.txt"
            if ok and used_f.exists() and sheet_now and used_f.read_text().strip() != sheet_now:
                log(f"{place}: {name} in {r['id']}: made again from its new sheet ({Path(sheet_now).name})")
                if sh(cmd + ["--from", "draw", "--until", "seats"], w / "run.log") == 0:
                    self._fit_mark(w)
                    used_f.write_text(sheet_now)
            elif ok and sheet_now and not used_f.exists():
                # (one built before this was recorded: its sheet is the one whose words it was drawn in, if the
                # sheet's file is older than the figure; else it is made again)
                built_t = (C.LIBRARY / "character" / vid / "character.json").stat().st_mtime
                if Path(sheet_now).exists() and Path(sheet_now).stat().st_mtime > built_t:
                    log(f"{place}: {name} in {r['id']}: made again from its newer sheet ({Path(sheet_now).name})")
                    if sh(cmd + ["--from", "draw", "--until", "seats"], w / "run.log") == 0:
                        self._fit_mark(w)
                        used_f.write_text(sheet_now)
                else:
                    used_f.write_text(sheet_now)
            hw_key = figure_rules(self.look["characters"][name]) + "|" + str(self.outfit_words(name, r).get("head_on"))
            hw_failed = (w / "headwear_failed").exists() and (w / "headwear_failed").read_text() == hw_key
            if ok and self.outfit_words(name, r).get("head_on") and not (w / "headwear_drawn").exists() and not hw_failed:
                # a figure built before an outfit's headwear was part of it: drawn and shaped again, once
                log(f"{place}: {name} in {r['id']}: made again wearing its headwear")
                if sh(cmd + ["--from", "draw", "--until", "seats"], w / "run.log") == 0:
                    self._fit_mark(w)
                    (w / "headwear_drawn").write_text(time.strftime("%F %T"))
                else:
                    # (the figure made before stays, bare-headed, and so does the thing set on its head)
                    log(f"{place}: {name} in {r['id']}: NOT made with its headwear; see {w / 'run.log'}")
                    # (not tried again with the same look and headwear: it took twelve minutes of every run to
                    # fail the same way, 11-30)
                    (w / "headwear_failed").write_text(hw_key)
            if ok:
                self._hands_again(f"{name} in {r['id']}", w, cmd)
            out[r["variant"]] = (vid if ok else None, r)
        return out

    FITS = ("hands_again", "head_again", "depth_again", "width_again", "trim_again", "sleeve_again", "neck_again", "coat_again", "skirt_again", "neck2_again", "reach_again", "socket_again", "rest_again", "wrist_again", "wrist2_again")     # the fittings a whole figure has had since its first build, by marker

    def _hands_again(self, who, w, cmd) -> None:
        """A whole figure built before a fitting rule changed is made again from its fitting, once per rule (FITS):
        before its hands were jointed the statue's own fused hands stayed open round every handle (11-18); before
        its head followed the head joint by the head's own line its ears and nape followed the shoulders and stood
        out as points when the arms came down (11-19). A figure built new has them all (_fit_mark)."""
        ch = w / "w" / "choices.json" if (w / "w" / "choices.json").exists() else w / "choices.json"
        if not getattr(self, "whole", True) or not ch.exists() or all((w / f).exists() for f in self.FITS):
            return
        self._fit_mark(w)
        try:                             # (a figure whose last remake failed has no drawing chosen: nothing to fit from;
            #                              the fitting crashed on it in every run, the youngest shepherd's cloak, 12-09)
            dr_ = json.loads((ch.parent / "gate.json").read_text()).get("chosen")
        except (OSError, ValueError):
            dr_ = None
        if not dr_:
            log(f"{who}: its figure has no chosen drawing to be fitted again from; it stays as it is")
            return
        log(f"{who}: its figure is fitted again (jointed hands, the head on the head joint, its depth and breadth "
            f"the body's, a loose sleeve on its arm)")
        if sh(cmd + ["--from", "combo", "--until", "seats"], w / "run.log"):
            log(f"{who}: the fitting again FAILED; see {w / 'run.log'}")

    FACE_REMAKES = 2                 # how often a figure is made again for a blank eye (then it stays, and is said)

    def _face_blank(self, name, w) -> bool:
        """Whether a whole figure's face, as the engine shows it close, has an eye blank (scenes/concept.py
        face_seen, asked once of each close view and kept beside it), and it has not been made again for that
        FACE_REMAKES times already. No close view, no plain answer or a question that cannot be asked: no."""
        if not getattr(self, "whole", True):
            return False
        w = Path(w)
        close = next(iter(sorted((w / "w" / "scenes").glob("check_*/close.png")) or sorted((w / "scenes").glob("check_*/close.png"))), None)
        if close is None:
            return False
        import concept as _CO_
        fj = close.with_name("face.json")
        try:
            got = json.loads(fj.read_text())
        except (OSError, ValueError):
            got = {}
        if got.get("rev") != _CO_.FACE_REV or got.get("of") != close.stat().st_mtime_ns:
            fj.unlink(missing_ok=True)
            seeing("choose", f"face_{w.name}", w / "face.log", [VENV_PY, HERE / "scenes" / "concept.py", "--face", close, fj])
            try:
                got = dict(json.loads(fj.read_text()), of=close.stat().st_mtime_ns)
            except (OSError, ValueError):
                log(f"{name}: its figure's face was not looked at ({w / 'face.log'})")
                return False
            fj.write_text(json.dumps(got, indent=1))
        if got.get("eyes") is not False:
            return False
        n = w / "face_remakes"
        done = int(n.read_text() or 0) if n.exists() else 0
        if done >= self.FACE_REMAKES:
            log(f"{name}: its figure's face still has a blank eye after {done} remake(s) ({got.get('a')}); it stays")
            return False
        n.write_text(str(done + 1))
        return True

    def _fit_mark(self, w) -> None:
        for f in self.FITS:
            if not (w / f).exists():
                (w / f).write_text(time.strftime("%F %T"))

    def _sheet_newer(self, name) -> bool:
        """Whether the person's sheet was drawn after their figure's record was written."""
        try:
            rec = C.LIBRARY / "character" / self.cast[name] / "character.json"
            return Path(self.person(name)["sheet"]).stat().st_mtime > rec.stat().st_mtime
        except (OSError, KeyError, TypeError):
            return False

    def _built(self, name) -> bool:
        if name in self.cast and CRE.is_id(self.cast[name]):            # a library creature with its rig
            return CRE.rig(C.LIBRARY, self.cast[name]) is not None
        rec = self._figure_rec(name)
        # a figure the vision model saw unclothed is no figure: never staged (img3d/clothed.py, 12-01)
        return rec is not None and (rec.get("clothed") or {}).get("clothed") is not False

    def _figure_rec(self, name):
        try:
            return json.loads((C.LIBRARY / "character" / self.cast[name] / "character.json").read_text())
        except (KeyError, OSError, ValueError):
            return None

    def _look_changed(self, name) -> bool:
        """Whether the person's look line is not the one their figure was made from (a look changed after the figure
        was made: the singer's sleeves, 11-30, were never seen by his figure, whose arms stayed hidden)."""
        rec = self._figure_rec(name) or {}
        built = str(rec.get("note") or "").partition("from the sheet: ")[2]
        norm = lambda t: " ".join(str(t).split()).rstrip(". ").lower()      # noqa: E731
        return bool(built) and norm(built) != norm(self.person(name)["look"])

    def _sheet_changed(self, name) -> bool:
        """Whether the person's sheet is not the one their figure was made from (a sheet redrawn in place by the
        sheet check: 12-11, Elsie's cartoon face). A figure made before the record kept the sheet's bytes: the
        sheet written after the figure's record."""
        rec, sheet = self._figure_rec(name), Path(str(self.person(name).get("sheet") or ""))
        if rec is None or not sheet.is_file():
            return False
        if rec.get("sheet_sig"):
            import hashlib
            return rec["sheet_sig"] != hashlib.sha1(sheet.read_bytes()).hexdigest()[:16]
        try:
            return sheet.stat().st_mtime > (C.LIBRARY / "character" / self.cast[name] / "character.json").stat().st_mtime
        except (KeyError, OSError):
            return False

    def _clothed_due(self, name, w) -> bool:
        """Whether the figure must be made again because the drawing it was shaped from is unclothed. A figure made
        before the check is asked about once (its record then says)."""
        rec = self._figure_rec(name)
        if rec is None:
            return False
        if rec.get("clothed") is None:
            draw_ = str((rec.get("choices") or {}).get("drawing") or "")
            pic = next(iter(sorted((w / "w" / "draw").glob(f"run*/{draw_}"))), None) if draw_ else None
            sys.path.insert(0, str(HERE / "img3d")) if str(HERE / "img3d") not in sys.path else None
            import clothed as CL
            if pic is None:
                log(f"{name}: the drawing the figure was shaped from is not there to look at; made again")
                rec["clothed"] = CL.record(draw_ or "?", False)
            else:
                q = w / "clothed_check.jsonl"
                q.write_text(CL.questions([pic]))
                lg = w / "clothed_check.log"
                root = HERE.parents[1]
                inner = f"env HSA_CU_MASK=$HIP_VISIBLE_DEVICES:0-38 {IGPU_PY} -I tools/vl_judge.py < {q}"
                line("igpu", "check", f"clothed_{w.name}", lg,
                     ["bash", "-c", f"cd {root} && bash {CARD_SH} igpu bash -c {inner!r}"])
                got = CL.answers(lg.read_text() if lg.exists() else "")
                if str(pic) not in got:              # (not answered: asked again next time, staged meanwhile)
                    log(f"{name}: the figure's drawing could not be looked at ({lg})")
                    return False
                rec["clothed"] = CL.record(pic, got[str(pic)])
            (C.LIBRARY / "character" / self.cast[name] / "character.json").write_text(json.dumps(rec, indent=1))
        return rec["clothed"].get("clothed") is False

    def statues(self) -> dict:
        """{name: {"asset", "look", "kind", "aloft_m"?}}: the people made as statues (work/video/engine/statues.json)."""
        p = self.work / "statues.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _cast_statue(self, place, name, beast: bool = False) -> dict | None:
        """The person made once for the book as a plain-mesh figure from their own words (STATUE): a library prop
        (places/generate.py: drawn, shaped, baked, imported), made again when the words change. -> the statue's
        record, None when it could not be made."""
        want = self.statue_of(name, beast)
        have = self.statues().get(name)
        if have and have.get("look") == want["look"] and (C.LIBRARY / "prop" / have["asset"] / "asset.json").exists():
            return have
        pr = self.person(name)
        w = self.work / "cast" / pr["slug"] / "statue"
        w.mkdir(parents=True, exist_ok=True)
        pcs = [{"id": "s1", "kind": "hand_thing", "longest_m": want["longest_m"], "look": want["look"]}]
        (w / "spec.json").write_text(json.dumps({"pieces": pcs}, indent=1))
        sh([PY, HERE / "places" / "generate.py", w / "spec.json"], w / "generate.log")
        sys.path.insert(0, str(HERE / "places"))
        import pieces as P
        r = P.resolve(pcs, P.load_records(C.LIBRARY))["pieces"][0]
        if r["status"] != "library":
            log(f"{place}: {name}'s statue could not be made (see {w / 'generate.log'})")
            return None
        rec = {"asset": r["asset_id"], "look": want["look"], "kind": want["kind"],
               **({"aloft_m": want["aloft_m"]} if want.get("aloft_m") else {})}
        allr = self.statues()
        allr[name] = rec
        (self.work / "statues.json").write_text(json.dumps(allr, indent=1))
        log(f"{place}: {name} is made as a statue ({want['kind']}): {r['asset_id']}")
        return rec

    def _cast_creature(self, place, name) -> bool:
        """A creature of the book is the library's rigged creature made for its look: the directing model picks it
        among the rigged creatures from the look line and their own descriptions (characters/creature_cast.py); the
        cast records it as "creature/<id>", once for the book. A creature the library has no model for is not
        made here (reported)."""
        if self._built(name):
            return True
        pr = self.person(name)
        w = self.work / "cast" / pr["slug"]
        w.mkdir(parents=True, exist_ok=True)
        out = w / "creature_cast.json"
        out.unlink(missing_ok=True)
        llm(f"creature_{pr['slug']}", w / "creature_cast.log", [[
            PY, HERE / "characters" / "creature_cast.py", "--look", pr["look"], "--out", out, "--cache", w / "cache"]])
        got = json.loads(out.read_text()).get("asset") if out.exists() else None
        if not got or CRE.rig(C.LIBRARY, got) is None:
            log(f"{place}: the library has no rigged creature made for {name}'s look (see {out}); making one is "
                f"not part of this flow yet")
            return False
        self.cast[name] = got
        self.cast_p.write_text(json.dumps(self.cast, indent=1))
        (w / "FAILED").unlink(missing_ok=True)             # (a figure build tried before the creature route)
        log(f"{place}: {name} is cast as the library's {got}")
        return True

    def _cast_phased(self, place, jobs, CC):
        """The place's figures that are drawn and shaped, made in three phases, so that the drawing model and the
        shape generator are each loaded once for all of them and neither card is asked for by a step that cannot
        have it: (A) each new figure's sheet read (the image card), then their rigged bodies (the engine's card)
        while the drawing model is already loading on the image card; (B) every figure's drawings and shape, the
        two models kept loaded on their own cards from figure to figure; (C) each figure's outfit fitted, imported
        and seated. (Figure by figure, each one loaded the drawing model for itself: two minutes
        of loading a figure, 11-28.) Each job: {"name", "w", "base", "kind": "fresh" | "sheet" | "head"}."""
        from concurrent.futures import ThreadPoolExecutor
        fresh = [j for j in jobs if j["kind"] == "fresh"]
        if fresh:
            log(f"{place}: figures, phase A: the sheets of {[j['name'] for j in fresh]} are read")
            for j in fresh:                      # (the image card's, before the drawing model takes it)
                sh(j["base"] + ["--until", "choose"], j["w"] / "run.log")
        d = self.work / "cast" / "_sessions"
        d.mkdir(parents=True, exist_ok=True)
        # the drawing model starts loading now; the rigged bodies are built on the other card meanwhile, and the
        # shape generator takes that card only when they are done (held from the start, it would keep it from them)
        draws = CC.DrawSession("cast", d, d / f"draw_{time.strftime('%m%d_%H%M%S')}.log")
        # every figure's body, a figure made again as much as a new one: the library's body of its kind is built
        # here if it is not there yet. (Left to the drawing phase, a body still to build waited for the engine's
        # card while the shape generator, kept loaded on it, waited for that figure: neither ever moved, 11-28.)
        log(f"{place}: figures, phase A: the rigged bodies, while the drawing model loads")
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda j: sh(j["base"] + ["--until", "mh"], j["w"] / "run.log"), jobs))
        log(f"{place}: figures, phase B: drawings and shapes of {[j['name'] for j in jobs]}, both models kept loaded")
        shapes = CC.ShapeSession("cast", d, d / f"shape_{time.strftime('%m%d_%H%M%S')}.log")
        env = {"ASSETS_CAST_DRAW": f"{draws.fifo}|{draws.log}", "ASSETS_CAST_SHAPE": f"{shapes.fifo}|{shapes.log}"}
        try:
            for j in jobs:
                first = ["--until", "shape"] if j["kind"] == "fresh" else ["--from", "draw", "--until", "shape"]
                j["rc"] = sh(j["base"] + first, j["w"] / "run.log", env=env)
                if j["rc"] and j["kind"] == "fresh":          # (a new round of drawings)
                    j["rc"] = sh(j["base"] + ["--from", "draw", "--until", "shape"], j["w"] / "run.log", env=env)
        finally:
            draws.close()
            shapes.close()
        log(f"{place}: figures, phase C: outfits fitted and imported")
        for j in jobs:
            name, w = j["name"], j["w"]
            if not j["rc"]:
                j["rc"] = sh(j["base"] + ["--from", "combo", "--until", "seats"], w / "run.log")
            if not j["rc"]:
                (w / "FAILED").unlink(missing_ok=True)    # (built now: an older try's mark says nothing of it)
            if j["kind"] == "sheet":
                if j["rc"]:
                    log(f"{name}: the figure could not be made again; see {w / 'run.log'}")
                else:
                    self._head_mark(name, w)
            elif j["kind"] == "head":
                if j["rc"] == 0:
                    self._fit_mark(w)
                    self._head_mark(name, w)
                else:                            # (the figure made before stays, bare-headed)
                    log(f"{place}: {name}: NOT made with its headwear; see {w / 'run.log'}")
            else:
                self._head_mark(name, w)
                if not self._built(name):
                    log(f"{place}: no figure for {name} ({j.get('fid')}); see {w / 'run.log'}")
                    fail_mark(w, self.look["characters"][name])      # (a build is long: not tried again unasked)

    def step_cast(self, place):
        """Each person's figure (made once for the book), then their seated and lying stances for this set."""
        d = self.d(place)
        people = self.people_of(place)
        poses = {n: set() for n in people}
        for i in self.shots_of(place):
            for p in self.plan[i][0].get("people") or []:
                if p["name"] in poses:
                    poses[p["name"]].add(str(p.get("pose") or ""))
        creat = {n for n in people if self.person(n).get("creature")}
        statue = {n: r for n in people if n not in creat and self.statue_of(n) and (r := self._cast_statue(place, n))}
        stat_want = {n for n in people if n not in creat and self.statue_of(n)}     # (made or not: never a figure)
        sys.path.insert(0, str(HERE / "img3d")) if str(HERE / "img3d") not in sys.path else None
        import cast_char as CC
        shared = CC.shared_assets(C.LIBRARY, [self.cast[n] for n in people if n in self.cast and n not in creat
                                              and n not in stat_want])
        import img3d as I3
        phased = [] if I3.serve_build() else None             # (figures to draw and shape: made in phases below)
        for name in people:                                   # the figures
            if name in creat:                                 # (a creature: a library creature, not a figure)
                if not self._cast_creature(place, name):      # (none rigged for it: made as a statue)
                    r_ = self._cast_statue(place, name, beast=True)
                    stat_want.add(name)
                    if r_:
                        statue[name] = r_
                continue
            if name in stat_want:                             # (a statue: made above, not a figure)
                continue
            fid, w, base = self._cast_cmd(name)
            if fid in shared:
                # (two figures on one engine figure: whichever was built last is both of them)
                log(f"{name}: its figure in the engine is also {shared[fid]}'s (one name for both); made again under its own")
                self._fit_mark(w)
                if sh(base + ["--own-assets", "--from", "choose", "--until", "seats"], w / "run.log"):
                    log(f"{name}: the figure could not be made again; see {w / 'run.log'}")
                else:
                    self._head_mark(name, w)
                continue
            remake = None
            if self._figure_rec(name) is not None and self._clothed_due(name, w):
                remake = "the drawing its figure was shaped from is UNCLOTHED; it is not staged, and is drawn and shaped again"
            elif self._built(name) and self._look_changed(name):
                remake = "the look changed after the figure was made; the figure is drawn and shaped again"
            elif self._built(name) and self._sheet_changed(name):
                remake = "its sheet was drawn again after the figure was made; the figure is drawn and shaped again"
            elif self._built(name) and hair_lost(w):
                remake = "its hair was left out of its figure as panes of glass; the figure is drawn and shaped again"
            elif self._built(name) and self._face_blank(name, w):
                remake = "its figure's face has a blank eye; the figure is drawn and shaped again"
            if remake:
                log(f"{name}: {remake}")
                self._fit_mark(w)
                # (in place of a figure known to be faulty, the best of a failed run is taken: cast_char --least-webbed)
                # (a blank eye too: the girl's remake for hers failed its arm gate in all five rounds, as her remake
                # for her hair had before that flag, and she kept the eye, 12-09)
                if "glass" in remake or "blank eye" in remake:
                    base = base + ["--least-webbed"]
                if phased is not None:
                    phased.append({"name": name, "w": w, "base": base, "kind": "sheet"})
                elif sh(base + ["--from", "draw", "--until", "seats"], w / "run.log"):
                    log(f"{name}: the figure could not be made again; see {w / 'run.log'}")
                else:
                    self._head_mark(name, w)
                continue
            if self._built(name) and self._sheet_newer(name):
                # (a figure made from a sheet that has since been drawn again is not that person any more)
                log(f"{name}: the sheet was drawn again after the figure was made; the figure is drawn and shaped again")
                self._fit_mark(w)
                if phased is not None:
                    phased.append({"name": name, "w": w, "base": base, "kind": "sheet"})
                elif sh(base + ["--from", "draw", "--until", "seats"], w / "run.log"):
                    log(f"{name}: the figure could not be made again; see {w / 'run.log'}")
                else:
                    self._head_mark(name, w)
                continue
            if self._built(name) and self._head_due(name, w):
                # a figure built before the usual look's headwear was part of it: drawn and shaped again, once
                log(f"{place}: {name}: the figure is made again wearing what its look puts on its head")
                if phased is not None:
                    phased.append({"name": name, "w": w, "base": base, "kind": "head"})
                elif sh(base + ["--from", "draw", "--until", "seats"], w / "run.log") == 0:
                    self._fit_mark(w)
                    self._head_mark(name, w)
                else:                            # (the figure made before stays, bare-headed)
                    log(f"{place}: {name}: NOT made with its headwear; see {w / 'run.log'}")
                continue
            if self._built(name):
                self._hands_again(name, w, base)
                continue
            if failed_before(w, self.look["characters"][name]):
                log(f"{place}: {name}'s figure failed its build before ({w / 'FAILED'})")
                continue
            self._fit_mark(w)                    # (built now with every fitting rule)
            if phased is not None:
                phased.append({"name": name, "w": w, "base": base, "kind": "fresh", "fid": fid})
                continue
            if sh(base + ["--until", "seats"], w / "run.log") and not self._built(name):
                sh(base + ["--from", "draw", "--until", "seats"], w / "run.log")          # (a new round of drawings)
            self._head_mark(name, w)
            if not self._built(name):
                log(f"{place}: no figure for {name} ({fid}); see {w / 'run.log'}")
                fail_mark(w, self.look["characters"][name])      # (a build is long: not tried again unasked)
        if phased:
            self._cast_phased(place, phased, CC)
        # someone whose own figure could not be built is staged with a stand-in: the built figure of another of
        # the book's people of the same sex (this place's first), at their own height (scenes/stature.py); the
        # redraw draws them from their own sheet and words, so only the pose and the place are the stand-in's
        fem = lambda n: self.person(n)["noun"] in ("woman", "girl")                  # noqa: E731
        # (a creature stands in for nobody and has no stand-in)
        built = sorted((n for n in self.cast if n not in stat_want and self._built(n) and not CRE.is_id(self.cast[n])),
                       key=lambda m: m not in people)
        out, need = {}, {}
        for k, n in enumerate(people):
            if n in stat_want:                                # a statue stands in for nobody and has no stand-in
                if n in statue:
                    out[n] = {"key": "abcdefgh"[k], "id": statue[n]["asset"], "statue": statue[n]["kind"],
                              **({"aloft_m": statue[n]["aloft_m"]} if statue[n].get("aloft_m") else {})}
                else:
                    log(f"{place}: {n} (a statue) could not be made; staged without them")
                continue
            own = n if self._built(n) else None if n in creat else next((m for m in built if fem(m) == fem(n)), None)
            if not own:
                log(f"{place}: {n} has no figure and no stand-in; staged without them")
                continue
            out[n] = {"key": "abcdefgh"[k], "id": self.cast[own], **({"stand_in": own} if own != n else {})}
            if n in creat:
                out[n]["creature"] = True
                continue
            need.setdefault(own, set()).update(poses[n])
            if own != n:
                log(f"{place}: {n} is staged with {own}'s figure as a stand-in")
        for own, ps in need.items():                         # the stances this set asks of each figure
            fid, w, base = self._cast_cmd(own)
            lie = []
            if any("ly" in q or "lie" in q for q in ps):                    # lying stances on this set's own beds
                sys.path.insert(0, str(HERE / "scenes"))
                import lying
                beds = sorted({b["asset"] for b in lying.beds(C.LIBRARY, self.set_dir(place)).values()})
                lie = ["--lie", "--lie-beds"] + beds if beds else []
            if any("sit" in q or "seat" in q for q in ps) or lie:
                rc = sh(base + ["--from", "seats", "--set", self.places[place]["set"]] + lie,
                        w / f"stances_{self.places[place]['slug']}.log")
                if rc:
                    log(f"{place}: {own}'s stances for this set did not all build (rc {rc})")
        # the book's change of clothes: each outfit worn here as its own figure (a variant of the person's), the
        # wardrobe on the chapter's clock for the staging pass, and each outfit's words and sheet for the redraw
        for n in people:
            if n in creat or n in stat_want or n not in out or out[n].get("stand_in") or not self.wardrobe(n):
                continue
            vs = self._cast_variants(place, n)
            out[n]["wardrobe"] = [{k: r[k] for k in ("t", "variant", "id", "dress", "shown") if k in r} for r in self.wardrobe(n)]
            worn = {}
            for v, (vid, r) in vs.items():
                ow = self.outfit_words(n, r)
                # (an outfit whose words cover the face: the redraw takes no face reference and the face gate asks
                # for no bare face; Helen's veiled keys were drawn bare-faced over a veiled figure, 12-10)
                from tts_reader import video as _V_
                worn[v] = {"wear_set": ow["wear"], "wear_back_set": ow["wear_back"], "worn_sheet": ow["sheet"],
                           **({"face_covered": True} if _V_.face_covered(r.get("dress")) else {}),
                           # (only a figure really made wearing it: else the thing is still set on its head)
                           **({"head_on": True} if ow.get("head_on") and (
                               self.work / "cast" / self.person(n)["slug"] / r["variant"] / "headwear_drawn").exists() else {})}
                if not vid:
                    continue
                ps = {str(p.get("pose") or "") for i in self.shots_of(place) if (self.outfit(n, i) or {}).get("variant") == v
                      for p in self.plan[i][0].get("people") or [] if p["name"] == n}
                self._stances(place, vid, ps, self._variant_cmd(n, r)[1:])
            out[n]["worn"] = worn
        (d / "cast.json").write_text(json.dumps(out, indent=1))
        return bool(out)

    def _stances(self, place, fid, ps, wb):
        """A figure's seated and lying stances for this set, by the poses the place's shots ask of it."""
        w, base = wb
        lie = []
        if any("ly" in q or "lie" in q for q in ps):
            import lying
            beds = sorted({b["asset"] for b in lying.beds(C.LIBRARY, self.set_dir(place)).values()})
            lie = ["--lie", "--lie-beds"] + beds if beds else []
        if any("sit" in q or "seat" in q for q in ps) or lie:
            rc = sh(base + ["--from", "seats", "--set", self.places[place]["set"]] + lie,
                    w / f"stances_{self.places[place]['slug']}.log")
            if rc:
                log(f"{place}: {fid}'s stances for this set did not all build (rc {rc})")

    def step_pass(self, place):
        d = self.d(place)
        (d / "pass.json").unlink(missing_ok=True)
        llm(f"pass_{self.places[place]['slug']}", d / "pass.log", [[
            PY, HERE / "scenes" / "staging_pass.py", self.plan_p, d / "shots.txt", d / "cast.json", self.timeline,
            self.set_dir(place), d / "pass.json", "--cache", d / "cache_pass", "--looks", self.look_p]])
        if not (d / "pass.json").exists():
            return False
        shutil.rmtree(d / "specs", ignore_errors=True)
        sh([PY, HERE / "scenes" / "from_plan.py", self.plan_p, d / "shots.txt", d / "cast.json", d / "specs",
            "--pass", d / "pass.json", "--looks", self.look_p, "--carried", self.carried(place),
            "--set", self.places[place]["set"]], d / "from_plan.log")
        return bool(list((d / "specs").glob("pl_g*.json")))

    def carried(self, place) -> Path:
        """What people wear on the head or carry in a hand in this place's shots (the pass's "things"), each made
        once as a library object from its own words, the book's look of it added when the book names it, and as
        long as the director says. -> the file {the thing's words: library prop id} (only what was made)."""
        d = self.d(place)
        things, said = {}, {}                # (said: the director's look of the thing alone, from the story)
        for row in (json.loads((d / "pass.json").read_text()).get("things") or {}).values():
            for ts in row.values():
                for t in ts:
                    # (a garment of the face that is only "held", a veil put up: clothing, the person's own
                    # look, and no object to make: scenes/from_plan.py leaves it out of the hand too. The user,
                    # 12-08: "it's clothing on Helen and should be a lora of her")
                    if t["on"] in ("head", "held", "worked") and t.get("size_cm") \
                            and not (t["on"] == "held" and t.get("goes_on") == "face"):
                        things.setdefault(t["what"], (t["size_cm"], t.get("goes_on")))
                        if t.get("look"):
                            said.setdefault(t["what"], str(t["look"]).strip().rstrip("."))
        props = self.look.get("props") or {}
        sys.path.insert(0, str(HERE / "sets"))
        from place_build import no_likeness
        def look_of(what):
            w = set(re.findall(r"[a-z]+", what.lower()))
            # the book's look of this very thing: every word of the thing's name is in the prop's (a "bellows handle"
            # took the look of the bellows and was made a whole bellows a hand long)
            best = max(props, key=lambda n: len(w & set(re.findall(r"[a-z]+", n.lower()))), default=None)
            return str(props[best]).strip().rstrip(".") if best and w and w <= set(re.findall(r"[a-z]+", best.lower())) else ""
        # (a thing that goes on the head is made as it is worn with the face in view: the camera shows faces)
        pcs = [{"id": f"h{n + 1}", "kind": "hand_thing", "longest_m": round(cm / 100.0, 3),
                # (where the book says how it looks, that is what is drawn: a story's own name for a thing draws its
                # words, a "star-iron" bar came out a star)
                # (and never what it is likened to: its size is its own number - sets/place_build.no_likeness, which
                # the set's pieces had and these did not: the stone on the anvil was made a sleeping animal, 11-20)
                "look": (no_likeness(said.get(what) or look_of(what) or "") or what) + ALONE
                + (HEAD_OPEN if on in ("head", "face") else "")}
               for n, (what, (cm, on)) in enumerate(things.items())]
        out = d / "carried.json"
        out.write_text("{}")
        if not pcs:
            return out
        pcs = book_things(self.work / "carried_things.json", list(things), pcs)
        (d / "carried_spec.json").write_text(json.dumps({"pieces": pcs}, indent=1))
        sh([PY, HERE / "places" / "generate.py", d / "carried_spec.json"], d / "carried.log")
        sys.path.insert(0, str(HERE / "places"))
        import pieces as P
        res = P.resolve(pcs, P.load_records(C.LIBRARY))
        made = {what: r["asset_id"] for what, r in zip(things, res["pieces"]) if r["status"] == "library"}
        out.write_text(json.dumps(made, indent=1))
        log(f"{place}: {len(made)} of {len(pcs)} worn or carried things are made: {sorted(made)}")
        return out

    def groups_of(self, place, shots) -> list:
        """The scene groups (spec file stems) that hold these shots."""
        out = []
        for f in sorted((self.d(place) / "specs").glob("pl_g*.json")):
            if any(c.get("plan_id") in shots for c in json.loads(f.read_text()).get("cameras") or []):
                out.append(f.stem)
        return out

    @staticmethod
    def group_dirs(seq: Path, stem: str) -> list:
        """A group's staged folders: its own and its per-speaker parts (pl_g05, pl_g05_a, pl_g05_q)."""
        return sorted(q for q in seq.glob(f"{stem}*") if q.is_dir() and (q.name == stem or q.name.startswith(stem + "_")))

    def beds_measured(self, place):
        """This set's beds measured by today's lie box before anyone is laid in them or sat on them (liebox.py
        LIE_V; places/generate.py remeasure_lie: a set built before a measure changed keeps its beds' old boxes)."""
        code = ("import sys; from pathlib import Path; sys.path[:0] = sys.argv[1:3]; import lying, generate as G; "
                "L = Path(sys.argv[3]); "
                "[G.remeasure_lie(a, L) for a in sorted({b['asset'] for b in lying.beds(L, Path(sys.argv[4])).values()})]")
        sh([PY, "-c", code, HERE / "scenes", HERE / "places", C.LIBRARY, self.set_dir(place)],
           self.d(place) / "beds_measured.log")

    def step_stage(self, place, only=None, fallback=()):
        """only: the groups to stage again (the others' stagings are kept); fallback: the shots that take the
        clear wide when their tries run out (speakers.give_up)."""
        d = self.d(place)
        self.beds_measured(place)
        if only is None:
            shutil.rmtree(d / "seq", ignore_errors=True)
        (d / "seq").mkdir(exist_ok=True)      # (a stopped run's last scene may still be writing into it)
        early = Early(self, place) if only is None and EARLY_CARD else None
        try:
            return self._stage(place, only, fallback, early)
        finally:
            if early:
                early.close()

    def _stage(self, place, only, fallback, early):
        d = self.d(place)
        env = {"SCENES_OUT": str(d / "seq"), "SCENES_CHAR_TOOLS": str(HERE / "characters")}
        if fallback:
            env["SPEAKERS_FALLBACK_ALL"] = ",".join(fallback)
        prev = None
        for f in sorted((d / "specs").glob("pl_g*.json")):
            if only is not None and f.stem not in only:
                if (d / "seq" / f.stem / "staged.json").exists():
                    prev = d / "seq" / f.stem / "staged.json"
                continue
            if only is not None:
                for q in self.group_dirs(d / "seq", f.stem):
                    shutil.rmtree(q, ignore_errors=True)
                for q in (d / "seq").glob(f"{f.stem}*.json"):
                    q.unlink()
                # (staged again, its early drawings are of another staging)
                shutil.rmtree(d / "early" / f.stem, ignore_errors=True)
            if not json.loads(f.read_text()).get("characters"):
                # an insert (nobody of the cast in it: the place or a thing seen alone): the set photographed from
                # its placed camera, no people's checks to make (from_plan.insert_camera)
                (d / "seq" / f.stem).mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d / "seq" / f.stem / "spec_round0.json")
                if sh([PY, HERE / "scenes" / "scene.py", f], d / "seq" / f"{f.stem}.scene.log", env, limit_s=GROUP_MAX_S):
                    log(f"{place}: insert {f.stem} failed its staging")
                elif early:
                    early.give(f.stem)
                continue
            rc = sh([PY, HERE / "scenes" / "speakers.py", f] + (["--prev", prev] if prev else []),
                    d / "seq" / f"{f.stem}.speakers.log", env, limit_s=GROUP_MAX_S)
            if rc == 124:
                log(f"{place}: scene {f.stem} STOPPED after {GROUP_MAX_S / 60:.0f} min of staging (its usual: a minute or two)")
            elif rc:
                log(f"{place}: scene {f.stem} failed its staging")
            if (d / "seq" / f.stem / "staged.json").exists():
                prev = d / "seq" / f.stem / "staged.json"
            if early:
                early.give(f.stem)
        return bool(list((d / "seq").glob("*/result.json")))

    def step_redraw(self, place, only=None):
        """One place's keys drawn (draw_phase for it alone). only: the groups whose shots are drawn again; their
        rows and pictures replace those groups' in the place's run, the other shots' keys kept as they are."""
        return self.draw_phase({place: only}).get(place, False)

    def redraw_prepare(self, place, only=None):
        """A place's drawing jobs written (its guides, then redraw.py's job file). -> its run's facts {"out", "rp",
        "only"}; None when it has no scene to draw; False when a step failed."""
        d = self.d(place)
        out = d / "run" if only is None else d / "run_again"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        run = self.run_of(place, sorted(os.path.dirname(p) for p in glob.glob(str(d / "seq" / "*" / "result.json"))
                                        if only is None or any(Path(p).parent in self.group_dirs(d / "seq", g)
                                                               for g in only)), out)
        if not run["scenes"]:
            return None
        rp = d / ("run.json" if only is None else "run_again.json")
        rp.write_text(json.dumps(run, indent=1))
        tag = self.places[place]["slug"] + ("" if only is None else "_again")
        root = HERE.parents[1]
        if line("blender", "guides", f"guides_{tag}", out / "guides.log",
                ["bash", "-c", f"cd {root} && bash {CARD_SH} 05 {GUIDES_PY} -I tools/assets/redraw/guides.py --set "
                               f"{self.set_dir(place)} {' '.join(run['scenes'])}"]):
            return False
        if sh([PY, HERE / "redraw" / "redraw.py", rp], out / "redraw.log", cwd=root):
            return False
        return {"out": out, "rp": rp, "only": only}

    def run_of(self, place, scenes: list, out: Path) -> dict:
        """What redraw.py is told to draw these staged scenes of a place into out."""
        d = self.d(place)
        cast = json.loads((d / "cast.json").read_text())
        ss = json.loads((self.set_dir(place) / "spec.json").read_text())
        style = (self.book / "art_style.txt")
        run = dict(REDRAW, cast={v["key"]: dict(self.person(n)["words"], **({"stand_in": True} if v.get("stand_in") else {}))
                                 for n, v in cast.items()},
                   scenes=list(scenes), set=str(self.set_dir(place)), out=str(out),
                   # (a cabin with views outside: its concept picture shows one view of its own, which the redraw
                   # then painted in every window; the cabin's look reaches the redraw through its pieces)
                   extra_refs=[ss["concept"]] if ss.get("concept") and not (ss.get("views") or {}).get("words") else [],
                   look=key_style(style.read_text(), open_air=bool(ss.get("world"))
                                  and not (ss.get("world") or {}).get("inside"))
                   if style.exists() else "")
        run["style"] = run["look"]          # (the picture opens with it: redraw.frame_open)
        # (the depth guide's heads smoothed each alone, redraw.soft_heads; STORY_KEYS_SOFT=frame: the way before
        # 12-28, the whole guide washed)
        run["soft_heads"] = os.environ.get("STORY_KEYS_SOFT", "heads")
        # a room's own walls and pieces are drawn ones: its background is held nearer the engine's frame than a
        # place in the open, whose ground and far land are rough. At the open's share a forge's keys moved its
        # hearth and door and hung lanterns the set does not have (11-18, seven shots at three strengths)
        if not ss.get("world"):
            run.update(strength_bg=ROOM_BG, mask_people="heads")   # (redraw/guides.py HEADS_*: these two strengths)
        elif (ss.get("world") or {}).get("solid"):
            # a solid world's stage is built too (its deck, walls and rails are the engine's own): its background is
            # held as near the engine's frame as a room's, and the place's own picture is a reference for its finish.
            # At the open's share a deckhouse wall changed colour and finish from shot to shot (11-29)
            # ... but a world written from its own drawn sheet is plain solids the sheet shows finished: the keys
            # paint them over as the sheet has them
            drawn = (self.d(place) / "world_sheet.json").exists() and (self.d(place) / "world_plan.json").exists()
            # (indoors every surface is near and plain: at the open's share the walls stayed the engine's blocks)
            run["strength_bg"] = (SHEET_BG_INSIDE if (ss.get("world") or {}).get("inside") else SHEET_BG) if drawn else ROOM_BG
            if drawn and (ss.get("world") or {}).get("inside") and os.environ.get("STORY_KEYS_FACES") != "0":
                # each facing head drawn nearly anew, the room well past the engine's walls toward its drawing, the
                # bodies at the people's share (guides.py FACES). At the people's share the figures' rough faces and
                # the set's plain dark walls came through; drawn wholly anew (1.0) the close shots lost their framing
                # to the room's drawing and the sitting people stood (12-10, the sitting room's 30 keys at each)
                run.update(strengths=[FACES_ST], strength_bg=FACES_BG, mask_people="faces")
                # (a trial, STORY_KEYS_INSIDE: at the room's 0.85 a stable's keys left their set: its grate and door
                # drawn as others, a trough of stone, a boy drawn twice, whole shots a new illustration; the set's
                # own still painted at 0.6 kept every piece and took the drawing's stone and straw, 12-25.
                # "open": the room at the open's share; "lines": at 0.8 with the frame's outlines held, as the open
                # has it; "open_lines": the open's share and the outlines)
                # 12-26: "open" is the way. A stable never drawn before kept its set at it (12-26), and a chamber
                # never drawn before, at the room's 0.85, was five different rooms in one video: its windows, cupboards
                # and wallpaper changed from group to group, and a piece a creature stood on was left out
                # (STORY_KEYS_INSIDE=room for the way before)
                way = os.environ.get("STORY_KEYS_INSIDE", "open")
                if way in ("open", "open_lines"):
                    run.update(strength_bg=SHEET_BG, mask_people="faces_open")
                elif way == "lines":
                    run.update(strength_bg=LINES_BG, mask_people="faces_lines")
                if way in ("lines", "open_lines"):
                    run["controls"] = [REDRAW["control"], {"type": "canny", "scale": LINES_SCALE, "end": 1.0}]
            elif drawn and os.environ.get("STORY_KEYS_FACES") != "0":
                # ... and in the open, the land held at the open's share (guides.py FACES_OPEN): the same rough
                # Trellis faces came through in a field's close shots (12-11)
                run.update(strengths=[FACES_ST], strength_bg=SHEET_BG, mask_people="faces_open")
                if os.environ.get("STORY_KEYS_LINES", "1") != "0":
                    # (the keys' way in the open since 12-15, the user's "looking a lot better" of a harbour and a
                    # deck; STORY_KEYS_LINES=0 for the way before) one strength both held the frame and set the finish: at 0.62 the keys were
                    # painted but drew scenery the set does not have, at 0.56 they kept the set and the engine's
                    # photographic finish. The frame's outlines held beside its depth, and the land painted further
                    # ("1", or "scale,end": held to the picture's end at 0.5 the outlines kept the engine's
                    # photographic finish even with the land painted further, 12-15)
                    ev_ = os.environ.get("STORY_KEYS_LINES", "")
                    v = [float(x) for x in ev_.split(",")] if "," in ev_ else [LINES_SCALE, 1.0]
                    run.update(strength_bg=LINES_BG, mask_people="faces_lines",
                               controls=[REDRAW["control"], {"type": "canny", "scale": v[0], "end": v[1]}])
            hero = self.d(place) / "concept.png"
            if hero.exists() and not run["extra_refs"]:
                run["extra_refs"] = [str(hero)]
        return run

    def draw_phase(self, want: dict) -> dict:
        """The keys of several places drawn together, after their staging: want = {place: None (every shot) or the
        scene groups to draw again}. Each place's jobs are written, then every place's pictures are drawn as one
        batch shared between the drawing cards, checked, the failed ones drawn and checked again, and each place's
        best drawings picked. -> {place: whether it has its drawings}. (Drawn place by place on one card beside
        the engine, a place's redraw was 10 to 20 minutes and two places waited on one card, 11-19)"""
        root, acc = HERE.parents[1], [PY, HERE / "redraw" / "accept.py"]
        res, ctx = {}, {}
        for place, only in want.items():
            c = self.redraw_prepare(place, only)
            if c:
                ctx[place] = c
            else:
                res[place] = (only is not None) if c is None else False
        if not ctx:
            return res
        logd = self.work
        tag = "keys_" + time.strftime("%H%M%S")
        cs = list(ctx.values())
        checks = lambda c, name, *more: sh(acc + ["checks", c["rp"], c["out"] / name, *more, "--pose-model", POSE_MODEL],   # noqa: E731
                                           c["out"] / "accept.log", cwd=root)

        def retries() -> list:
            again = []
            for c in cs:
                sh(acc + ["retry", c["rp"], c["out"] / "check_result.json", c["out"] / "retry_jobs.jsonl"],
                   c["out"] / "accept.log", cwd=root)
                rj = c["out"] / "retry_jobs.jsonl"
                if rj.exists() and rj.stat().st_size:
                    again.append(c)
                    checks(c, "check_x.json", "--ids-from", rj)
            return again
        for c in cs:                         # (what each picture is checked for is known before it is drawn)
            checks(c, "check.json")
        first, was, judged = [], 0, 0
        for c in cs:
            rows = rows_of([c["out"] / "image_jobs.jsonl"])
            was += len(rows)
            left = early_kept(rows, c["out"].parent / "early") if c["only"] is None else rows
            kept = {json.loads(r)["id"] for r in rows} - {json.loads(r)["id"] for r in left}
            if kept and (c["out"] / "check.json").exists():
                judged += early_checked(c["out"] / "check.json", c["out"].parent / "early", kept)
            first += left
        if was > len(first):
            log(f"drawing: {was - len(first)} of {was} picture(s) were drawn while their place was staged, "
                f"{judged} of them checked then too")
        log(f"drawing: {len(first)} picture(s) of {len(cs)} place(s) on {len(DRAW_CARDS)} card(s), checked on "
            f"{'the iGPU as they land' if CHECK_ON == 'igpu' else 'the cards after'}")
        beside = CHECK_ON == "igpu"
        if beside:
            dr = Drawers(f"draw_{tag}", logd)
            dr.feed(first)
            if check_beside([c["out"] / "check.json" for c in cs], f"check_{tag}", logd, dr.alive):
                again = retries()
                if again:
                    rows = rows_of([c["out"] / "retry_jobs.jsonl" for c in again])
                    log(f"drawing: {len(rows)} picture(s) drawn again")
                    dr.feed(rows)
                    check_beside([c["out"] / "check_x.json" for c in again], f"checkx_{tag}", logd, dr.alive)
                if not dr.close():
                    log("drawing: a card's drawer ended badly")
            else:
                # the iGPU's check did not run: the drawers finish what they have, and the checks go to the cards
                log("drawing: the check beside the drawing FAILED; checking on the cards after it")
                dr.close()
                beside = False
                if not check_files([c["out"] / "check.json" for c in cs], f"check_{tag}", logd):
                    log("drawing: a check job FAILED")
                    return dict(res, **{p: False for p in ctx})
                again = retries()
                if again:
                    draw_jobs([c["out"] / "retry_jobs.jsonl" for c in again], f"redraw_{tag}", logd)
                    check_files([c["out"] / "check_x.json" for c in again], f"checkx_{tag}", logd)
        else:
            if not draw_jobs([c["out"] / "image_jobs.jsonl" for c in cs], f"draw_{tag}", logd):
                log("drawing: a card's job FAILED")
                return dict(res, **{p: False for p in ctx})
            if not check_files([c["out"] / "check.json" for c in cs], f"check_{tag}", logd):
                log("drawing: a check job FAILED")
                return dict(res, **{p: False for p in ctx})
            again = retries()
            if again:
                draw_jobs([c["out"] / "retry_jobs.jsonl" for c in again], f"redraw_{tag}", logd)
                check_files([c["out"] / "check_x.json" for c in again], f"checkx_{tag}", logd)
        for place, c in ctx.items():
            out, only = c["out"], c["only"]
            sh(acc + ["pick", c["rp"], out / "check_result.json", out / "check_x_result.json", out / "accepted.json"],
               out / "accept.log", cwd=root)
            if only is None or not (out / "accepted.json").exists():
                res[place] = (out / "accepted.json").exists()
            else:
                d = self.d(place)
                res[place] = self.merge_run(d / "run", out, [q.name for g in only for q in self.group_dirs(d / "seq", g)] + list(only))
        return res

    @staticmethod
    def merge_run(run: Path, again: Path, groups: list) -> bool:
        """The redrawn groups' rows and pictures take those groups' places in the run: every old row and try of
        theirs goes, the new ones come in with their paths in the run's own folder."""
        of = lambda name: any(name.startswith(g + "__") for g in groups)       # noqa: E731
        run.mkdir(exist_ok=True)
        acc = json.loads((run / "accepted.json").read_text()) if (run / "accepted.json").exists() else {}
        acc = {k: v for k, v in acc.items() if not of(k)}
        for q in run.glob("*.png"):
            if of(q.name):
                q.unlink()
        for q in again.glob("*.png"):
            shutil.copy2(q, run / q.name)
        new = json.loads((again / "accepted.json").read_text())
        for k, v in new.items():
            v = dict(v)
            if v.get("path"):
                v["path"] = str(run / Path(v["path"]).name)
            acc[k] = v
        (run / "accepted.json").write_text(json.dumps(acc, indent=1))
        return True

    def step_keys(self, place):
        d = self.d(place)
        acc = json.loads((d / "run" / "accepted.json").read_text())
        # tries the pick rejected outright (redraw/facegate.py: a person whose face shows drawn as a creature, a
        # statue or no face) are never a key, not even as the fallback or the replacement of a dark pick
        rejected = {t for v in acc.values() for t in v.get("rejected") or []}
        rows, crowd_n = [], {}               # (crowd_n: the place's own people in each key's frame, crowd_seen)
        for g in sorted((d / "seq").glob("pl_g*/"), key=lambda p: (len(p.name), p.name)):
            if not (g / "spec_round0.json").exists():
                continue
            sj = json.loads((g / "speakers.json").read_text()) if (g / "speakers.json").exists() else {}
            for c in json.loads((g / "spec_round0.json").read_text())["cameras"]:
                if not (g / f"{c['name']}.png").exists():
                    rows.append({"shot": c["plan_id"], "key": False, "why": "not staged"})
                    continue
                st = (sj.get("shots") or {}).get(c["name"]) or {}
                # every shot ends with an engine key (the user's rule, 11-17): a staging that failed its own checks
                # gives the least-bad try speakers.py kept, flagged with what it missed; a redraw that failed its
                # checks gives its best drawing, flagged; with no drawing at all, the engine still itself, flagged
                miss = staging_miss(st) + [str(m) for m in sj.get("inside") or []]   # (a body in a bed: its group's)
                a = next((v for k, v in acc.items() if k.startswith(f"{g.name}__{c['name']}__")), None)
                flag = {"staging_miss": miss} if miss else {}
                if a and a.get("no_key"):
                    # every try failed the face gate: no key, said in plain words (keyless(): restaged)
                    rows.append({"shot": c["plan_id"], "key": False, "why": a["no_key"], **flag})
                    continue
                if not a:
                    tries = sorted((q for q in (d / "run").glob(f"{g.name}__{c['name']}__*.png") if q.stem not in rejected),
                                   key=lambda q: ("__x" in q.stem, q.name))
                    if tries:
                        a = {"path": str(tries[0])}
                        flag["redraw_miss"] = "no drawing passed its checks"
                if a:
                    # a picture nearly all black is no key (a set whose lights were lost staged 20 "passing" shots
                    # at 3 to 8 of 255, and the video model invented other rooms from them; the darkest good keys
                    # of the same night scene stand at 15, 11-14)
                    from PIL import Image
                    lum_of = lambda q: sum(Image.open(q).convert("L").resize((64, 36)).get_flattened_data()) / (64 * 36)  # noqa: E731
                    lum = lum_of(a["path"])
                    if lum < KEY_DARK:
                        # nearly black: the shot's next picture that is not (another drawing of it, then the
                        # staging's other tries and its engine still), flagged; none at all: no key
                        # (another drawing only: a raw engine still is never a key, 11-17)
                        alt = [q for q in sorted((d / "run").glob(f"{g.name}__{c['name']}__*.png"))
                               if q.exists() and str(q) != a["path"] and q.stem not in rejected
                               and lum_of(q) >= KEY_DARK]
                        if not alt:
                            rows.append({"shot": c["plan_id"], "key": False,
                                         "why": f"the picture is nearly black (mean {lum:.1f} of 255)"})
                            continue
                        a = {"path": str(alt[0])}
                        flag["dark_replaced"] = f"the pick was nearly black ({lum:.1f}): {alt[0].name}"
                rows.append({"shot": c["plan_id"], "key": bool(a), "why": (a or {}).get("fails") or (
                    "" if a else "staged, but no drawing of it was made"), **flag})
                if not a:
                    continue
                shutil.copy2(a["path"], self.keys / f"{c['plan_id']}_s0.png")
                sh([PY, HERE / "scenes" / "shot_people.py", g, c["name"], self.look_p, d / "cast.json",
                    self.keys / c["plan_id"]], d / "keys.log")
                n_ = crowd_seen(g, c["name"], self.set_dir(place))
                if n_ is not None:
                    crowd_n[c["plan_id"]] = n_
        staged = {r["shot"] for r in rows}
        rows += [{"shot": i, "key": False, "why": "no scene spec"} for i in self.shots_of(place) if i not in staged]
        for r in rows:                       # a shot with no key this time has none: an earlier run's picture left
            if not r["key"]:                 # in the folder is of another staging (eleven such went into a cut and
                (self.keys / f"{r['shot']}_s0.png").unlink(missing_ok=True)      # the count called them keys, 11-14)
        (d / "keys.json").write_text(json.dumps(rows, indent=1))
        crowd_facts(self.keys, [r["shot"] for r in rows if r["key"]], self.set_dir(place), crowd_n)
        log(f"{place}: {sum(r['key'] for r in rows)} of {len(self.shots_of(place))} shots have a key")
        return True

    UNREADABLE = ("is not in the picture", "is cut by the frame's edge", "the camera is outside the room",
                  "the camera is inside", "the camera is too near", "the still is nearly black")
    # (a kept least-bad staging with these misses shows nobody readable; the last two: speakers.still_why and
    # creature_view_why, a camera against or under a creature's head)

    def shows_nobody(self, sid) -> bool:
        """Whether a shot whose plan lists people has a key the engine measured nobody in (each of them under a
        hundredth of the frame, or out of it): the shot flow refuses such a key, and its shot kept an old clip while
        the rest of the story was rendered anew (11-21)."""
        try:
            ff = self.keys / f"{sid}.shot_facts.json"
            return ff.exists() and not json.loads(ff.read_text()).get("visible") and \
                bool((self.plan.get(sid) or [{}])[0].get("people"))
        except (AttributeError, OSError, ValueError):       # (no keys folder or plan at hand: nothing is known)
            return False

    def keyless(self, place) -> list:
        """The shots without a key, and those whose key is a least-bad staging that left its people unreadable (the
        subject or a named person out of the picture, the camera inside something): both are staged again."""
        kp = self.d(place) / "keys.json"
        out = []
        for r in json.loads(kp.read_text()) if kp.exists() else []:
            miss = " ".join(map(str, r.get("staging_miss") or []))
            walled = any(int(x) >= 50 for x in re.findall(r"foreground covers (\d+)%", miss))
            # (and one where another's head is twice the head of whom the shot is about: it reads as theirs)
            lost = any(float(o) >= 2.0 * float(m_) > 0 for o, m_ in
                       re.findall(r"head \(([\d.]+)\) is bigger than the person the shot is about's \(([\d.]+)\)", miss))
            if not r["key"] or walled or lost or any(w in miss for w in self.UNREADABLE) or self.shows_nobody(r["shot"]):
                out.append(r["shot"])
        return out

    def restage_keyless(self, place) -> None:
        """Every shot ends with an engine key (the user's rule, 11-17): the shots a place's keys step left without
        one are staged again, once, each taking a clear wide on its people when its tries run out (speakers.py
        SPEAKERS_FALLBACK_ALL), then drawn and keyed again. Only their scene groups: the other shots keep their
        stagings and keys (staged and drawn again whole for one shot, a place took a quarter of an hour and two of
        its keyed talk shots lost their keys, 11-19)."""
        miss = self.keyless(place)
        if not miss:
            return
        groups = self.groups_of(place, set(miss))
        log(f"{place}: {len(miss)} shot(s) without a key {miss}: scene(s) {groups} staged again with the clear-wide fallback")
        if not groups:
            return
        for st, call in (("stage", lambda: self.step_stage(place, only=groups, fallback=miss)),
                         ("redraw", lambda: self.step_redraw(place, only=groups)),
                         ("keys", lambda: self.step_keys(place))):
            if not call():
                log(f"{place}: the restage's {st} FAILED")
                return
        log(f"{place}: after the restage, {len(self.keyless(place))} shot(s) without a key")

    def preflight(self, place) -> list:
        """What can be seen wrong in a place's scene specs and words before any of it is staged or drawn
        (scenes/preflight.py): told in the log and kept in the place's preflight.json. Nothing is stopped."""
        d = self.d(place)
        try:
            sys.path.insert(0, str(HERE / "scenes"))
            import preflight as PF
            found = PF.check(d / "specs", self.set_dir(place), d / "pass.json",
                             {p["name"] for i in self.ids for p in self.plan[i][0].get("people") or []})
        except Exception as e:                             # (a check that cannot run stops nothing)
            found = [f"the preflight could not run: {e!r}"]
        (d / "preflight.json").write_text(json.dumps(found, indent=1))
        for w in found:
            log(f"{place}: preflight: {w}")
        return found

    def _room_picture(self, place, rows) -> list:
        """The picture a drawn key takes its room from: one of the place's own engine keys, the widest there is (a
        full shot before a medium before a close), so a drawn shot stands in the room the shots around it show; with
        no engine key, the place's concept picture. (Drawn from the concept, the drawn shots of a built room were
        in another room than its engine keys: darker walls, other bunks, 11-15.)"""
        d = self.d(place)
        have = {r["shot"] for r in rows if r["key"] and not r.get("drawn")}
        rank = {"wide": 0, "full": 1, "medium": 2, "close": 3}
        best = None
        for sp in sorted((d / "seq").glob("pl_g*/spec_round0.json")):
            for c in json.loads(sp.read_text()).get("cameras") or []:
                k = (rank.get(c.get("kind"), 9), -len(c.get("show") or []))
                if c.get("plan_id") in have and (self.keys / f"{c['plan_id']}_s0.png").exists() and \
                        (best is None or k < best[0]):
                    best = (k, self.keys / f"{c['plan_id']}_s0.png")
        if best:
            return [str(best[1])]
        return [str(d / "concept.png")] if (d / "concept.png").exists() else []

    def _look_picture(self, place) -> list:
        """The picture a place that is only drawn takes its manner from: a key of the built place the story shows
        nearest its own shots (that place's widest engine key, _room_picture); [] while no built place has a key.
        (Drawn from the plan's words and the book's style alone, two views of a place nobody stands in were painted
        on paper in the middle of a film of photographed frames, 11-27.)"""
        mine = [n for n, i in enumerate(self.ids) if self.plan[i][0].get("place") == place]
        if not mine:
            return []
        near = sorted((min(abs(n - m) for m in mine), n) for n in range(len(self.ids)) if n not in mine)
        seen = []
        for _, n in near:
            other = self.plan[self.ids[n]][0].get("place")
            if not other or other in seen or other not in self.places:
                continue
            seen.append(other)
            kp = self.d(other) / "keys.json" if not self.only_drawn(other) else None
            rows = [r for r in (json.loads(kp.read_text()) if kp and kp.exists() else []) if not r.get("drawn")]
            if any(r["key"] for r in rows):
                got = self._room_picture(other, rows)
                if got and Path(got[0]).parent == self.keys:       # (an engine key, not that place's concept)
                    return got
        return []

    def step_drawn(self, place):
        """The shots the engine has no key for are drawn straight from the plan's own picture of them, the people
        from their sheets and LoRAs: every shot of a place the story only glances at (DRAWN_MAX_SHOTS or fewer: a
        memory, a thing imagined, never built), and in a built place each shot whose staging failed its checks (two
        people in one bunk; a cut showed black there). A drawn picture is a key when it shows as many people as the
        plan puts in it (the first of DRAWN_SEEDS that does); the room of a built place is that of its engine keys
        (_room_picture)."""
        d = self.d(place)
        kp = d / "keys.json"
        rows = [r for r in (json.loads(kp.read_text()) if kp.exists() else []) if not r.get("drawn")]
        todo = [r["shot"] for r in rows if not r["key"]] if rows else list(self.shots_of(place))
        if not todo:
            return True
        out = d / "drawn"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        style = self.book / "art_style.txt"
        look = (style.read_text().strip().rstrip(".") + ".") if style.exists() else ""
        room = self._room_picture(place, rows) if rows else []
        # (no picture of another place as a reference for the manner: given a built place's key and told to take
        # nothing shown in it, every drawing was that place with its people standing in it, and both shots of a
        # place nobody stands in had no key at all, 11-27)
        manner = []
        jobs, facts, vis_of = [], {}, {}
        for i in todo:
            s = self.plan[i][0]
            ppl = [q for q in s.get("people") or [] if q["name"] in self.look["characters"]]
            words = str(s.get("keyshot") or s.get("picture") or s.get("action") or "").strip()
            vis = []
            for q in ppl:
                w = self.words_at(q["name"], i)          # (in the outfit the book's wardrobe has them in now)
                said = (f"the {w['noun']} in {WD.outer_garment(w['wear']) or w['wear'].split(',')[0]}" if w["wear"]
                        else f"the {w['noun']}")
                words = words.replace(q["name"], said)
                box = SIDE_BOX.get(str(q.get("side") or "").lower(), SIDE_BOX["center"])
                vis.append({"name": q["name"], "look": said, "seen": "front", "box": box, "_w": w})
            vis.sort(key=lambda v: v["box"][0])
            n = len(vis)
            # (with a creature among them they are counted as figures: told "one person", a picture of the
            # creature alone would get a person added)
            fig = any(v["_w"].get("creature") for v in vis)
            only = ("Nobody is in the picture." if not n else
                    f"Exactly {n} {('figure is' if n == 1 else 'figures are') if fig else ('person is' if n == 1 else 'people are')} "
                    f"in the picture, each of them once.")
            where = (" The room is the one of the last reference picture: its walls, floor, furniture and light; "
                     "whoever stands in that picture is not taken over from it.") if room else DRAWN_MANNER if manner else ""
            # (a sheet shows its person twice, near and whole, and a picture of one person alone copied both: three
            # of three drawings had the child twice, told in words or not. One person alone is drawn from their
            # LoRA; with others in the picture the sheets tell them apart)
            sheets = [v["_w"]["sheet"] for v in vis] if n > 1 else []
            for seed in DRAWN_SEEDS:
                jobs.append({"id": f"{i}__{seed}", "seed": seed, "path": str(out / f"{i}__{seed}.png"),
                             "prompt": f"A photographed frame from a film. {words} {only}{where} {look}".strip(),
                             "size": [1152, 640], "refs": sheets + room + manner,
                             "loras": [[v["_w"]["lora"], 0.8, [0.0, 0.0, 1.0, 1.0] if n == 1 else
                                        [v["box"][0], 0.0, v["box"][2], 1.0]] for v in vis]})
            facts[i] = [{k: v[k] for k in v if k != "_w"} for v in vis]
            vis_of[i] = vis
        (out / "image_jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
        tag = self.places[place]["slug"]
        if line("image", "refs", f"drawn_{tag}", out / "run.log", ["bash", IMAGE_SH, out / "image_jobs.jsonl"]):
            return False
        # (a creature of the cast is one of the picture's people too, found by its own noun)
        labels = ["person"] + sorted({v["_w"]["noun"] for vs in vis_of.values() for v in vs if v["_w"].get("creature")})
        (out / "count.json").write_text(json.dumps({"out": str(out / "people.json"), "items": [
            {"id": j["id"], "path": j["path"], "labels": labels} for j in jobs]}))
        if line("image", "check", f"count_{tag}", out / "count.log", ["bash", COUNT_SH, out / "count.json"]):
            return False
        seen = json.loads((out / "people.json").read_text())
        from PIL import Image
        drawn = []
        for i in todo:
            pick, why = None, "no drawing shows the plan's people, each once"
            for seed in DRAWN_SEEDS:
                pic, bx = out / f"{i}__{seed}.png", (seen.get(f"{i}__{seed}") or {}).get("boxes")
                if not pic.exists() or bx is None or len(bx) != len(facts[i]):
                    continue
                if sum(Image.open(pic).convert("L").resize((64, 36)).getdata()) / (64 * 36) < KEY_DARK:
                    why = "the drawing is nearly black"
                    continue
                pick = (pic, bx)
                break
            drawn.append({"shot": i, "key": bool(pick), "why": "" if pick else why, "drawn": True})
            if not pick:
                (self.keys / f"{i}_s0.png").unlink(missing_ok=True)
                continue
            shutil.copy2(pick[0], self.keys / f"{i}_s0.png")
            vis = [dict(v, box=[round(x, 4) for x in b], area=round((b[2] - b[0]) * (b[3] - b[1]), 4))
                   for v, b in zip(facts[i], pick[1])]                     # (left to right, as the plan's sides)
            (self.keys / f"{i}.shot_facts.json").write_text(json.dumps(
                {"camera": "drawn", "visible": vis, "count": len(vis), "move": None}, indent=1))
            n = len(vis)
            (self.keys / f"{i}.shot_facts.txt").write_text(
                f"- In the picture: {n} {'person' if n == 1 else 'people'}"
                + (": " + "; ".join(v["look"] for v in vis) if vis else "") + ".\n")
        got = {r["shot"]: r for r in drawn}
        kp.write_text(json.dumps([got.pop(r["shot"], r) for r in rows] + list(got.values()), indent=1))
        log(f"{place}: {sum(r['key'] for r in drawn)} of {len(drawn)} shots without an engine key have a drawn one")
        return True

    # ------------------------------------------------------------ the run
    # the steps that write the library's shared things, one place at a time within each kind: the pieces (by their
    # look), and the figures and carried things. (Under one lock for all three, a place waited to cast its figures
    # until another's quarter-hour of pieces was done, 11-19)
    SHARED_STEPS = {"pieces": "pieces", "cast": "people", "pass": "people"}

    def run_place(self, place, todo, redo) -> None:
        if self.only_drawn(place):
            # (a place built again from its spec, `--rebuild`: a place only drawn is drawn again with it; kept, its
            # two pictures stayed as an older rule had drawn them through every rebuild of the place they cut from)
            # ... and one whose drawing left a shot without a key is drawn again, not done)
            kp_ = self.d(place) / "keys.json"
            keyless = kp_.exists() and any(not r.get("key") for r in json.loads(kp_.read_text()))
            if not self.done(place, "drawn") or "drawn" in redo or "spec" in redo or keyless:
                log(f"{place}: drawn")
                llm_down()
                if self.step_drawn(place):
                    self.mark(place, "drawn")
                else:
                    log(f"{place}: drawn FAILED")
            return
        import contextlib
        sl = self.places[place]["slug"]
        redo = {x for x in redo if ":" not in x} | {x.split(":", 1)[1] for x in redo if x.split(":", 1)[0] == sl}
        if any(st in redo and self.done(place, st) for st in todo):
            # (what is about to be made again is kept first: the way back, place_keep.restore)
            snap = PK.snapshot(self.d(place), self.keys, self.shots_of(place), self.set_dir(place))
            log(f"{place}: kept as it stood in {snap}")
        for st in todo:
            if self.done(place, st) and st not in redo:
                continue
            with (self._shared[self.SHARED_STEPS[st]] if st in self.SHARED_STEPS else contextlib.nullcontext()):
                log(f"{place}: {st}")
                if st not in ("spec", "pass"):
                    llm_down()
                t = time.time()
                with Watch(place, st, len(self.shots_of(place))):
                    ok = getattr(self, f"step_{st}")(place)
            if not ok:
                log(f"{place}: {st} FAILED after {time.time() - t:.0f} s; the place stops here")
                break
            self.mark(place, st)
            for later in STEPS[STEPS.index(st) + 1:]:           # what follows is made again from the new result
                (self.d(place) / f".done_{later}").unlink(missing_ok=True)
            log(f"{place}: {st} done in {time.time() - t:.0f} s")
            if st == "pass":
                self.preflight(place)
            if st == "keys":
                self.restage_keyless(place)

    def _redo(self, place, redo) -> set:
        sl = self.places[place]["slug"]
        return {x for x in redo if ":" not in x} | {x.split(":", 1)[1] for x in redo if x.split(":", 1)[0] == sl}

    def draw_all(self, places, steps, redo=()) -> None:
        """The drawing phase for the whole batch: the keys of every staged place drawn together (draw_phase), each
        place's keys picked, then the shots left without a key staged again in the engine, all of them, and drawn
        again together, once."""
        big = [p for p in places if not self.only_drawn(p) and self.done(p, "stage")]
        drawn = []
        if "redraw" in steps:
            need = [p for p in big if not self.done(p, "redraw") or "redraw" in self._redo(p, redo)]
            if need:
                log(f"drawing phase: {len(need)} place(s): {', '.join(need)}")
                llm_down()
                t = time.time()
                for p, ok in self.draw_phase({p: None for p in need}).items():
                    if not ok:
                        log(f"{p}: redraw FAILED; the place stops here")
                        continue
                    self.mark(p, "redraw")
                    (self.d(p) / ".done_keys").unlink(missing_ok=True)
                    drawn.append(p)
                log(f"drawing phase: done in {time.time() - t:.0f} s")
        if "keys" not in steps:
            return
        keyed = []
        for p in big:
            if self.done(p, "redraw") and (p in drawn or not self.done(p, "keys") or "keys" in self._redo(p, redo)):
                if self.step_keys(p):
                    self.mark(p, "keys")
                    keyed.append(p)
                else:
                    log(f"{p}: keys FAILED")
        # every shot ends with a key: the shots left without one, of every place, staged again (their scene groups
        # only, each taking a clear wide on its people when its tries run out), then drawn together and keyed
        again = {}
        for p in keyed:
            miss = self.keyless(p)
            groups = self.groups_of(p, set(miss)) if miss else []
            if groups:
                log(f"{p}: {len(miss)} shot(s) without a key {miss}: scene(s) {groups} staged again with the clear-wide fallback")
                if self.step_stage(p, only=groups, fallback=miss):
                    again[p] = groups
                else:
                    log(f"{p}: the restage's stage FAILED")
        if again:
            # a shot that had a key keeps it when the restage of its scene gives it none (11-29: a scene staged
            # again for one shot took the keys of two others that had them, 45 keys before the restage, 43 after)
            had = {p: keys_aside(self.keys, self.d(p) / "restage_keep",
                                 [i for i in self.shots_of(p) if (self.keys / f"{i}_s0.png").exists()]) for p in again}
            for p, ok in self.draw_phase(again).items():
                if ok and self.step_keys(p):
                    back = keys_back(self.keys, had[p], self.d(p) / "keys.json")
                    if back:
                        log(f"{p}: {len(back)} shot(s) keep the key they had before the restage {back}")
                    log(f"{p}: after the restage, {len(self.keyless(p))} shot(s) without a key")
                else:
                    log(f"{p}: the restage's drawing FAILED")

    def kept(self, what: str, names: set, tag: str | None = None) -> None:
        """--approve / --unapprove / --restore / --drift for the places named (all when none is)."""
        for place in [p for p in self.places if not names or p in names or self.places[p]["slug"] in names]:
            d = self.d(place)
            if what == "approve":
                log(f"{place}: approved, kept in {PK.approve(d, self.keys, self.shots_of(place), self.set_dir(place))}")
            elif what == "unapprove":
                PK.unapprove(d)
                log(f"{place}: no longer approved")
            elif what == "restore":
                log(f"{place}: put back from {PK.restore(d, self.keys, self.set_dir(place), tag)}")
            elif what == "drift" and PK.approved(d):
                # the planner alone, on the approved state's own inputs, as the rules now stand: no engine, no card
                snap = d / "history" / PK.approved(d)["snapshot"]
                now = d / "drift_specs"
                shutil.rmtree(now, ignore_errors=True)
                sh([PY, HERE / "scenes" / "from_plan.py", self.plan_p, snap / "shots.txt", snap / "cast.json", now,
                    "--pass", snap / "pass.json", "--looks", self.look_p, "--carried", snap / "carried.json",
                    "--set", self.places[place]["set"]],
                   d / "drift.log")
                moved = PK.drift(snap / "specs", now)
                (d / "drift.json").write_text(json.dumps(moved, indent=1))
                log(f"{place}: " + (f"{len(moved)} thing(s) would change: " + "; ".join(moved[:12])
                                    + (" ..." if len(moved) > 12 else "") if moved else "nothing would change"))

    def run(self, only=None, first="shots", last="keys", redo=(), jobs=1, unlock=()):
        """jobs: how many places are worked at once. Each place's steps stay in order; their GPU work queues on the
        line by device, so with two places one draws on one card while the other stages or shapes on the other
        (one place at a time left the second card idle through a night's run, 11-19)."""
        import threading
        from concurrent.futures import ThreadPoolExecutor
        self._shared = {k: threading.Lock() for k in set(self.SHARED_STEPS.values())}
        self.redo_asked = set(redo)
        todo = STEPS[STEPS.index(first):STEPS.index(last) + 1]
        # (by its name, its slug, or words its name holds: "The Old Forge" for a place listed only by this run)
        def named(p):
            return p in only or self.places[p]["slug"] in only or any(
                o and all(w in p.lower() for w in str(o).lower().split()) for o in only)
        places = [p for p in self.places if not only or named(p)]
        # (a place of an earlier plan that this one has no shot in is not built: a plan asked again named the cabin
        # "Cabin Below" where it had said "Cabin Below (inside)", and the old name's set was built for nobody, 20
        # minutes, and stopped at its cast, 12-14. It stays in places.json: a plan naming it again finds its set)
        stale = [p for p in places if not self.shots_of(p)]
        if stale:
            log(f"no shot of this plan is at {', '.join(stale)}: not made")
            places = [p for p in places if p not in stale]
        # an approved place is left as it is: no step of it runs until it is named to --unlock (place_keep)
        for p in [p for p in places if PK.approved(self.d(p)) and p not in unlock and self.places[p]["slug"] not in unlock]:
            log(f"{p}: approved ({PK.approved(self.d(p))['snapshot']}): left as it is; --unlock {self.places[p]['slug']} "
                f"to make it again")
            places.remove(p)
        # two phases for the whole batch: every place staged in 3D first (the engine's card and the shaping card),
        # then every place's keys drawn together on both cards (draw_all). A place's own steps up to its staging:
        after = [x for x in todo if x in DRAW_STEPS]
        todo = [x for x in todo if x not in DRAW_STEPS]
        # (a place that is only drawn takes its manner from a built place's keys, _look_picture: drawn after them)
        late = [p for p in places if self.only_drawn(p)] if after and any(not self.only_drawn(p) for p in places) else []
        places = [p for p in places if p not in late]
        if jobs > 1 and len(places) > 1:
            with ThreadPoolExecutor(max_workers=jobs) as ex:
                for fu in [ex.submit(self.run_place, p, todo, redo) for p in places]:
                    try:
                        fu.result()
                    except Exception as e:                 # one place's failure does not stop the others
                        log(f"a place stopped on an error: {e!r}")
        else:
            for place in places:
                self.run_place(place, todo, redo)
        if after:
            self.draw_all(places, after, redo)
        for place in late:
            self.run_place(place, todo, redo)
        report = {}
        for place in [p for p in self.places if self.shots_of(p)]:
            kp = self.d(place) / "keys.json"
            rows = json.loads(kp.read_text()) if kp.exists() else []
            rows = current_keys(rows, self.done(place, "keys") or self.done(place, "drawn"), self.shots_of(place))
            stale = [r["shot"] for r in rows if not r["key"] and (self.keys / f"{r['shot']}_s0.png").exists()]
            for i in stale:
                # (a shot with no key this time has none, in a place that stopped before its keys as in one that
                # made them: a deck's drawn shot failed three runs on, and the review sheet showed its two-day-old
                # picture of another set, a red wall behind the man, 12-15)
                (self.keys / f"{i}_s0.png").unlink(missing_ok=True)
            if stale:
                log(f"{place}: {len(stale)} picture(s) of an earlier run removed (no key this time): {', '.join(stale)}")
            took = newest_keys(self.keys, [r["shot"] for r in rows if r["key"]])
            if took:
                log(f"{place}: {took} key(s) taken from this place's newer drawing for another stretch")
            have = sum(bool(r["key"]) and (self.keys / f"{r['shot']}_s0.png").exists() for r in rows)
            # (a key kept from a least-bad staging that shows nobody readable is a picture, not a good key: the
            # count said 34 of 34 with five such among them, 11-18)
            poor = [x for x in self.keyless(place) if x in {r["shot"] for r in rows if r["key"]}]
            report[place] = {"shots": len(self.shots_of(place)), "keys": have, "unreadable": poor,
                             "missing": [r for r in rows if not r["key"]]}
        (self.work / "report.json").write_text(json.dumps(report, indent=1))
        log("keys: " + "; ".join(f"{p} {v['keys']}/{v['shots']}" + (f" ({len(v['unreadable'])} unreadable)" if v["unreadable"] else "")
                                 for p, v in report.items()))
        return report


def main():
    a = sys.argv[1:]
    opt = lambda k, dflt=None: a[a.index(k) + 1] if k in a else dflt       # noqa: E731
    def many(k):
        out = []
        for x in (a[a.index(k) + 1:] if k in a else []):
            if x.startswith("--"):
                break
            out.append(x)
        return out
    s = Story(Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3]), opt("--prefix", "st"))
    s.whole = "--metahuman" not in a           # figures as whole generated meshes on the skeleton (cast_char.py --whole),
    #                                      the default since 11-15; --metahuman casts MetaHuman bodies wearing generated outfits
    for what in ("approve", "unapprove", "restore", "drift"):
        if f"--{what}" in a:
            return s.kept(what, set(many(f"--{what}")), opt("--tag"))
    s.run(set(many("--only")), opt("--from", "shots"), opt("--until", "keys"), set(many("--redo")),
          jobs=int(opt("--jobs", "1")), unlock=set(many("--unlock")))


if __name__ == "__main__":
    main()
