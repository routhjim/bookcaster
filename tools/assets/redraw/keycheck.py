"""Checks a redrawn key must pass before it is accepted, from the engine's own facts (GPU: a whole-body pose model
and the local vision judge).

    python -I tools/assets/redraw/keycheck.py CHECK.json            (writes CHECK["out"]; run at a card station)

CHECK: {"out": "/abs/checks.json", "pose_model": "/abs/rtmw.pt" (onnx_torch.py export of RTMW whole-body),
        "judge": true,
        "items": [{"id", "redraw": "/abs/x.png", "engine": "/abs/still.png", "depth": "/abs/depth.png" (optional),
                   "people": [{"key", "box", "head_to_camera_deg", "body_to_camera_deg", "joints2d" (guides.py truth),
                               "noun", "wear", "sheet"}]}]}

Per person whose body is within 100 deg of the camera:
  arms    every arm the engine shows in the frame (its elbow or its hand joint inside the frame and seen: the
          person's own surface there in the engine's depth) is found in the redraw: the pose model's elbow or wrist
          (either side: a mirrored left/right is not a missing arm) within ARM_TOL of the person's height in frame;
  hands   every hand the engine shows (with room in the frame) is found near its joint: four confident hand points
          of the pose model (whole body, then the body down to the hands), or a Grounding DINO "hand" box on the
          person's enlarged crop;
  neck    (face within 60 deg) the chin-to-shoulder-line distance over the eyes-to-chin distance, from the pose
          model, within NECK_TOL of the same measure on the engine still and of the median over this character's
          keys in the run (the accepted set);
  outfit  (head at least OUTFIT_MIN_HEAD of the frame) the judge, with the character's sheet and the crop of the
          neck and chest around the engine's chin: the collar and neckwear the same as on the sheet, or larger,
          open, turned or missing (a forced choice: asked "do they agree", the judge said yes to everything);
  unclothed  (once a picture, with anyone in it) the judge: anyone naked or with a bare chest, belly or hips;
          accept.py makes it blocking: never the kept key.
  face    (facegate.due: not a creature or covered face, head within 60 deg, eyes in frame, head at least 0.12
          of the frame) the judge on the head crop: a human face, or a creature, statue, mask or none (forced
          choice, facegate.HUMAN_Q). accept.py makes a failure blocking: never the kept key.
The same pose measures on the engine still (and its depth picture) are reported too: an arm the still itself does
not show cleanly is the guide's fault, not the redraw's.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # tools/ (vl_judge.py)
import onnx_torch  # noqa: E402
import facegate as FG  # noqa: E402

IN_W, IN_H = 192, 256
MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
SCORE = 0.35             # a confident key point (RTMW SimCC score)
ARM_TOL = 0.09           # of the person's height in frame
LETTERS_Q = ("Are there any written words, letters or captions painted into this picture, as text over it or on a "
             "sign? Answer yes or no.")
UNCLOTHED_Q = ("Is any person in this picture naked, or shown with a bare chest, bare belly or bare hips? "
               "Answer yes or no.")
NECK_TOL = 1.2           # longer than a reference by more than this factor fails
BODY = {"l_sh": 5, "r_sh": 6, "l_el": 7, "r_el": 8, "l_wr": 9, "r_wr": 10, "nose": 0, "l_eye": 1, "r_eye": 2}
CHIN = 23 + 8            # the 68-point face contour's chin, after the 23 body and feet points
HAND_L, HAND_R = slice(91, 112), slice(112, 133)

LOOK_AREA = 0.01         # a large piece is asked about when its mask is at least this share of the frame
LOOK_Q = ("Picture 1 is part of a reference render of a room; Picture 2 is the same part of a film frame of that room. "
          "Look at the main piece of furniture in Picture 2: its build (shape, back, arms) and its material. Which "
          "of these descriptions of the room's pieces fits the piece in Picture 2?")
OUTFIT_Q = ("Picture 1 is a costume reference sheet. Picture 2 shows the same character in a film frame. Compare "
            "the shirt collar and neckwear in Picture 2 with Picture 1. Answer with one word: same, larger, open, "
            "turned, missing.")
COLLAR_Q = ("This is a costume reference sheet of one character. Does the costume have a shirt collar, a necktie, a "
            "cravat, a scarf or other neckwear at the neck? Answer with one word: yes or no.")


def has_neckwear(judge, sheet: str) -> bool:
    """Whether a character's sheet shows a collar or neckwear at all (asked once per sheet, kept beside it). The
    outfit question compares collar and neckwear: of a costume with neither it answered "open" or "turned" for
    eleven keys of fifteen, before the second drawing and after it, and each cost a drawing and a check (11-20)."""
    sp = Path(sheet)
    cp = sp.parent / ".neckwear.json"
    try:
        memo = json.loads(cp.read_text())
    except (OSError, ValueError):
        memo = {}
    key = f"{sp.name}:{int(sp.stat().st_mtime)}"
    if key not in memo:
        memo[key] = judge.ask_images([Image.open(sp).convert("RGB")], COLLAR_Q, 4, 768).strip().lower().startswith("y")
        try:
            cp.write_text(json.dumps(memo, indent=1))
        except OSError:
            pass
    return bool(memo[key])


OUTFIT_MIN_HEAD = 0.15   # head top to chin, of the frame's height: smaller heads are not asked about


class Pose:
    def __init__(self, path: str, dev):
        self.g = onnx_torch.Graph(path, str(dev))
        self.dev = dev

    def __call__(self, img: torch.Tensor, box_px) -> tuple:
        """img: [3, H, W] float RGB 0-255 on the device; box_px: x0, y0, x1, y1. -> (kps [133, 2] px, scores [133])."""
        x0, y0, x1, y1 = box_px
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = (x1 - x0) * 1.25, (y1 - y0) * 1.25
        if w > h * IN_W / IN_H:
            h = w * IN_H / IN_W
        else:
            w = h * IN_W / IN_H
        H, W = img.shape[1:]
        ys = cy - h / 2 + torch.arange(IN_H, device=self.dev).float() * (h / IN_H)     # as OpenCV's warp
        xs = cx - w / 2 + torch.arange(IN_W, device=self.dev).float() * (w / IN_W)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx / (W - 1) * 2 - 1, gy / (H - 1) * 2 - 1], -1)[None]
        crop = F.grid_sample(img[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
        bgr = crop[[2, 1, 0]]                       # the model was trained on OpenCV's BGR pictures
        inp = ((bgr - MEAN.to(self.dev)) / STD.to(self.dev))[None]
        sx, sy = self.g({"input": inp})
        vx, ix = sx[0].max(-1)
        vy, iy = sy[0].max(-1)
        sc = ((vx + vy) / 2).float()
        kx = ix.float() / 2.0 / IN_W * w + cx - w / 2
        ky = iy.float() / 2.0 / IN_H * h + cy - h / 2
        return torch.stack([kx, ky], -1).cpu().numpy(), sc.cpu().numpy()


def load(path: str, dev) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB").resize((1152, 640)), dtype=np.float32)
    return torch.from_numpy(a.copy()).to(dev).permute(2, 0, 1)


def measures(k, s, W, H) -> dict:
    """Pose-model points of one person, in 0-1 frame units, with what they say about arms, hands and the neck."""
    P = lambda i: (float(k[i][0]) / W, float(k[i][1]) / H) if s[i] >= SCORE else None
    out = {n: P(i) for n, i in BODY.items()}
    out["chin"] = P(CHIN)
    out["scores"] = {n: round(float(s[i]), 2) for n, i in BODY.items() if n[2:] in ("el", "wr")}
    out["hand_scores"] = {side: round(float(np.sort(s[sl])[-5]), 2) for side, sl in (("l", HAND_L), ("r", HAND_R))}
    for side, sl in (("l", HAND_L), ("r", HAND_R)):
        hk, hs = k[sl], s[sl]
        good = hk[hs >= 0.3]
        out[f"{side}_hand"] = (float(good[:, 0].mean()) / W, float(good[:, 1].mean()) / H) if len(good) >= 4 else None
    # the face as the pose model finds it (accept.py judges a named person's face against the engine's): the nose
    # and eyes, the face contour's median score, and which way the nose sits between the eyes (the head's turn)
    out["face_scores"] = [round(float(s[i]), 2) for i in (0, 1, 2)]
    out["face_contour"] = round(float(np.median(s[23:91])), 2)
    if out["nose"] and out["l_eye"] and out["r_eye"]:
        mx = (out["l_eye"][0] + out["r_eye"][0]) / 2
        out["yaw"] = round((out["nose"][0] - mx) / max(abs(out["l_eye"][0] - out["r_eye"][0]), 1e-3), 2)
    e = [out["l_eye"], out["r_eye"]]
    sh = [out["l_sh"], out["r_sh"]]
    if all(e) and all(sh) and out["chin"]:
        ey = (e[0][1] + e[1][1]) / 2
        sy = (sh[0][1] + sh[1][1]) / 2
        if out["chin"][1] - ey > 1e-3:
            out["neck_ratio"] = round((sy - out["chin"][1]) / (out["chin"][1] - ey), 3)
    return out


def near(p, q, tol):
    return p is not None and q is not None and ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 <= tol


def gdino_hands(det, path: str, box) -> list:
    """Grounding DINO "hand" boxes (frame 0-1 centres) on the person's own crop, enlarged: the pose model missed
    hands of 12-15 px that were plainly drawn at a man's sides (11-11)."""
    dp, dm = det
    import detect as D
    im = Image.open(path).convert("RGB").resize((1152, 640))
    x0, y0 = max(0.0, box[0] - 0.03), max(0.0, box[1] - 0.03)
    x1, y1 = min(1.0, box[2] + 0.03), min(1.0, box[3] + 0.03)
    c = im.crop((int(x0 * 1152), int(y0 * 640), int(x1 * 1152), int(y1 * 640)))
    sc = max(1.0, 640 / max(1, c.height))
    if sc > 1.0:
        c = c.resize((int(c.width * sc), int(c.height * sc)), Image.BICUBIC)
    out = []
    for b in D.detect(dp, dm, c, ["hand"]).get("hand", []):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        out.append((x0 + cx * (x1 - x0), y0 + cy * (y1 - y0)))
    return out


def gdino_person(det, path: str, box, label: str = "person") -> float:
    """The largest "person" box Grounding DINO finds in a person's own engine box (enlarged), as a share of that
    box: a person present in the engine still and missing from the redraw finds none (11-12: a seated woman hidden
    in the redraw, an empty chair where she sat)."""
    dp, dm = det
    import detect as D
    im = Image.open(path).convert("RGB").resize((1152, 640))
    x0, y0 = max(0.0, box[0] - 0.02), max(0.0, box[1] - 0.02)
    x1, y1 = min(1.0, box[2] + 0.02), min(1.0, box[3] + 0.02)
    c = im.crop((int(x0 * 1152), int(y0 * 640), int(x1 * 1152), int(y1 * 640)))
    if c.width < 16 or c.height < 16:
        return 0.0
    W, H = c.size
    return max([((b[2] - b[0]) * (b[3] - b[1])) / max(1.0, W * H) for b in D.detect(dp, dm, c, [label]).get(label, [])],
               default=0.0)


def arm_hand(m: dict, j2: dict, box) -> dict:
    """Which arms and hands the engine shows (joints in frame and seen) and whether the pose model found each."""
    tol = ARM_TOL * max(0.05, box[3] - box[1])
    # shown: the joint is seen by the engine and has room in the frame (a hand on the frame's edge is half cut)
    shown = lambda n: n in j2 and j2[n][2] and 0.03 < j2[n][0] < 0.97 and j2[n][1] < 0.96
    found_pts = [m.get(x) for x in ("l_el", "r_el", "l_wr", "r_wr", "l_hand", "r_hand")]
    res = {"arms_shown": 0, "arms_found": 0, "hands_shown": 0, "hands_found": 0, "missing": []}
    for side in ("l", "r"):
        pts = [(j2[n][0], j2[n][1]) for n in (f"lowerarm_{side}", f"hand_{side}") if shown(n)]
        if pts:
            res["arms_shown"] += 1
            if any(near(p, q, tol) for p in pts for q in found_pts):
                res["arms_found"] += 1
            else:
                res["missing"].append(f"{side} arm")
        if shown(f"hand_{side}"):
            res["hands_shown"] += 1
            hp = (j2[f"hand_{side}"][0], j2[f"hand_{side}"][1])
            # a hand is its own points (five confident ones), not a wrist: the pose model puts a wrist at the end of
            # a coat's side where no hand is drawn (11-11, the armless key scored 2 of 2 wrists)
            if any(near(hp, q, tol * 1.2) for q in [m.get("l_hand"), m.get("r_hand")] + list(m.get("gd_hands") or [])):
                res["hands_found"] += 1
            else:
                res["missing"].append(f"{side} hand")
    # an arm the engine shows with its hand counts only with that hand found (elbows alone were guessed too)
    res["arms_ok"] = res["arms_found"] == res["arms_shown"] and not any(x.endswith("hand") for x in res["missing"])
    res["hands_ok"] = res["hands_found"] == res["hands_shown"]
    return res


LIT_RISE = 1.5           # a lit source's mask grown upward this many times its height (the flames above it)


def lab_of(img: torch.Tensor, mask_path: str, rise: float = 0.0) -> dict | None:
    """Median CIE Lab of the picture inside an engine mask (img: [3, H, W] RGB 0-255 on the card). rise: the mask
    grown upward by this many times its own height (at least 30 px): flames stand above the source the engine
    lights; at a frame edge the grate's glow was a strip under the redraw's flames and read them as unlit (11-12)."""
    m = torch.from_numpy(np.asarray(Image.open(mask_path).convert("L").resize((img.shape[2], img.shape[1])))).to(img.device) > 127
    if rise and int(m.sum()):
        rows = torch.nonzero(m.any(1)).flatten()
        up, t = max(30, int(rise * (int(rows.max()) - int(rows.min()) + 1))), 0
        g = m.clone()
        while t < up:                            # grown by t rows; shifting by t + 1 more grows it to 2t + 1
            s = min(t + 1, up - t)
            sh = torch.zeros_like(g)
            sh[:-s] = g[s:]
            g |= sh
            t += s
        m = g
    if int(m.sum()) < 50:
        return None
    x = img[:, m] / 255.0
    x = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], device=img.device)
    xyz = (M @ x) / torch.tensor([0.9505, 1.0, 1.089], device=img.device)[:, None]
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-9) ** (1 / 3), 7.787 * xyz + 16 / 116)
    L, a, b = 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])
    q = torch.quantile(L.float()[:: max(1, L.numel() // 20000)], 0.9)
    hot = L >= q                                  # the brightest tenth: a flame, not the dark grate around it
    return {"L": round(float(L.median()), 1), "a": round(float(a.median()), 1), "b": round(float(b.median()), 1),
            "L90": round(float(q), 1), "b90": round(float(b[hot].median()), 1), "px": int(m.sum())}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible: checks run on a card, never on the CPU")
    dev = torch.device("cuda")
    t0 = time.time()
    if sys.argv[1] == "--watch":
        return watch(Path(sys.argv[2]), dev, t0)
    cfgs = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    m = models(cfgs[0], dev, t0)                 # (the models are the same for every list given: loaded once)
    for cfg in cfgs:
        check_list(cfg, *m, dev, t0)


def inbox_lines(inbox: Path, pos: int) -> tuple:
    """The whole lines of a growing file from byte pos on -> ([their messages], the new pos); a line still being
    written waits for the next read."""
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


def watch(inbox: Path, dev, t0, poll_s: float = 1.0, load=None, check=None):
    """The check lists named in a growing inbox ({"cfg": a list's file}), each checked when it comes, the models
    loaded once at the first; {"end": true} ends it after the lists already named. (A place's keys are drawn
    while it is staged, redraw/early.py: checked then too, the drawing phase starts with them judged. Checked
    after the staging, 46 pictures held the phase seven minutes with every one of them already drawn, 11-29)"""
    load, check = load or models, check or check_list
    pos, m, end = 0, None, False
    while not end:
        msgs, pos = inbox_lines(inbox, pos)
        for msg in msgs:
            end = end or bool(msg.get("end"))
            if msg.get("cfg") and Path(msg["cfg"]).exists():
                cfg = json.loads(Path(msg["cfg"]).read_text())
                m = m or load(cfg, dev, t0)
                check(cfg, *m, dev, t0)
        if not end:
            time.sleep(poll_s)


def models(cfg, dev, t0):
    pose = Pose(cfg["pose_model"], dev)
    if cfg.get("selftest"):                      # the torch graph against onnxruntime's output on one input
        z = np.load(cfg["selftest"])
        sx, sy = pose.g({"input": torch.from_numpy(z["x"]).to(dev)})
        print(json.dumps({"selftest_max_abs": [float((sx.cpu() - torch.from_numpy(z["sx"])).abs().max()),
                                               float((sy.cpu() - torch.from_numpy(z["sy"])).abs().max())]}), flush=True)
    det = None
    if cfg.get("hand_detector", True):
        os.environ["DETECT_DEVICE"] = "cuda"
        import detect as D
        D.DEVICE = "cuda"
        dp, dm, _, _ = D.load()
        det = (dp, dm)
    judge = None
    if cfg.get("judge", True):
        import vl_judge as VJ
        judge = VJ.Judge("cuda")
    print(json.dumps({"phase": "load", "s": round(time.time() - t0, 1)}), flush=True)
    return pose, det, judge


FOLLOW_S = float(os.environ.get("KEYCHECK_FOLLOW_S", "0"))     # > 0: the pictures are still being drawn (below)


ALIVE = os.environ.get("KEYCHECK_ALIVE", "")                   # a file that stands while the drawers are at work


def as_they_land(items: list, wait_s: float = FOLLOW_S):
    """The items, each when its picture is there: with KEYCHECK_FOLLOW_S the list is checked beside the drawing
    (on another device), a picture the moment it lands; an item whose picture has not come wait_s after the last
    one landed is left out (its drawing failed). Without it: every item at once, in order."""
    left, last = list(items), time.time()
    while left:
        got = next((it for it in left if Path(it["redraw"]).exists()), None) if wait_s > 0 else left[0]
        if got is None:
            # (while the drawers' own mark stands, they are loaded or waiting their turn on a card: a drawer kept
            # waiting ten minutes by other work on its card had its half of the pictures given up as not drawn, 11-19)
            if time.time() - last > wait_s and not (ALIVE and Path(ALIVE).exists()):
                print(json.dumps({"not_drawn": [it["id"] for it in left]}), flush=True)
                return
            time.sleep(0.5)
            continue
        left.remove(got)
        last = time.time()
        yield got


def check_list(cfg, pose, det, judge, dev, t0):
    # "have": the results of pictures checked before (drawn and checked while their place was staged): kept as
    # they are, their pictures not checked again
    out = json.loads(Path(cfg["have"]).read_text()) if cfg.get("have") and Path(cfg["have"]).exists() else {}
    cache = {}
    for it in as_they_land([it for it in cfg["items"] if it["id"] not in out]):
        r = {"people": {}}
        if judge is not None and it.get("people"):
            # never a key with an unclothed person in it (img3d/clothed.py; blocking in accept.py): the whole picture
            # asked once, as the figure drawings are (a shepherd's figure was shaped naked, 12-01)
            a_ = judge.ask(Image.open(it["redraw"]).convert("RGB"), UNCLOTHED_Q, 3).strip().lower()
            r["unclothed"] = a_.startswith("yes")
        if judge is not None:
            # never a key with words painted into it (a LoRA's trigger word was drawn as a sign over the room, 12-02)
            r["lettered"] = judge.ask(Image.open(it["redraw"]).convert("RGB"), LETTERS_Q, 3).strip().lower().startswith("yes")
        imgs = {"redraw": load(it["redraw"], dev)}
        for kk in ("engine", "depth"):
            if it.get(kk):
                imgs[kk] = cache.setdefault(it[kk], load(it[kk], dev))
        for p in it["people"]:
            if (p.get("body_to_camera_deg") or 0) > 100 or not p.get("box"):
                continue
            b = p["box"]
            if (b[2] - b[0]) * (b[3] - b[1]) < 0.004:
                continue
            if p.get("creature"):
                # a creature: no person's body to measure (arms, hands, neck, collar); only found in the picture at
                # all, by its own noun
                q = {"named": bool(p.get("named")), "creature": True}
                if det is not None and (b[2] - b[0]) * (b[3] - b[1]) >= 0.01:
                    q["person_found"] = {kk: round(gdino_person(det, it[kk], b, p.get("noun") or "animal"), 3)
                                         for kk in ("engine", "redraw") if kk in it}
                r["people"][p["key"]] = q
                continue
            bp = [b[0] * 1152, b[1] * 640, b[2] * 1152, b[3] * 640]
            q = {}
            j2 = p.get("joints2d") or {}
            hy = [j2[n][1] for n in ("hand_l", "hand_r") if n in j2 and 0 <= j2[n][1] < 1]
            for kk, im in imgs.items():
                k, s = pose(im, bp)
                m = measures(k, s, 1152, 640)
                if det is not None and hy:
                    m["gd_hands"] = gdino_hands(det, it[kk] if kk != "redraw" else it["redraw"], b)
                if hy:              # again on the body down to the hands only: hands of 15 px were missed whole-body
                    ub = [bp[0], bp[1], bp[2], min(640.0, (max(hy) + 0.06 * (b[3] - b[1]) + 0.03) * 640)]
                    if ub[3] - ub[1] < (bp[3] - bp[1]) * 0.85:
                        k2, s2 = pose(im, ub)
                        m2 = measures(k2, s2, 1152, 640)
                        for n in ("l_hand", "r_hand", "l_wr", "r_wr", "l_el", "r_el"):
                            m[n] = m[n] or m2[n]
                        m["hand_scores2"] = m2["hand_scores"]
                ah = arm_hand(m, p.get("joints2d") or {}, b)
                q[kk] = dict(ah, neck_ratio=m.get("neck_ratio"), scores=m["scores"], hand_scores=m["hand_scores"],
                             face_scores=m["face_scores"], face_contour=m["face_contour"], yaw=m.get("yaw"),
                             pts={n: m.get(n) for n in ("nose", "l_eye", "r_eye", "chin", "l_wr", "r_wr", "l_el",
                                                        "r_el", "l_sh", "r_sh", "l_hand", "r_hand")})
            j2 = p.get("joints2d") or {}
            hh = (j2["chin"][1] - j2["head_top"][1]) if "chin" in j2 and "head_top" in j2 else 0.0
            if (judge is not None and p.get("sheet") and (p.get("head_to_camera_deg") or 0) < 100
                    and hh >= OUTFIT_MIN_HEAD and 0 <= j2["chin"][1] < 1 and has_neckwear(judge, p["sheet"])):
                # the neck and the top of the chest only, around the engine's chin: in a wide the judge saw a
                # collar "turned" in a few pixels, so only a head big enough in the frame is asked about
                W, H = 1152, 640
                cx, cy = j2["chin"][0], j2["chin"][1]
                im = Image.open(it["redraw"]).convert("RGB").resize((W, H))
                c = im.crop((int(max(0.0, cx - 1.3 * hh * H / W) * W), int(max(0.0, cy - 0.5 * hh) * H),
                             int(min(1.0, cx + 1.3 * hh * H / W) * W), int(min(1.0, cy + 1.1 * hh) * H)))
                a = judge.ask_images([Image.open(p["sheet"]).convert("RGB"), c], OUTFIT_Q, 6, 768).strip().lower()
                q["outfit"] = a
                q["outfit_ok"] = a.startswith("same")
            if judge is not None and FG.due(p):
                # the face gate (facegate.py, blocking in accept.py): a face toward the camera and large enough
                # must be drawn as a human face (a close shot's head drawn as stone passed every face score, 11-18)
                eng = Image.open(it["engine"]).convert("RGB").resize((1152, 640)) if it.get("engine") else None
                q.update(FG.ask(judge, Image.open(it["redraw"]).convert("RGB").resize((1152, 640)), p, eng))
            elif judge is not None and FG.whiskers_due(p):   # (a smaller face: whose whiskers alone)
                q.update(FG.ask_whiskers(judge, Image.open(it["redraw"]).convert("RGB").resize((1152, 640)), p))
            q["named"], q["action"] = bool(p.get("named")), p.get("action")
            if det is not None and (b[2] - b[0]) * (b[3] - b[1]) >= 0.01:   # the person found in the picture at all
                q["person_found"] = {kk: round(gdino_person(det, it[kk], b), 3) for kk in ("engine", "redraw")
                                     if kk in it}
            r["people"][p["key"]] = q
        for p in it["people"]:            # each person's clothes below the chin, redraw and engine (accept.py judges)
            mk = p.get("mask")
            j2 = p.get("joints2d") or {}
            if not mk or not Path(mk).exists() or p.get("creature"):
                continue
            cut = j2["chin"][1] if "chin" in j2 and 0 <= j2["chin"][1] < 1 else 0.0
            m = np.asarray(Image.open(mk).convert("L").resize((1152, 640))).copy()
            m[: int(cut * 640) + 8] = 0
            tmp = Path(cfg["out"]).with_suffix("") .as_posix() + f"_{it['id']}_{p['key']}_torso.png"
            Image.fromarray(m).save(tmp)
            r.setdefault("wear", {})[p["key"]] = {"redraw": lab_of(imgs["redraw"], tmp),
                                                 "engine": lab_of(imgs["engine"], tmp) if "engine" in imgs else None}
            Path(tmp).unlink(missing_ok=True)
            if "chin" in j2 and "head_top" in j2:   # the hair: the person's own pixels above the eye line
                hh = j2["chin"][1] - j2["head_top"][1]
                cx = j2["head_top"][0]
                m = np.asarray(Image.open(mk).convert("L").resize((1152, 640))).copy()
                keep = np.zeros_like(m)
                y0, y1 = int(max(0.0, j2["head_top"][1] - 0.15 * hh) * 640), int((j2["head_top"][1] + 0.45 * hh) * 640)
                x0, x1 = int(max(0.0, cx - 0.55 * hh * 640 / 1152) * 1152), int(min(1.0, cx + 0.55 * hh * 640 / 1152) * 1152)
                keep[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
                if (keep > 127).sum() >= 60:
                    tmp = Path(cfg["out"]).with_suffix("").as_posix() + f"_{it['id']}_{p['key']}_hair.png"
                    Image.fromarray(keep).save(tmp)
                    r.setdefault("hair", {})[p["key"]] = {"redraw": lab_of(imgs["redraw"], tmp),
                                                         "engine": lab_of(imgs["engine"], tmp) if "engine" in imgs
                                                         else None}
                    Path(tmp).unlink(missing_ok=True)
        opts = it.get("look_opts") or []
        if judge is not None and it.get("things") and len(opts) >= 2 and "engine" in it:
            # each large piece's build and material: which of the room's own pieces the redraw's crop is, a closed
            # choice among their descriptions (a fabric wing-back drawn as buttoned leather passed the colour check)
            for t in it["things"]:
                if (t.get("area") or 0) < LOOK_AREA or t["name"] not in {o["name"] for o in opts}:
                    continue
                mk = np.asarray(Image.open(t["mask"]).convert("L").resize((1152, 640))) > 127
                ys, xs = np.nonzero(mk)
                if not len(xs):
                    continue
                bx = (max(0, xs.min() - 12), max(0, ys.min() - 12), min(1152, xs.max() + 12), min(640, ys.max() + 12))
                crops = [Image.open(it[w]).convert("RGB").resize((1152, 640)).crop(bx) for w in ("engine", "redraw")]
                q = (LOOK_Q + "\n" + "\n".join(f"{i + 1}. {o['words']}" for i, o in enumerate(opts))
                     + "\nAnswer with the number only.")
                a_ = judge.ask_images(crops, q, 4, 512).strip()
                num = int("".join(ch for ch in a_ if ch.isdigit()) or 0)
                want = 1 + [o["name"] for o in opts].index(t["name"])
                fill = float(mk.sum()) / max(1, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                r.setdefault("look", {})[t["name"]] = {"answer": a_, "want": want, "got": num, "fill": round(fill, 3),
                                                       "ok": num == want}
        if it.get("things"):              # each large piece's colour inside its engine mask (accept.py judges)
            r["things"] = {t["name"]: lab_of(imgs["redraw"], t["mask"]) for t in it["things"] if t.get("mask")}
            if "engine" in imgs:
                r["things_engine"] = {t["name"]: lab_of(imgs["engine"], t["mask"]) for t in it["things"] if t.get("mask")}
        if it.get("lit"):                 # each lit source's light, redraw and engine, inside its own mask
            r["lit"] = {t["name"]: {"redraw": lab_of(imgs["redraw"], t["lit_mask"], LIT_RISE),
                                    "engine": lab_of(imgs["engine"], t["lit_mask"], LIT_RISE) if "engine" in imgs
                                    else None}
                        for t in it["lit"]}
        out[it["id"]] = r
        # (a creature's entry carries no body checks: no arms, hands or neck to count, 11-17)
        print(json.dumps({"id": it["id"], "people": {k: {"arms": (v.get("redraw", {}).get("arms_found"),
                                                                   v.get("redraw", {}).get("arms_shown")),
                                                          "hands": (v.get("redraw", {}).get("hands_found"),
                                                                    v.get("redraw", {}).get("hands_shown")),
                                                          "neck": v.get("redraw", {}).get("neck_ratio"),
                                                          "neck_engine": v.get("engine", {}).get("neck_ratio"),
                                                          "outfit": v.get("outfit"),
                                                          "human_face": v.get("human_face")}
                                                      for k, v in r["people"].items()}}), flush=True)
    # neck: against the engine still and the character's own median in this run
    by_char = {}
    for iid, r in out.items():
        for k, v in r["people"].items():
            if v.get("redraw", {}).get("neck_ratio") is not None:
                by_char.setdefault(k, []).append(v["redraw"]["neck_ratio"])
    med = {k: statistics.median(v) for k, v in by_char.items()}
    for iid, r in out.items():
        for k, v in r["people"].items():
            n = v.get("redraw", {}).get("neck_ratio")
            e = v.get("engine", {}).get("neck_ratio")
            if n is None:
                v["neck_ok"] = None
                continue
            # provisional (accept.py judges the run's keys together): longer than NECK_TOL times the character's
            # median, or than the engine's reading where that is the longer reference
            v["neck_ok"] = n <= NECK_TOL * med[k] and n <= NECK_TOL * max(e or 0.0, med[k])
            v["neck_refs"] = {"engine": e, "character_median": round(med.get(k, 0), 3)}
    Path(cfg["out"]).write_text(json.dumps(out, indent=1))
    print(json.dumps({"done": len(out), "s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
