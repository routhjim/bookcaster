"""Guide passes for an image model from a scene's engine depth (GPU, torch): run at the image station.

    python -I tools/assets/redraw/guides.py [--set LIBRARY_SET_DIR] SCENE_OUT_DIR [SCENE_OUT_DIR ...]

The scene tool (tools/assets/scenes, spec "guides": true) writes per still the camera's linear depth (UE cm, .exr)
and each person's own depth (only that person drawn). From those, per still, into <scene>/guides/:
  <cam>_depth.png      disparity (near bright), 1st..99th percentile stretched: the ControlNet depth picture
  <cam>_normal.png     camera-space surface normals from the depth (R right, G up, B toward the camera)
  <cam>_lines.png      outlines: depth jumps, creases (normal turns) and every person's silhouette, white on black
  <cam>_mask_<key>.png the person's visible part (where their own depth meets the scene's)
  <cam>_mask_people.png all people, grown a few pixels (a per-pixel strength mask)
  <cam>_pose.png       the people's own bones as an OpenPose picture (left/right by colour; face points only where
                       the head shows them), when the scene recorded joints
and <scene>/truth.json: per still, per person the visible box (0-1, x0 y0 x1 y1), area, the fraction of the
person that is visible, with the scene's angles (head and body to the camera) and camera distance copied from
result.json. With --set (the scene's library set): the set's things (setfacts.py) seen in each still, each with its
visible box, the visible fraction of its sample points (occlusion from the depth) and whether it is lit or a fire.
Device: cuda (pin it with HIP_VISIBLE_DEVICES); it refuses to run on the CPU.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import os
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenes"))
import framing  # noqa: E402
import setfacts  # noqa: E402

FAR_CM = 1.0e5          # a person's own depth is cleared to the far value where they are not drawn
VIS_TOL = 0.015         # visible where the person's depth is within 1.5 % (or 2 cm) of the scene's
CREASE_DEG = 35.0
JUMP = 0.04             # a depth jump of 4 % between neighbours is an outline
FLAME_R_M = {"fire": 0.22, "lamp": 0.04}     # half-size of a light's source: a grate's fire, a lamp's flame
SIDE_DEG = 60.0         # a body turned this far from the camera is side-on: drawn at the lighter tier
HEADS_ST, HEADS_BG = 0.8, 0.3     # the "heads" mask's two strengths (story_keys' room redraw runs with these)
HEADS_AWAY = 0.70                 # ... and the head of someone turned away
HEADS_ROOM, HEADS_BODY = 0.45, 0.60   # what the room and a facing body are redrawn at under that mask
# "faces" (12-10): the same shape for a room drawn from its own sheet, the other way about: each facing head drawn
# wholly anew (the figures' rough faces came through at the people's share), the room well past the engine's plain
# walls toward the sheet's finish, the bodies at the people's share (their pose and framing are the staging's).
# (st, bg) = the mask's white and black; then room, facing body, turned-away body, turned-away head, facing head
# (the head short of 1.0: at 1.0 the drawing starts from noise alone and nothing of the frame's composition is
# kept; the close shots came out as the room drawing's wide view with the person standing in it, 12-10)
# a person side-on (SIDE_DEG to 100 deg) as one facing: held lower (head 0.85, body 0.7) a key lost a man and drew
# two as one, and no profile swung round at the facing share (12-10). (story_keys.py FACES_ST, FACES_BG: st, bg)
FACES = {"st": 0.92, "bg": 0.6, "room": 0.85, "body": 0.8, "away": 0.65, "away_head": 0.8, "head": 0.92,
         "side": 0.8, "side_head": 0.92, "lying": 0.6, "lying_head": 0.8}
# "faces_open" (12-11): the same for a place in the open drawn from its sheet, its ground and far land held at the
# open's share (story_keys.py SHEET_BG): redrawn as a room is, a forge yard's keys moved its hearth and door and hung
# lanterns the set does not have (11-18). Bodies and heads as "faces". (At 0.5 both, a ship's deck and a harbour kept
# the engine's photographic finish under gouache and watercolour styles; the stage a little more than its land, 12-14)
# (At 0.62 and 0.7 a harbour's keys left its set: a quay with garlanded pilings, a warehouse and snow was drawn as a
# ship's deck with a deckhouse, a motor boat, a sunset; nothing of the place is in a key's words, so what the frame
# shows must hold, 12-15)
FACES_OPEN = dict(FACES, bg=0.56, room=0.6)
# ... and the open with the frame's outlines held beside its depth (story_keys STORY_KEYS_LINES): the land may be
# painted further toward the sheet's finish, the outlines keep each thing where the engine has it
FACES_LINES = dict(FACES, bg=0.8, room=0.8)   # (at 0.66 the land kept the engine's finish, outlines or none)
HEADS = {"st": HEADS_ST, "bg": HEADS_BG, "room": HEADS_ROOM, "body": HEADS_BODY, "away": HEADS_BG,
         "away_head": HEADS_AWAY, "head": HEADS_ST, "side": HEADS_BODY, "side_head": HEADS_ST,
         "lying": HEADS_BG, "lying_head": HEADS_BODY}
# a body lying (a baby in a manger, a sleeper in a bed: scenes measure it "lying") and what it lies in, held near the
# engine's frame: at a standing body's share the redraw put a newborn, 0.7% of the frame, on the floor beside the
# manger he lay in, and the manger round him was redrawn at the room's (12-11). Its head a little more (a face)
LYING_MARGIN = 0.6      # what it lies in: its mask grown by this share of its own box's larger side
REGION_PX = 0.06        # a person's own region (their LoRA, their words) reaches this far (frame widths) past them
JOINTS2D = ("head", "FACIAL_L_Eye", "FACIAL_R_Eye", "neck_01", "upperarm_l", "upperarm_r", "lowerarm_l",
            "lowerarm_r", "hand_l", "hand_r", "thigh_l", "thigh_r")


def read_exr(p: Path) -> dict:
    """{channel: float32 array} of an UNCOMPRESSED scanline EXR (the scene tool writes them so; no OpenEXR here)."""
    import struct
    b = p.read_bytes()
    if b[:4] != b"\x76\x2f\x31\x01":
        raise RuntimeError(f"{p}: not an EXR file")
    i, hdr = 8, {}
    while b[i] != 0:
        j = b.index(b"\0", i)
        name = b[i:j].decode()
        k = b.index(b"\0", j + 1)
        typ = b[j + 1:k].decode()
        size = struct.unpack_from("<i", b, k + 1)[0]
        hdr[name] = (typ, b[k + 5:k + 5 + size])
        i = k + 5 + size
    i += 1
    chans, v = [], hdr["channels"][1]
    q = 0
    while v[q] != 0:
        e = v.index(b"\0", q)
        chans.append((v[q:e].decode(), struct.unpack_from("<i", v, e + 1)[0]))
        q = e + 17
    if hdr["compression"][1][0] != 0:
        raise RuntimeError(f"{p}: compressed EXR ({hdr['compression'][1][0]}); write it with compression_quality 1")
    x0, y0, x1, y1 = struct.unpack("<4i", hdr["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    offs = np.frombuffer(b, "<u8", h, i)
    dt = {1: np.float16, 2: np.float32, 0: np.uint32}
    out = {c: np.empty((h, w), np.float32) for c, _ in chans}
    for row, o in enumerate(offs):
        y = struct.unpack_from("<i", b, int(o))[0] - y0
        q = int(o) + 8
        for c, t in chans:
            n = w * np.dtype(dt[t]).itemsize
            out[c][y] = np.frombuffer(b, dt[t], w, q)
            q += n
    return out


def load_depth(p: Path, dev) -> torch.Tensor:
    a = read_exr(p)
    return torch.from_numpy(a["R"]).to(dev).float()          # scene depth (cm) is in R


def save(t: torch.Tensor, p: Path):
    a = t.clamp(0, 255).round().byte().cpu().numpy()
    if a.ndim == 3:
        a = a[..., ::-1]                         # RGB -> BGR for OpenCV
    cv2.imwrite(str(p), np.ascontiguousarray(a))


def normals(d: torch.Tensor, focal_mm: float) -> torch.Tensor:
    h, w = d.shape
    fx = (w / 2) / math.tan(math.atan(18.0 / focal_mm))
    ys, xs = torch.meshgrid(torch.arange(h, device=d.device, dtype=torch.float32),
                            torch.arange(w, device=d.device, dtype=torch.float32), indexing="ij")
    X = (xs - w / 2 + 0.5) * d / fx
    Y = -(ys - h / 2 + 0.5) * d / fx
    P = torch.stack([X, Y, -d], -1)                                   # camera looks along -Z, Y up
    # central differences (one-sided at the border)
    gx = torch.zeros_like(P)
    gy = torch.zeros_like(P)
    gx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    gx[:, 0], gx[:, -1] = P[:, 1] - P[:, 0], P[:, -1] - P[:, -2]
    gy[1:-1] = P[:-2] - P[2:]
    gy[0], gy[-1] = P[0] - P[1], P[-2] - P[-1]
    n = torch.cross(gx, gy, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return n


def edges_bool(m: torch.Tensor) -> torch.Tensor:
    """Boundary pixels of a boolean map."""
    f = m.float()[None, None]
    mx = F.max_pool2d(f, 3, 1, 1)
    mn = -F.max_pool2d(-f, 3, 1, 1)
    return (mx - mn)[0, 0] > 0


def seen_things(things, cam: dict, d: torch.Tensor, n: int = 7) -> list:
    """The set's things in this still: sample points over each thing's box projected through the camera, kept where
    the engine depth says nothing nearer covers them."""
    h, w = d.shape
    out = []
    for t in things:
        c, hf = t["center"], t["half"]
        pts = [[c[0] + hf[0] * (2 * i / (n - 1) - 1), c[1] + hf[1] * (2 * j / (n - 1) - 1), c[2] + hf[2] * (2 * k / (n - 1) - 1)]
               for i in range(n) for j in range(n) for k in range(n)]
        pr = [framing.project(cam, q, (w, h)) for q in pts]
        inside = [q for q in pr if q and 0 <= q[0] < 1 and 0 <= q[1] < 1]
        if not inside:
            continue
        uv = torch.tensor([[q[0] * w, q[1] * h, q[2] * 100.0] for q in inside], device=d.device)
        dm = d[uv[:, 1].long().clamp(0, h - 1), uv[:, 0].long().clamp(0, w - 1)]
        vis = dm >= uv[:, 2] - torch.clamp(uv[:, 2] * 0.04, min=6.0)
        nv = int(vis.sum())
        if nv < 3:
            continue
        v = uv[vis]
        box = [round(float(v[:, 0].min()) / w, 3), round(float(v[:, 1].min()) / h, 3),
               round(float(v[:, 0].max()) / w, 3), round(float(v[:, 1].max()) / h, 3)]
        flame = None
        if t.get("light_pos"):                     # is any part of the light's source (flame, grate) in view
            # points over the source, not only its centre: with one point a fire whose grate showed only at the
            # frame's edge or behind the fender was said to be out, and the redraw drew a cold grate (11-11)
            lp = t["light_pos"]
            r = FLAME_R_M.get("fire" if t.get("fire") else "lamp", 0.04)
            pts_f = [[lp[0] + r * a, lp[1] + r * b, lp[2] + r * 0.6 * c]
                     for a in (-1, -0.5, 0, 0.5, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
            flame = False
            for qq in pts_f:
                q = framing.project(cam, qq, (w, h))
                if q and 0 <= q[0] < 1 and 0 <= q[1] < 1:
                    dd = float(d[min(h - 1, int(q[1] * h)), min(w - 1, int(q[0] * w))])
                    if dd >= q[2] * 100.0 - max(q[2] * 100.0 * 0.06, 10.0):
                        flame = True
                        break
        out.append({"name": t["name"], "kind": t["kind"], "words": t["words"], "lit": t["lit"], "fire": t["fire"],
                    **({"place": t["place"]} if t.get("place") else {}), "large": bool(t.get("large")),
                    "flame_in_view": flame,
                    "box": box, "visible_frac": round(nv / len(pts), 3), **({"view": t["view"]} if t.get("view") else {})})
    return out


def thing_mask(t: dict, cam: dict, d: torch.Tensor, n: int = 24) -> torch.Tensor:
    """Where a set thing's own surface is what the camera sees: points over its box (a fine grid, its floor face
    left out) kept where the engine depth lies ON them (within 3 cm + 1.5 %), splatted and closed. The colour check
    compares a redraw inside it with the run's look of that thing (a chair drawn gold in one shot, red in the next)."""
    h, w = d.shape
    c, hf = t["center"], t["half"]
    lin = torch.linspace(-1, 1, n, device=d.device)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    P = torch.stack([c[0] + hf[0] * gx, c[1] + hf[1] * gy, c[2] + hf[2] * gz], -1).reshape(-1, 3)
    P = P[P[:, 2] > 0.04] if hf[2] > 0.05 else P
    # project (framing.project, vectorised)
    pos = torch.tensor(cam["position"], device=d.device, dtype=torch.float32)
    f = torch.tensor([cam["target"][i] - cam["position"][i] for i in range(3)], device=d.device)
    f = f / f.norm()
    up = torch.tensor([0.0, 0.0, 1.0], device=d.device)
    r = torch.linalg.cross(f, up)
    r = r / r.norm()
    u = torch.linalg.cross(r, f)
    v = P - pos
    z = v @ f
    keep = z > 0.05
    v, z = v[keep], z[keep]
    sw, sh = framing.SENSOR_W, framing.sensor_h((w, h))
    uu = 0.5 + cam["focal_mm"] * (v @ r) / z / sw
    vv = 0.5 - cam["focal_mm"] * (v @ u) / z / sh
    inside = (uu >= 0) & (uu < 1) & (vv >= 0) & (vv < 1)
    uu, vv, z = uu[inside], vv[inside], z[inside]
    m = torch.zeros((h, w), dtype=torch.bool, device=d.device)
    if not len(z):
        return m
    xi, yi = (uu * w).long().clamp(0, w - 1), (vv * h).long().clamp(0, h - 1)
    dm = d[yi, xi]
    on = (dm - z * 100.0).abs() <= 3.0 + 0.015 * z * 100.0
    m[yi[on], xi[on]] = True
    k = max(3, int(round(min(w, h) * 0.012)) | 1)
    m = F.max_pool2d(m.float()[None, None], k, 1, k // 2)[0, 0] > 0.5         # close the splats
    m = -F.max_pool2d(-m.float()[None, None], k, 1, k // 2)[0, 0] > 0.5
    return m


def lit_mask(t: dict, cam: dict, d: torch.Tensor) -> torch.Tensor:
    """Where a lit thing's own light source is what the camera sees: points around its light (FLAME_R_M: a grate's
    fire, a lamp's flame) splatted where the engine depth lies on them or just behind (the glow inside the grate)."""
    h, w = d.shape
    r = FLAME_R_M.get("fire" if t.get("fire") else "lamp", 0.04)
    lp = t["light_pos"]
    lin = torch.linspace(-1, 1, 15, device=d.device)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    P = torch.stack([lp[0] + r * gx, lp[1] + r * gy, lp[2] + r * 0.6 * gz], -1).reshape(-1, 3)
    pos = torch.tensor(cam["position"], device=d.device, dtype=torch.float32)
    f = torch.tensor([cam["target"][i] - cam["position"][i] for i in range(3)], device=d.device)
    f = f / f.norm()
    up = torch.tensor([0.0, 0.0, 1.0], device=d.device)
    rr = torch.linalg.cross(f, up)
    rr = rr / rr.norm()
    u = torch.linalg.cross(rr, f)
    v = P - pos
    z = v @ f
    keep = z > 0.05
    v, z = v[keep], z[keep]
    sw, sh_ = framing.SENSOR_W, framing.sensor_h((w, h))
    uu = 0.5 + cam["focal_mm"] * (v @ rr) / z / sw
    vv = 0.5 - cam["focal_mm"] * (v @ u) / z / sh_
    ins = (uu >= 0) & (uu < 1) & (vv >= 0) & (vv < 1)
    uu, vv, z = uu[ins], vv[ins], z[ins]
    m = torch.zeros((h, w), dtype=torch.bool, device=d.device)
    if not len(z):
        return m
    xi, yi = (uu * w).long().clamp(0, w - 1), (vv * h).long().clamp(0, h - 1)
    dm = d[yi, xi]
    seen = dm >= z * 100.0 - (6.0 + 0.04 * z * 100.0)              # nothing nearer than the source covers it
    m[yi[seen], xi[seen]] = True
    k = max(3, int(round(min(w, h) * 0.015)) | 1)
    m = F.max_pool2d(m.float()[None, None], k, 1, k // 2)[0, 0] > 0.5
    return m


# OpenPose 18-point body (COCO order) and its usual colours: the ControlNet Union reads left and right from them
OP_COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
             [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255],
             [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]
OP_LIMBS = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14],
            [2, 1], [1, 15], [15, 17], [1, 16], [16, 18]]


def op_points(m: dict, cam: dict) -> list:
    """18 set-frame points (None where the camera cannot see them) from a person's measured joints: the face points
    (nose, eyes) only when the head faces the camera enough to show them, each ear unless the head hides it."""
    j = m.get("joints") or {}
    need = ("upperarm_l", "upperarm_r", "head", "FACIAL_L_Eye", "FACIAL_R_Eye")
    if not all(n in j for n in need):
        return []
    mid = lambda a, b: [(a[i] + b[i]) / 2 for i in range(3)]
    f = m["head_fwd_xy"]
    right = [f[1], -f[0], 0.0]                          # the person's right, in plan
    eye_l, eye_r = j["FACIAL_L_Eye"], j["FACIAL_R_Eye"]
    em = mid(eye_l, eye_r)
    nose = [em[0] + f[0] * 0.07, em[1] + f[1] * 0.07, em[2] - 0.04]
    hd = j["head"]
    ear_r = [hd[0] + right[0] * 0.075, hd[1] + right[1] * 0.075, em[2] - 0.01]
    ear_l = [hd[0] - right[0] * 0.075, hd[1] - right[1] * 0.075, em[2] - 0.01]
    to_cam = [cam["position"][i] - hd[i] for i in range(2)]
    n = math.hypot(*to_cam) or 1.0
    to_cam = [to_cam[0] / n, to_cam[1] / n]
    facing = f[0] * to_cam[0] + f[1] * to_cam[1]        # 1 = facing the camera, -1 = turned away
    side_r = right[0] * to_cam[0] + right[1] * to_cam[1]
    show_face = facing > -0.17                          # nose and eyes: up to ~100 deg off the camera
    pts = [nose if show_face else None, mid(j["upperarm_l"], j["upperarm_r"]),
           j["upperarm_r"], j.get("lowerarm_r"), j.get("hand_r"), j["upperarm_l"], j.get("lowerarm_l"), j.get("hand_l"),
           j.get("thigh_r"), j.get("calf_r"), j.get("foot_r"), j.get("thigh_l"), j.get("calf_l"), j.get("foot_l"),
           eye_r if show_face and (facing > 0.5 or side_r > 0) else None,
           eye_l if show_face and (facing > 0.5 or side_r < 0) else None,
           ear_r if side_r > -0.6 else None, ear_l if side_r < 0.6 else None]
    return pts


def pose_picture(res: dict, cam: dict, w: int, h: int, path: Path):
    """The engine's own bones as an OpenPose picture (black ground, coloured limbs, left and right by colour)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (0, 0, 0))
    d = ImageDraw.Draw(im)
    n = 0
    for key, sub in res.get("subjects", {}).items():
        pts = op_points(sub.get("measured") or {}, cam)
        if not pts:
            continue
        uv = []
        for q in pts:
            pr = framing.project(cam, q, (w, h)) if q else None
            uv.append((pr[0] * w, pr[1] * h) if pr else None)
        sw = max(3, int(w / 1152 * 5))
        for i, (a, b) in enumerate(OP_LIMBS):
            pa, pb = uv[a - 1], uv[b - 1]
            if pa and pb:
                d.line([pa, pb], fill=tuple(int(c * 0.6) for c in OP_COLORS[i]), width=sw * 2)
        for i, q in enumerate(uv):
            if q:
                d.ellipse([q[0] - sw, q[1] - sw, q[0] + sw, q[1] + sw], fill=tuple(OP_COLORS[i]))
        n += 1
    im.save(path)
    return n


def regions(masks: dict, w: int, h: int, dev) -> dict:
    """Each person's own region: the pixels nearer to their visible mask than to anyone else's, up to REGION_PX of
    the frame's width past it (grown one pixel ring at a time; a pixel goes to the first mask that reaches it). With
    padded boxes as LoRA regions two people standing close shared one region, and the redraw put one man's coat on
    the other (11-11)."""
    keys = list(masks)
    lab = torch.full((h, w), -1, dtype=torch.long, device=dev)
    grown = []
    for i, k in enumerate(keys):
        m = masks[k]
        lab[m & (lab < 0)] = i
        grown.append(m.clone())
    for _ in range(max(1, int(REGION_PX * w))):
        new = []
        for i, g in enumerate(grown):
            gg = F.max_pool2d(g.float()[None, None], 3, 1, 1)[0, 0] > 0.5
            lab[gg & (lab < 0)] = i
            new.append(gg & (lab == i))
        grown = new
    return {k: lab == i for i, k in enumerate(keys)}


def joints2d(sub: dict, cam: dict, mask: torch.Tensor | None, w: int, h: int) -> dict:
    """The person's joints in the frame: {name: [u, v, seen]} (seen: the person's own surface is what the camera
    sees there, the visible mask within 2 px), plus the chin from the measured head; None when behind the camera."""
    m = sub.get("measured") or {}
    j = dict(m.get("joints") or {})
    if m.get("eye_xy") and m.get("chin_z") is not None:
        j["chin"] = [m["eye_xy"][0], m["eye_xy"][1], m["chin_z"]]
        j["head_top"] = [m["eye_xy"][0], m["eye_xy"][1], m["head_top_z"]]
    out = {}
    for n in JOINTS2D + ("chin", "head_top"):
        if n not in j:
            continue
        q = framing.project(cam, j[n], (w, h))
        if not q:
            continue
        inside = 0 <= q[0] < 1 and 0 <= q[1] < 1
        seen = False
        if inside and mask is not None:
            x, y = int(q[0] * w), int(q[1] * h)
            seen = bool(mask[max(0, y - 2):y + 3, max(0, x - 2):x + 3].any())
        out[n] = [round(q[0], 4), round(q[1], 4), seen]
    return out


THINGS_GROW_PX = 9       # a thing's share reaches this far round it (its edge)
# ... and one in a hand this share of its own size in the frame, over the hand that holds it (with the thing alone
# held, the hand round it was painted open or elsewhere and the thing went with it: 12 of 30 kept, 12-16)
THINGS_HAND_K = 0.7
THINGS_OFF_HAND = ("head", "on")   # where a thing is that no hand closes round (scene_job's "at")
THINGS_NEAR_CM = 6.0     # ... and only where the frame's depth is the thing's own, this near (what stands before it is not it)


def things_mask(things: list, cam: dict, depth_cm: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Where the still shows what people hold, wear on the head or work on (scene_job's shot "things": each a placed
    box, set frame, m): the box's outline in the frame, where the frame's depth is the box's own, grown a little.
    uint8, 255 inside; None when nothing of them shows. (12-16: a mug stood right in a hand in the frame and every
    key painted the hand empty: a thing a few dozen pixels across does not outlast a redraw that keeps a fifth of
    the frame, and the key's words say nothing of it.)"""
    out = np.zeros((h, w), np.uint8)
    for t in things or []:
        c, e = t.get("center"), t.get("half_m")
        if not c or not e:
            continue
        qs = [framing.project(cam, [c[0] + sx * e[0], c[1] + sy * e[1], c[2] + sz * e[2]], (w, h))
              for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        if any(q is None for q in qs):
            continue
        hull = cv2.convexHull(np.array([[q[0] * w, q[1] * h] for q in qs], np.float32)).astype(np.int32)
        one = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(one, hull, 255)
        z0, z1 = min(q[2] for q in qs) * 100.0, max(q[2] for q in qs) * 100.0
        one[(depth_cm < z0 - THINGS_NEAR_CM) | (depth_cm > z1 + THINGS_NEAR_CM)] = 0
        if not one.any():
            continue
        k = THINGS_GROW_PX
        if t.get("at") not in THINGS_OFF_HAND:
            bx = cv2.boundingRect(hull)
            k = max(k, int(THINGS_HAND_K * max(bx[2], bx[3])) * 2 + 1)
        out |= cv2.dilate(one, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if not out.any():
        return None
    return out


def stood_rects(sd: Path, things, cam: dict, people: dict) -> dict:
    """{figure key: [x0, y0, x1, y1]} (frame shares) for each figure in the still that the scene's job stood up on a
    set thing ("on": scene.py from the plan's "on_thing"): the thing's own box in the frame, taken down to the floor
    under it (a stand, a shelf, whatever carries it)."""
    jp = sd / "job.json"
    if not things or not jp.exists():
        return {}
    j = json.loads(jp.read_text())
    out = {}
    for key, f in (j.get("job", j).get("figures") or {}).items():
        t = next((t for t in things if t["name"] == f.get("on")), None)
        if not t or not (people.get(key) or {}).get("box"):
            continue
        c, hf = t["center"], t["half"]
        pts = [framing.project(cam, [c[0] + sx * hf[0], c[1] + sy * hf[1], z])
               for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, c[2] + hf[2])]
        pts = [q for q in pts if q]
        if len(pts) < 2:
            continue
        out[key] = [min(q[0] for q in pts), min(q[1] for q in pts), max(q[0] for q in pts), max(q[1] for q in pts)]
    return out


def one_scene(sd: Path, dev, things=None, day=None):
    res = json.loads((sd / "result.json").read_text())
    g = sd / "guides"
    truth = {"scene": sd.name, "shots": {}}
    for sh in res.get("shots", []):
        gd = sh.get("guides") or {}
        if not gd.get("depth"):
            continue
        cam = sh["name"]
        d = load_depth(Path(gd["depth"]), dev)
        h, w = d.shape
        valid = (d > 1) & (d < FAR_CM * 0.5)
        disp = torch.where(valid, 1.0 / d.clamp_min(1.0), torch.zeros_like(d))
        lo, hi = torch.quantile(disp[valid][::7], torch.tensor([0.01, 0.99], device=dev))
        dimg = ((disp - lo) / (hi - lo + 1e-9)).clamp(0, 1) * 255
        save(dimg, g / f"{cam}_depth.png")
        n = normals(d, sh["camera"]["focal_mm"])
        save(((n * 0.5 + 0.5) * 255), g / f"{cam}_normal.png")
        # outlines: depth jumps, creases, people's silhouettes
        r = d.clamp_min(1.0)
        jx = torch.zeros_like(d, dtype=torch.bool)
        jx[:, 1:] = (r[:, 1:] - r[:, :-1]).abs() / torch.minimum(r[:, 1:], r[:, :-1]) > JUMP
        jy = torch.zeros_like(jx)
        jy[1:] = (r[1:] - r[:-1]).abs() / torch.minimum(r[1:], r[:-1]) > JUMP
        cos = math.cos(math.radians(CREASE_DEG))
        cx = torch.zeros_like(jx)
        cx[:, 1:] = (n[:, 1:] * n[:, :-1]).sum(-1) < cos
        cy = torch.zeros_like(jx)
        cy[1:] = (n[1:] * n[:-1]).sum(-1) < cos
        lines = jx | jy | cx | cy
        people = {}
        for k, path in gd.items():
            if not k.startswith("depth_"):
                continue
            key = k[len("depth_"):]
            dp = load_depth(Path(path), dev)
            drawn = (dp > 1) & (dp < FAR_CM * 0.5)
            vis = drawn & ((dp - d).abs() <= torch.maximum(d * VIS_TOL, torch.full_like(d, 2.0)))
            save(vis.float() * 255, g / f"{cam}_mask_{key}.png")
            lines |= edges_bool(vis)
            nv, nd = int(vis.sum()), int(drawn.sum())
            box = None
            if nv:
                ys, xs = torch.nonzero(vis, as_tuple=True)
                box = [round(xs.min().item() / w, 4), round(ys.min().item() / h, 4),
                       round((xs.max().item() + 1) / w, 4), round((ys.max().item() + 1) / h, 4)]
            people[key] = {"box": box, "area": round(nv / (w * h), 5), "visible_frac": round(nv / nd, 3) if nd else 0.0,
                           **(sh.get("truth") or {}).get(key, {})}
        if people:                       # each person's own region (their LoRA and words), not overlapping
            ms = {k: torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{k}.png"), 0) > 127).to(dev) for k in people}
            for k, rg in regions(ms, w, h, dev).items():
                save(rg.float() * 255, g / f"{cam}_region_{k}.png")
                people[k]["region"] = str(g / f"{cam}_region_{k}.png")
                people[k]["joints2d"] = joints2d(res.get("subjects", {}).get(k, {}), sh["camera"], ms[k], w, h)
        if people:                       # all people at once, grown a little: the per-pixel strength mask
            for name, keep in (("people", lambda v: True),
                               ("front", lambda v: (v.get("body_to_camera_deg") or 0) <= 100)):
                allp = torch.zeros_like(d, dtype=torch.bool)
                for key, v in people.items():
                    if keep(v):
                        allp |= torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{key}.png"), 0) > 127).to(dev)
                allp = F.max_pool2d(allp.float()[None, None], 9, 1, 4)[0, 0] > 0.5
                save(allp.float() * 255, g / f"{cam}_mask_{name}.png")
            # three levels for a per-pixel strength (qwen_image reads the grey as a blend of its two strengths):
            # people facing within 100 deg white, the room mid grey, people turned past 100 deg black (they keep the
            # guide's body: at higher strength the model swung a turned-away body to profile, 11-11 round 1)
            # people side-on (60-100 deg) a quarter of the way up from the room's strength to the people's: at the
            # full strength the redraw swung two men in profile in a wide round to face the camera (11-11)
            tier = torch.full_like(d, 128.0)
            bd = lambda v: v.get("body_to_camera_deg") or 0
            for val, keep in ((255.0, lambda v: bd(v) < SIDE_DEG), (64.0, lambda v: SIDE_DEG <= bd(v) <= 100),
                              (0.0, lambda v: bd(v) > 100)):
                for key, v in people.items():
                    if keep(v):
                        m = torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{key}.png"), 0) > 127).to(dev)
                        m = F.max_pool2d(m.float()[None, None], 9, 1, 4)[0, 0] > 0.5
                        tier[m] = val
            save(tier, g / f"{cam}_mask_tiered.png")
            # "heads": the room and the bodies held near the engine's frame, each facing person's head redrawn in
            # full (the face and hair are the person's own, from their sheet and model; the body, the hands and
            # what they hold are the staging's). Greys for strengths HEADS_ST (white) down to HEADS_BG (black).
            # With the whole body at the people's strength a key moved the tool and what it struck; with all of
            # it low the head kept the figure's own rough hair and face (11-18, seven shots at three strengths)
            rows = torch.arange(h, device=dev, dtype=torch.float32)[:, None].expand(h, w)
            lying = {}                                       # a body lying, grown over what it lies in
            for key, v in people.items():
                if ((res.get("subjects", {}).get(key) or {}).get("measured") or {}).get("lying") and v.get("box"):
                    m = torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{key}.png"), 0) > 127).to(dev)
                    bx = v["box"]
                    k_ = int(LYING_MARGIN * max((bx[2] - bx[0]) * w, (bx[3] - bx[1]) * h)) // 2 * 2 + 1
                    lying[key] = F.max_pool2d(m.float()[None, None], max(k_, 9), 1, max(k_, 9) // 2)[0, 0] > 0.5
            for key, rect in stood_rects(sd, things, sh["camera"], people).items():
                # a figure the staging stood up on a set thing, and that thing down to the floor under it, held
                # as a lying body and its bed are: redrawn at the room's share the thing was left out and the
                # figure hung in the air where it had stood (12-26)
                m = torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{key}.png"), 0) > 127).to(dev)
                m = F.max_pool2d(m.float()[None, None], 9, 1, 4)[0, 0] > 0.5
                x0, y0, x1, y1 = (int(rect[0] * w), int(rect[1] * h), int(rect[2] * w) + 1, int(rect[3] * h) + 1)
                m[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True
                lying[key] = m
            for mname, lv in (("heads", HEADS), ("faces", FACES), ("faces_open", FACES_OPEN), ("faces_lines", FACES_LINES)):
                gv = lambda t, lv=lv: 255.0 * (t - lv["bg"]) / (lv["st"] - lv["bg"])     # noqa: E731
                hd = torch.full_like(d, gv(lv["room"]))
                for lm in lying.values():
                    hd[lm] = gv(lv["lying"])
                for key, v in people.items():
                    m = torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{key}.png"), 0) > 127).to(dev)
                    m = F.max_pool2d(m.float()[None, None], 9, 1, 4)[0, 0] > 0.5
                    away, side = bd(v) > 100, SIDE_DEG <= bd(v) <= 100
                    if key in lying:                    # (held below, under the people in front of it)
                        continue
                    hd[m] = gv(lv["away"]) if away else gv(lv["side"]) if side else gv(lv["body"])
                    j2 = v.get("joints2d") or {}
                    if "chin" in j2 and "head_top" in j2:
                        hh = max(j2["chin"][1] - j2["head_top"][1], 1e-3)
                        y1 = (j2["chin"][1] + 0.25 * hh) * h                         # (the chin and the neck's top)
                        hm = m & (rows <= y1)
                        # (a head seen from behind too, a little less: left at the body's share, a made figure's
                        # rough hair stayed in the key as a white cap)
                        hd[F.max_pool2d(hm.float()[None, None], 9, 1, 4)[0, 0] > 0.5] = \
                            gv(lv["away_head"]) if away else gv(lv["side_head"]) if side else gv(lv["head"])
                for key, lm in lying.items():               # (its face: over any neighbour's body share)
                    j2 = people[key].get("joints2d") or {}
                    if "chin" in j2 and "head_top" in j2:
                        cx_, cy_ = (j2["chin"][0] + j2["head_top"][0]) / 2 * w, (j2["chin"][1] + j2["head_top"][1]) / 2 * h
                        r_ = max(abs(j2["chin"][0] - j2["head_top"][0]) * w, abs(j2["chin"][1] - j2["head_top"][1]) * h, 4.0)
                        cols = torch.arange(w, device=dev, dtype=torch.float32)[None, :].expand(h, w)
                        hd[((cols - cx_) ** 2 + (rows - cy_) ** 2) <= r_ ** 2] = gv(lv["lying_head"])
                save(hd.clamp(0, 255), g / f"{cam}_mask_{mname}.png")
        tm = things_mask(sh.get("things"), sh["camera"], d.cpu().numpy(), w, h)
        if tm is not None:
            cv2.imwrite(str(g / f"{cam}_mask_things.png"), tm)
        else:
            (g / f"{cam}_mask_things.png").unlink(missing_ok=True)
        lines = F.max_pool2d(lines.float()[None, None], 3, 1, 1)[0, 0] > 0.5     # 3 px lines
        save(lines.float() * 255, g / f"{cam}_lines.png")
        truth["shots"][cam] = {"still": sh["path"], "kind": sh.get("kind"), "camera": sh["camera"], "people": people,
                               "speaker": sh.get("speaker"), "reject": sh.get("reject"),
                               "depth_range_cm": [round(float(d[valid].min()), 1), round(float(d[valid].max()), 1)]}
        if pose_picture(res, sh["camera"], w, h, g / f"{cam}_pose.png"):
            truth["shots"][cam]["pose"] = str(g / f"{cam}_pose.png")
        if things is not None:
            hid = set(res.get("hidden") or [])       # set items the scene hid (a figure brought its own chair)
            truth["shots"][cam]["things"] = seen_things([t for t in things if t["name"] not in hid], sh["camera"], d)
            pm = torch.zeros_like(d, dtype=torch.bool)               # people in front take their pixels
            for key in people:
                pm |= torch.from_numpy(cv2.imread(str(g / f"{cam}_mask_{key}.png"), 0) > 127).to(dev)
            by = {t["name"]: t for t in things}
            for st in truth["shots"][cam]["things"]:
                t = by.get(st["name"])
                if t and t.get("lit") and t.get("light_pos"):      # the lit source itself (flame, grate): any sliver
                    lm = lit_mask(t, sh["camera"], d) & ~pm
                    if int(lm.sum()) > 0.0003 * w * h:
                        save(lm.float() * 255, g / f"{cam}_lit_{st['name']}.png")
                        st["lit_mask"] = str(g / f"{cam}_lit_{st['name']}.png")
                        st["lit_area"] = round(float(lm.float().mean()), 5)
                if st.get("large") and st["name"] in by:
                    tm = thing_mask(by[st["name"]], sh["camera"], d) & ~pm
                    if int(tm.sum()) > 0.003 * w * h:
                        save(tm.float() * 255, g / f"{cam}_thing_{st['name']}.png")
                        st["mask"] = str(g / f"{cam}_thing_{st['name']}.png")
                        st["mask_area"] = round(float(tm.float().mean()), 4)
            truth["shots"][cam]["daylight"] = day
    (sd / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def main():
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible: guides run on a card (HIP_VISIBLE_DEVICES), never on the CPU")
    dev = torch.device("cuda")
    args = sys.argv[1:]
    things = day = None
    if args and args[0] == "--set":
        things, day = setfacts.things(args[1]), setfacts.daylight(args[1])
        args = args[2:]
    for a in args:
        t = one_scene(Path(a), dev, things, day)
        for cam, s in t["shots"].items():
            print(cam, [(x["name"], x["visible_frac"]) for x in s.get("things", [])], s["depth_range_cm"], {k: (v["box"], v["area"], v.get("head_to_camera_deg")) for k, v in s["people"].items()},
                  flush=True)


if __name__ == "__main__":
    main()
