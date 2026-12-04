"""A drawn room blocked out: each piece a plain block of its own size, set where, seen from the drawing's own
camera, it covers the piece's box in the drawing (stdlib; PIL for the overlay).

    python tools/assets/sets/blocks.py WORLD_SHEET.png SHEET_DEPTH.json SET_SPEC.json OUT.png

The drawing's camera is the depth model's (img3d/concept_depth.py): its eye in the room's frame (x to the right,
y toward the back wall, z up) looking along +y, level, as wide as "hfov_deg". A block of size (w, d, h) whose
middle of its foot stands at (x, y) is seen as a box in the picture (shares of its width and height); a piece's
box in the drawing (concept.sheet_props boxes) says where it is seen. `fit` puts a block where its seen box is the
drawing's: across from the middle of the box, as far off as its width or its height says (the nearer of the two:
what stands before a thing hides some of it and makes it seem farther). `iou` says how well a block's seen box
matches the drawing's; the set builder keeps, of the measure's place and the fitted one, the one that matches
better (sets/place_build.py blocked). The overlay draws each piece's block over the drawing: its seen box, and
the drawing's box, for anyone to see at a glance whether the set stands as its drawing does.

(12-04: the study's layout was taken from one point per thing, the floor under its box's bottom; a desk before a
fireplace hid the fireplace's foot and it stood in the middle of the room; nothing compared the set with its
drawing as the drawing's camera sees it.)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HFOV_DEG = 65.0          # the drawing's field of view where the measure gives none
ASPECT = 1344 / 768      # the sheet's width over its height (story_keys SHEET_SIZE)


def camera(depth: dict, aspect: float = ASPECT) -> dict:
    if isinstance(depth.get("camera"), dict) and depth["camera"].get("intr"):
        # the drawing's own camera as the depth measure fitted it: tilted, off-centre, as it truly sees
        return dict(depth["camera"], exact=True, eye=[float(v) for v in (depth.get("eye") or [0, 0, 1.5])[:3]],
                    fx=float(depth["camera"]["intr"][0]), fy=float(depth["camera"]["intr"][1]))
    eye = [float(v) for v in (depth.get("eye") or [0.0, -2.0, 1.5])[:3]]
    hf = math.radians(float(depth.get("hfov_deg") or HFOV_DEG))
    fx = 0.5 / math.tan(hf / 2)                         # (in shares of the picture's width)
    return {"eye": eye, "fx": fx, "fy": fx * aspect}    # (in shares of its height)


def project(cam: dict, p) -> tuple | None:
    """A point of the room as a point of the picture (shares: u to the right, v down), or None behind the eye."""
    if cam.get("exact"):
        fx, fy, cx, cy = cam["intr"]
        r, f, u = cam["axes"]
        k = cam["scale"] or 1.0
        rq = (float(p[0]) / k + cam["cx"], float(p[1]) / k + cam["cy"], float(p[2]) / k - cam["d"])
        q = [r[i] * rq[0] + f[i] * rq[1] + u[i] * rq[2] for i in range(3)]       # (the room's point in the camera's)
        if q[2] <= 0.05:
            return None
        return cx + fx * q[0] / q[2], cy + fy * q[1] / q[2]
    ex, ey, ez = cam["eye"]
    dy = float(p[1]) - ey
    if dy <= 0.05:
        return None
    return 0.5 + cam["fx"] * (float(p[0]) - ex) / dy, 0.5 - cam["fy"] * (float(p[2]) - ez) / dy


def unproject(cam: dict, u: float, v: float, z: float) -> list | None:
    """The point of the room at height z that the picture's point (u, v) shows: [x, y], or None (the line of sight
    never comes to that height before the eye)."""
    if cam.get("exact"):
        fx, fy, cx, cy = cam["intr"]
        r, f, up = cam["axes"]
        k = cam["scale"] or 1.0
        q = ((u - cx) / fx, (v - cy) / fy, 1.0)                  # (the ray in the camera's frame)
        dr = [sum(r[i] * q[i] for i in range(3)), sum(f[i] * q[i] for i in range(3)), sum(up[i] * q[i] for i in range(3))]
        o = [-cam["cx"], -cam["cy"], cam["d"]]                   # (the eye in the room's frame, before its scale)
        if abs(dr[2]) < 1e-9:
            return None
        t = (z / k - o[2]) / dr[2]
        if t <= 0:
            return None
        return [round((o[0] + t * dr[0]) * k, 3), round((o[1] + t * dr[1]) * k, 3)]
    ex, ey, ez = cam["eye"]
    dv = (0.5 - v) / cam["fy"]                                   # (rise per metre ahead)
    if abs(dv) < 1e-9:
        return None
    dist = (z - ez) / dv
    if dist <= 0:
        return None
    return [round(ex + (u - 0.5) * dist / cam["fx"], 3), round(ey + dist, 3)]


def seen_box(cam: dict, xy, size, facing=(0.0, -1.0), z0: float = 0.0) -> list | None:
    """A block's box in the picture: its eight corners seen, [u0, v0, u1, v1]; None when any is behind the eye."""
    w, d, h = (float(v) for v in size[:3])
    f = facing if facing else (0.0, -1.0)
    fl = math.hypot(f[0], f[1]) or 1.0
    fx_, fy_ = f[0] / fl, f[1] / fl
    rx, ry = -fy_, fx_                                   # (across its front)
    pts = []
    for a in (-0.5, 0.5):
        for b in (-0.5, 0.5):
            cx, cy = xy[0] + rx * a * w + fx_ * b * d, xy[1] + ry * a * w + fy_ * b * d
            for z in (z0, z0 + h):
                q = project(cam, (cx, cy, z))
                if q is None:
                    return None
                pts.append(q)
    us, vs = [q[0] for q in pts], [q[1] for q in pts]
    return [min(us), min(vs), max(us), max(vs)]


def iou(a, b) -> float:
    if not a or not b:
        return 0.0
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def fit(cam: dict, box: list, size, facing=(0.0, -1.0), raised: float = 0.0) -> list | None:
    """Where a block of this size stands so that it is seen as the box: [x, y] of the middle of its foot, or None.
    Its distance is the nearer of what its seen width and its seen height say; then it is moved across and along
    the line of sight until its seen box's middle is the box's (a few steps)."""
    u0, v0, u1, v1 = (float(v) for v in box)
    w, d, h = (float(v) for v in size[:3])
    if u1 - u0 <= 1e-3 or v1 - v0 <= 1e-3:
        return None
    ex, ey, ez = cam["eye"]
    dist = min(cam["fx"] * w / (u1 - u0), cam["fy"] * h / (v1 - v0))
    xy = [ex + ((u0 + u1) / 2 - 0.5) * dist / cam["fx"], ey + dist + d / 2]
    for _ in range(12):
        sb = seen_box(cam, xy, (w, d, h + raised), facing)
        if not sb:
            return None
        # (seen as large as the box the nearer way: what stands before it hides some of it, never makes it larger)
        k = min((sb[2] - sb[0]) / (u1 - u0), (sb[3] - sb[1]) / (v1 - v0))
        dy = (xy[1] - ey) * k
        du = (u0 + u1) / 2 - (sb[0] + sb[2]) / 2
        xy = [xy[0] + du * (xy[1] - ey) / cam["fx"], ey + dy]
    return [round(xy[0], 3), round(xy[1], 3)]


def overlay(sheet: Path, cam: dict, rows: list, out: Path) -> None:
    """The drawing with, for each piece, its box in the drawing (thin) and its block as the set has it (thick),
    each pair in one colour, named."""
    from PIL import Image, ImageDraw
    im = Image.open(sheet).convert("RGB")
    W, H = im.size
    dr = ImageDraw.Draw(im)
    cols = [(255, 80, 80), (80, 200, 255), (120, 255, 120), (255, 200, 60), (220, 120, 255), (255, 140, 200),
            (100, 255, 220), (255, 255, 120)]
    for k, r in enumerate(rows):
        c = cols[k % len(cols)]
        if r.get("box"):
            b = r["box"]
            dr.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=c, width=1)
        if r.get("seen"):
            s = r["seen"]
            dr.rectangle([s[0] * W, s[1] * H, s[2] * W, s[3] * H], outline=c, width=4)
            dr.text((s[0] * W + 4, s[1] * H + 4), f"{r['name']} {r.get('iou', 0):.2f}", fill=c)
    im.save(out)


def main():
    sheet, dep, spec, out = (Path(v) for v in sys.argv[1:5])
    depth = json.loads(dep.read_text())
    cam = camera(depth)
    boxes = depth.get("boxes") or {}
    sp = json.loads(spec.read_text())
    rows = []
    for it in (sp.get("fixtures") or []) + (sp.get("props") or []):
        pid = it.get("id") or it.get("piece")
        sz = it.get("size_m")
        if not sz or not it.get("position"):
            continue
        sb = seen_box(cam, it["position"][:2], sz, it.get("facing") or (0.0, -1.0))
        b = boxes.get(pid)
        rows.append({"name": it.get("name") or pid, "seen": sb, "box": b, "iou": round(iou(sb, b), 3)})
    overlay(sheet, cam, rows, out)
    print(json.dumps({r["name"]: r["iou"] for r in rows if r.get("box")}))


if __name__ == "__main__":
    main()
