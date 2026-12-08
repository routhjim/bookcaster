"""Each made thing of a place stood where the place's drawing has it: turned, sized and placed until its model,
seen through the drawing's own camera, lies on the thing's outline in the drawing and on the drawing's own points.
Run at the image station with the depth model's interpreter, after the things are made:

    python tools/assets/img3d/sheet_fit.py DRAWING.png DEPTH.json THINGS.json OUT.json

DEPTH.json is img3d/concept_depth.py's measure of the drawing (its "camera": the frame the room was measured in).
THINGS.json: {"things": {id: {"box": [x0, y0, x1, y1] (0..1 of the drawing), "glb": the made model}}}.

For each thing:
  its outline   the segmenter's (SAM, asked with the thing's box): which of the drawing's pixels are it;
  its points    the depth model's points under that outline, in the room's frame;
  its fit       every turn tried. At each, the model is sized and moved until its outline fills the thing's outline's
                box (made a little taller or lower where its proportions differ, STRETCH at most), then slid along
                its line of sight onto the thing's own points (as much bigger as it is farther, its outline stays);
                the turn kept is the one whose outline overlaps the thing's best, that lies nearest its points and
                looks most like the drawing there.
A model was placed by its box's foot on the floor and its kind's shape before (concept_depth.room_from), and by
rules for what that got wrong; of the quarters' twelve drawn things three were measured, 12-05.

OUT.json: {"things": {id: {"xy", "z" (its bottom above the floor), "yaw_deg", "facing", "size_m" [w, d, h] in its
own frame, "stretch", "iou", "like", "off_m", "glb"}}, "frame": "set"}: the set's frame as DEPTH.json has it (the
room's middle at 0, y toward the back wall, metres at its scale); a model's front is -Y at yaw 0.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concept_depth as CD  # noqa: E402

SAM = "facebook/sam-vit-huge"
EDGE = 0.015        # an outline this near the picture's edge is cut by it
YAWS = 24           # the turns tried all round ...
YAW_FINE = (-10, -5, 5, 10)   # ... and, round the best of them, these (degrees)
STRETCH = 1.25      # a made thing is made at most this much taller or lower than it came, to fill its outline's box
Q = 4               # outlines are compared at 1/Q of the picture's size
FLAT_K = 0.3        # a thing this thin against its other sides is flat ...
FLAT_NEAR_M = 0.5   # ... and, its points this near a wall, lies along that wall (its two faces tried)
FLOOR_M = 0.2       # a thing whose bottom comes out this near the floor stands on it
WALL_M = 0.2        # ... and one this near a wall stands at it
SLIDE = (0.7, 1.4, 29)   # how far along its line of sight a model is slid onto its points (nearer .. farther, steps)
POINTS_MOST = 6000
MODEL_POINTS = 40000
W_LIKE, W_REST, W_STRETCH, W_OFF = 0.3, 0.5, 0.3, 1.5     # what each part of a turn's score weighs (off: per metre)


class View:
    """The drawing's camera and points, in the room's frame (concept_depth: x right, y from the eye, z up)."""

    def __init__(self, image: np.ndarray, pts: np.ndarray, mask: np.ndarray, cam: dict):
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in cam["intr"])
        self.axes = np.array(cam["axes"], dtype=np.float64)
        self.d = float(cam["d"])
        self.eye = np.array([0.0, 0.0, self.d])
        self.h, self.w = mask.shape
        self.img = image.astype(np.float32) / 255
        self.mask = mask
        self.room = CD.to_room(pts.reshape(-1, 3), tuple(self.axes), self.d).reshape(self.h, self.w, 3)

    def to_cam(self, q):
        r, f, u = self.axes
        q = np.asarray(q, dtype=np.float64)
        return q[..., :1] * r + q[..., 1:2] * f + (q[..., 2:3] - self.d) * u

    def project(self, q):
        p = self.to_cam(q)
        return np.stack([self.fx * p[..., 0] / p[..., 2] + self.cx, self.fy * p[..., 1] / p[..., 2] + self.cy,
                         p[..., 2]], -1)

    def ray(self, u, v):
        """A picture point's line of sight in the room's frame, per unit of the camera's depth."""
        c = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        r, f, up = self.axes
        return np.array([c @ r, c @ f, c @ up])


def load_model(glb) -> tuple:
    """A made model's points (Z up, its bottom centre at 0, its longest side 1), their colours, its extents so,
    and its longest side in the file's own metres."""
    import trimesh
    m = trimesh.load(glb, force="mesh")
    v = np.asarray(m.vertices, dtype=np.float64)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)           # glTF Y-up -> Z-up: its front, glTF +Z, is -Y
    lo, hi = v.min(0), v.max(0)
    long_m = float((hi - lo).max())
    try:
        v, col = surface(m)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    except Exception:                                        # (no faces or picture to read: its corners speak)
        try:
            col = np.asarray(m.visual.to_color().vertex_colors)[:, :3].astype(np.float32) / 255
        except Exception:                                    # (no texture at all: its shape alone speaks)
            col = np.full((len(v), 3), 0.5, np.float32)
        if len(v) > MODEL_POINTS:
            idx = np.random.default_rng(3).choice(len(v), MODEL_POINTS, replace=False)
            v, col = v[idx], col[idx]
    v = v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return v / long_m, col, (hi - lo) / long_m, long_m


def surface(m) -> tuple:
    """MODEL_POINTS points spread evenly over a model's faces (the file's own frame) with its picture's colour at
    each. A model's corners are few on its flat faces: seen as corners alone, a mantel clock's dial was a handful of
    points with its back showing through between them, and it looked more like its drawing from behind (0.66
    against 0.53) and was stood face to the wall (12-07)."""
    import trimesh
    p, fi = trimesh.sample.sample_surface(m, MODEL_POINTS, seed=3)
    tri = m.triangles[fi]
    bc = trimesh.triangles.points_to_barycentric(tri, p)
    uv = (np.asarray(m.visual.uv)[m.faces[fi]] * bc[:, :, None]).sum(1)
    tex = np.asarray(m.visual.material.baseColorTexture.convert("RGB"), np.float32) / 255
    th, tw = tex.shape[:2]
    col = tex[np.clip(((1 - uv[:, 1]) * th).astype(int), 0, th - 1), np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1)]
    return np.asarray(p, np.float64), col


def straight(v) -> float:
    """The turn (radians, 0 up to a quarter turn) at which a model's footprint lies square: where the box round it
    on the floor is smallest. A model made from a three-quarter picture often comes turned in its own file: stood
    at the file's own quarter turns, a hearth turned 30 degrees in its file stood 30 degrees off its wall."""
    q = v[:, :2]
    if len(q) > 4000:
        q = q[np.random.default_rng(7).choice(len(q), 4000, replace=False)]
    best, at = None, 0.0
    for d in range(0, 90, 2):
        t = turned(np.c_[q, np.zeros(len(q))], math.radians(d))
        area = float(np.ptp(t[:, 0]) * np.ptp(t[:, 1]))
        if best is None or area < best * 0.97:      # (a box as small at a later turn does not win: 0 where square)
            best, at = (area if best is None else min(best, area)), math.radians(d)
    return at


def turned(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]], 1)


def splat(V: View, q, col, res=160):
    """A placed model (its points q, room frame) through the drawing's camera: its outline and colours over its
    own bounding box, that box in the picture (0..1), its near surface's depth, and the points the eye sees."""
    p = V.project(q)
    ok = p[:, 2] > 0.05
    if ok.sum() < 50:
        return None
    idx = np.nonzero(ok)[0]
    p, cl = p[ok], col[ok]
    u0, u1, v0, v1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
    k = (res - 1) / max(u1 - u0, (v1 - v0) * V.h / V.w, 1e-6)
    xi = np.clip(((p[:, 0] - u0) * k).astype(int), 0, res - 1)
    yi = np.clip(((p[:, 1] - v0) * k * V.h / V.w).astype(int), 0, res - 1)
    order = np.argsort(-p[:, 2])                              # far first: the near ones written last
    m, rgb = np.zeros((res, res), bool), np.zeros((res, res, 3), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            yy, xx = np.clip(yi[order] + dy, 0, res - 1), np.clip(xi[order] + dx, 0, res - 1)
            m[yy, xx] = True
            rgb[yy, xx] = cl[order]
    seen = np.full((res, res), -1, np.int64)
    seen[yi[order], xi[order]] = idx[order]                   # (each cell's nearest point: what the eye sees)
    return m, rgb, (float(u0), float(v0), float(u1), float(v1)), float(np.percentile(p[:, 2], 25)), q[seen[seen >= 0]]


def alike(V: View, m, rgb, box) -> float:
    """How like the drawing a model looks where it lies in it: its brightness against the drawing's over its own
    outline, correlated (-1..1; the drawing's light and shade apart)."""
    u0, v0, u1, v1 = box
    res = m.shape[0]
    k = (res - 1) / max(u1 - u0, (v1 - v0) * V.h / V.w, 1e-6)
    yy, xx = np.nonzero(m)
    px, py = ((u0 + xx / k) * V.w).astype(int), ((v0 + yy / (k * V.h / V.w)) * V.h).astype(int)
    ok = (px >= 0) & (px < V.w) & (py >= 0) & (py < V.h)
    if ok.sum() < 30:
        return 0.0
    a, d = rgb[yy[ok], xx[ok]].mean(-1), V.img[py[ok], px[ok]].mean(-1)
    a, d = a - a.mean(), d - d.mean()
    den = float(np.sqrt((a * a).sum() * (d * d).sum()))
    return float((a * d).sum() / den) if den > 1e-9 else 0.0


def outline_iou(V: View, q, small) -> float:
    """A placed model's outline in the picture against the thing's own outline there (both at 1/Q)."""
    p = V.project(q)
    ok = p[:, 2] > 0.05
    h, w = small.shape
    xi, yi = (p[ok, 0] * w).astype(int), (p[ok, 1] * h).astype(int)
    k = (xi >= 0) & (xi < w - 1) & (yi >= 0) & (yi < h - 1)
    m = np.zeros((h, w), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            m[yi[k] + dy, xi[k] + dx] = True
    return float((m & small).sum() / max(1, (m | small).sum()))


HIDE_Q = 8          # who hides whom is told at 1/HIDE_Q of the picture's size
HIDE_NEAR = 0.1     # nearer than the drawing's own surface by this share of its distance (and 0.1 m): in front of it
HIDES_MOST = 0.5    # a placed model hiding this share of another thing's outline is in the way and is left out
W_HIDE = 1.0        # what a turn's hiding of other things weighs in its score (the share of its outline that does)


def zmap(V: View, q, shape) -> np.ndarray:
    """A placed model's nearest depth from the eye in each cell of a small picture (inf where it is not)."""
    p = V.project(q)
    ok = p[:, 2] > 0.05
    h, w = shape
    xi, yi, z = (p[ok, 0] * w).astype(int), (p[ok, 1] * h).astype(int), p[ok, 2]
    k = (xi >= 0) & (xi < w - 1) & (yi >= 0) & (yi < h - 1)
    out = np.full(h * w, np.inf)
    for dy in (0, 1):
        for dx in (0, 1):
            np.minimum.at(out, (yi[k] + dy) * w + xi[k] + dx, z[k])
    return out.reshape(h, w)


def hidden(zm: np.ndarray, zdraw: np.ndarray, others: np.ndarray) -> np.ndarray:
    """The cells where a placed model (its zmap) stands in front of another thing the drawing shows there: nearer
    the eye than the drawing's own surface, inside another thing's outline (others: each cell's thing, -1 none)."""
    return (others >= 0) & (zm < zdraw * (1 - HIDE_NEAR) - 0.1)


def apart(vis, tree, pts) -> float:
    """How far a model's seen surface lies from the thing's own points, and they from it (m, each capped)."""
    from scipy.spatial import cKDTree
    a = np.minimum(tree.query(vis)[0], 0.5).mean()
    c = np.minimum(cKDTree(vis).query(pts)[0], 0.5).mean()
    return float(a + 0.5 * c)


ON_WALL_K = 0.04    # a thing lying on a wall is at least this deep against its span along it


AGAINST = {"north": "back", "west": "left", "east": "right"}   # the measure's walls, by the fit's names
# Off (12-06, the same day): a room is built square to the eye whatever its drawing's turn, and a forge drawn 13
# degrees into its corner had its hearth and bench stood square to walls that are not the drawing's; turned freely,
# they had stood as drawn (hearth 30 degrees, bench 55). A study's armchair, drawn across its corner, stood flat to
# the wall. To come back when a room is built at its drawing's own turn.
SQUARE_TO_WALL = False


# A thing lying along a wall has its back to that wall and its front to the room: the turn that stands a model's
# front (its file's -y) away from each wall. Tried all four ways round, a study's cabinet, a thin slice of it at the
# picture's edge, filled that slice best squashed to under half its width and facing the eye: its shelves faced
# along the wall it stood on, and it stood out over the armchair beside it (the user, 12-07). An outline cannot
# tell a thing's front from its back, and its looks seldom can; a wall can.
INTO_ROOM = {"back": 0.0, "left": math.pi / 2, "right": 3 * math.pi / 2}


def yaws_for(ext, pts, walls: dict, against: str | None = None) -> tuple:
    """(the turns tried, the wall a flat thing lies along or None, how deep a thing on a wall may be against its
    span along it or None): all round; a flat thing at a wall, its two faces along that wall. A thing whose seen
    face lies flat along a wall is on that wall whatever its model came out as, and is as deep as its face stands
    off the wall: the four turns square to the wall, pressed that thin (a hangar's window in its back wall was
    made a solid as deep as it was wide and stood 12 m into the room, 12-05)."""
    c = np.median(pts, 0)
    gaps = {"back": walls["back"] - c[1], "left": c[0] - walls["left"], "right": walls["right"] - c[0]}
    w, g = min(gaps.items(), key=lambda t: t[1])
    near = [k for k, v in gaps.items() if v < FLAT_NEAR_M]
    if len(near) > 1:
        # in a corner two walls are near: the thing is on the one its seen face lies along, the one its points
        # stand least off. By the nearer alone, a locker's door in a back wall beside the corner was laid along the
        # side wall, 1.6 m of it into the room across the cot that stands there (12-08)
        lo_, hi_ = np.percentile(pts, [5, 95], axis=0)
        w = min(near, key=lambda k: float(hi_[1] - lo_[1]) if k == "back" else float(hi_[0] - lo_[0]))
        g = gaps[w]
    thin = int(np.argmin(ext[:2]))
    if ext[thin] < FLAT_K * max(ext[1 - thin], ext[2]) and g < FLAT_NEAR_M:
        if thin == 1:                             # (thin from its front to its back: its front is known)
            return [INTO_ROOM[w], (INTO_ROOM[w] + math.pi) % (2 * math.pi)], w, None
        base = (0.0 if w == "back" else math.pi / 2) + math.pi / 2
        return [base % (2 * math.pi), (base + math.pi) % (2 * math.pi)], w, None
    n = 1 if w == "back" else 0                   # (the wall's normal: the room's y for its back, x for a side)
    lo, hi = np.percentile(pts, [5, 95], axis=0)
    span = float(max(hi[1 - n] - lo[1 - n], hi[2] - lo[2]))
    if g < FLAT_NEAR_M and span > 0 and hi[n] - lo[n] < FLAT_K * span:
        deep = max(max(g, 0.0) + 0.5 * float(hi[n] - lo[n]), ON_WALL_K * span) / span
        return [(INTO_ROOM[w] + math.pi / 2 * i) % (2 * math.pi) for i in range(4)], w, deep
    if against and SQUARE_TO_WALL:
        # a thing the room's measure has against a wall stands square to that wall, its back, front or a side to
        # it: turned to fill an outline half hidden by another thing, a forge's bench stood at 55 degrees to its
        # back wall and so a metre out from it, beside the hearth it is drawn behind (the user, 12-06)
        return [math.pi / 2 * i for i in range(4)], None, None
    return [2 * math.pi * i / YAWS for i in range(YAWS)], None, None


def pressed(ext, yaw: float, wall: str, deep: float) -> np.ndarray:
    """A model's own axes scaled so that, turned by yaw, it is no deeper off *wall* than deep times its larger
    side along it."""
    a = 1 if abs(math.cos(yaw)) > 0.7 else 0      # (its own axis that points off the wall, at this turn)
    if wall != "back":
        a = 1 - a
    k = np.ones(3)
    k[a] = min(1.0, deep * max(ext[1 - a], ext[2]) / max(ext[a], 1e-6))
    return k


FLIP_IOU = 0.08     # a thing turned end for end fills its outline nearly as well (within this) ...
FLIP_LIKE = 0.1     # ... and is taken that way round when it looks this much more like the drawing


def front_back(best: dict, tried: list) -> dict:
    """The best turn, or the same turned end for end where that fills the outline nearly as well and looks more
    like the drawing: an outline is much the same from either end, and a hangar's ship stood tail first, its
    looks against the drawing's (-0.05) outweighed by a little more outline (the user, 12-06)."""
    def gap(a, b):
        return abs((a - b + math.pi) % (2 * math.pi) - math.pi)
    opp = [r for r in tried if gap(r["yaw"], best["yaw"] + math.pi) < math.radians(8)]
    if not opp:
        return best
    o = max(opp, key=lambda r: r["like"])
    return o if o["iou"] >= best["iou"] - FLIP_IOU and o["like"] >= best["like"] + FLIP_LIKE else best


def fit(V: View, mk: np.ndarray, glb, walls: dict, zdraw=None, others=None, against: str | None = None) -> dict | None:
    """One thing's model stood on its outline mk in the drawing (the module's words), in the room's frame:
    {"pos" (its bottom centre), "yaw", "size" [w, d, h], "stretch", "iou", "like", "off_m", "flat_at", "pts"
    (its points, placed)}. zdraw, others (hidden()): the drawing's own depth and the other things' outlines, small;
    a turn that stands the model in front of other things the drawing shows whole loses by the share that does."""
    from scipy.spatial import cKDTree
    v, col, ext, _ = load_model(glb)
    ys, xs = np.nonzero(mk)
    if len(ys) < 40:
        return None
    b = [xs.min() / V.w, ys.min() / V.h, (xs.max() + 1) / V.w, (ys.max() + 1) / V.h]
    small = mk[::Q, ::Q]
    pts = V.room[mk & V.mask]
    pts = pts[np.isfinite(pts).all(1)].astype(np.float64)
    if len(pts) < 40:
        return None
    if len(pts) > POINTS_MOST:
        pts = pts[np.random.default_rng(5).choice(len(pts), POINTS_MOST, replace=False)]
    tree = cKDTree(pts)
    zc_own = float(np.median(V.to_cam(pts)[:, 2]))
    yaws, flat_at, deep = yaws_for(ext, pts, walls, against)
    square = SQUARE_TO_WALL and bool(against) and len(yaws) == 4 and not flat_at and not deep
    if square:                                    # (square as its own footprint lies, not as its file's axes do)
        a0 = straight(v)
        yaws = [(a0 + math.pi / 2 * i) % (2 * math.pi) for i in range(4)]
    vm = v                                        # (the model as it came: each turn presses its own)
    cut = {"l": b[0] < EDGE, "t": b[1] < EDGE, "r": b[2] > 1 - EDGE, "b": b[3] > 1 - EDGE}
    bw, bh = b[2] - b[0], b[3] - b[1]
    best = None
    tried = []

    def one(yaw):
        nonlocal best
        s, zs, rest = 1.0, 1.0, 0.0
        press = pressed(ext, yaw, flat_at, deep) if deep else np.ones(3)
        v = vm * press
        pos = V.eye + V.ray((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) * (zc_own + 0.3) - np.array([0, 0, 0.5 * ext[2]])
        for _ in range(8):
            got = splat(V, turned(v * np.array([1.0, 1.0, zs]), yaw) * s + pos, col)
            if got is None:
                return
            _, _, (u0, v0, u1, v1), near, _ = got
            kw, kh = bw / max(u1 - u0, 1e-6), bh / max(v1 - v0, 1e-6)
            if cut["l"] or cut["r"]:
                k = kh if not (cut["t"] or cut["b"]) else max(kw, kh)
            elif cut["t"] or cut["b"]:
                k = kw
                if cut["t"] and not cut["b"] and kh > kw:
                    # (a thing the picture's top cuts reaches the picture's top: sized by its width alone, a study's
                    # curtains, their models flared wider than they hang, stood 1.7 and 1.9 m tall under a 2.5 m
                    # ceiling, their tops in plain view where the drawing has them run out of it (the user, 12-07).
                    # Made taller as far as a made thing may be, then larger)
                    zs2 = float(np.clip(zs * kh / kw, 1.0, STRETCH))
                    k, zs = kw * (zs * kh / kw) / zs2, zs2
            else:
                # (a made thing's proportions are near the drawn one's, not the same: made a little taller or lower
                # it fills its box both ways; what is left over tells against this turn)
                zs2 = float(np.clip(zs * kh / kw, 1 / STRETCH, STRETCH))
                rest = abs(math.log((zs * kh / kw) / zs2))
                zs, k = zs2, kw
            s *= k
            # its near surface at its own points' distance, its outline over its box (a side the picture cuts: the
            # other side's edge is the one matched)
            zmid = float(V.to_cam(pos[None])[0, 2]) + (zc_own - near) * 0.7
            du = ((b[0] + b[2]) / 2 - (u0 + u1) / 2) if not (cut["l"] or cut["r"]) else \
                ((b[2] - u1) if cut["l"] else (b[0] - u0))
            dv = ((b[1] + b[3]) / 2 - (v0 + v1) / 2) if not (cut["t"] or cut["b"]) else \
                ((b[3] - v1) if cut["t"] else (b[1] - v0))
            pc = V.project(pos[None])[0]
            pos = V.eye + V.ray(pc[0] + du, pc[1] + dv) * zmid
        vz = turned(v * np.array([1.0, 1.0, zs]), yaw)
        got = splat(V, vz * s + pos, col)
        if got is None:
            return
        m, rgb, box, _, vis = got
        # how far it stands: its outline is the same at any distance when it is as much bigger as it is farther, so
        # that is settled by the thing's own points, the model slid along its line of sight onto them
        ks = np.linspace(*SLIDE)
        costs = [apart(V.eye + k * (vis - V.eye), tree, pts) for k in ks]
        k = float(ks[int(np.argmin(costs))])
        pos, s, off = V.eye + k * (pos - V.eye), s * k, min(costs)
        like = alike(V, m, rgb, box)
        iou = outline_iou(V, vz * s + pos, small)
        hide = 0.0
        if others is not None:
            zm = zmap(V, vz * s + pos, others.shape)
            hide = float(hidden(zm, zdraw, others).sum() / max(1, np.isfinite(zm).sum()))
        score = iou + W_LIKE * like - W_REST * rest - W_STRETCH * abs(math.log(zs)) - W_OFF * off - W_HIDE * hide
        rec = {"score": float(score), "iou": round(float(iou), 3), "like": round(like, 3),
               "off_m": round(off, 3), "stretch": round(zs, 3), "yaw": yaw, "s": float(s), "pos": pos.copy(),
               "press": press, "zs": zs}
        tried.append(rec)
        if best is None or score > best["score"]:
            best = rec

    # (a thing along a wall, its front known: the turn that faces the room, INTO_ROOM, comes first and is the one
    # taken; the others only where that one cannot be stood in the picture at all)
    faced = bool(flat_at) and abs(yaws[0] - INTO_ROOM[flat_at]) < 1e-6
    for yaw in yaws:
        one(yaw)
        if faced and best is not None:
            break
    if best is None:
        return None
    if not flat_at and not square:                # (the best turn, then a little either side of it)
        y0 = best["yaw"]
        for dd in YAW_FINE:
            one((y0 + math.radians(dd)) % (2 * math.pi))
    best = dict(front_back(best, tried))
    pos, yaw = best["pos"], best["yaw"]
    size = ext * best["press"] * best["s"] * np.array([1.0, 1.0, best["stretch"]])
    hx = (abs(math.cos(yaw)) * size[0] + abs(math.sin(yaw)) * size[1]) / 2     # (its footprint's reach, turned)
    hy = (abs(math.sin(yaw)) * size[0] + abs(math.cos(yaw)) * size[1]) / 2
    if square:                                    # (its own points' reach: a model turned in its file is smaller
        tv = turned(vm, yaw) * best["s"]          # than its file's box turned)
        hx, hy = float(np.ptp(tv[:, 0])) / 2, float(np.ptp(tv[:, 1])) / 2
    if abs(pos[2]) < FLOOR_M:
        pos[2] = 0.0
    gaps = {"back": walls["back"] - (pos[1] + hy), "left": (pos[0] - hx) - walls["left"],
            "right": walls["right"] - (pos[0] + hx)}
    w, g = min(gaps.items(), key=lambda t: t[1])
    if square:                                    # (against the wall the room's measure has it at)
        w, g = against, 0.0
    at = None
    if g < WALL_M:                                # at a wall: its back set against it
        at = w
        if w == "back":
            pos[1] = walls["back"] - hy
        elif w == "left":
            pos[0] = walls["left"] + hx
        else:
            pos[0] = walls["right"] - hx
    # (its points where it stands, after any wall or floor it was set against: who hides whom is told from them)
    placed = turned(vm * best.pop("press") * np.array([1.0, 1.0, best.pop("zs")]), yaw) * best["s"] + pos
    return dict(best, pos=pos, size=size, flat_at=flat_at, at_wall=at, pts=placed)


def outlines(image: np.ndarray, boxes: dict, device: str) -> dict:
    """{id: the thing's own outline in the drawing} (SAM, each asked with its box)."""
    import torch
    from transformers import SamModel, SamProcessor
    from PIL import Image
    if not boxes:
        return {}
    h, w = image.shape[:2]
    proc = SamProcessor.from_pretrained(SAM)
    model = SamModel.from_pretrained(SAM).to(device).eval()
    ids = list(boxes)
    bx = [[boxes[i][0] * w, boxes[i][1] * h, boxes[i][2] * w, boxes[i][3] * h] for i in ids]
    inp = proc(Image.fromarray(image), input_boxes=[bx], return_tensors="pt").to(device)
    with torch.no_grad():
        o = model(**inp, multimask_output=False)
    masks = proc.image_processor.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(),
                                                    inp["reshaped_input_sizes"].cpu())[0]
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {i: masks[k, 0].numpy().astype(bool) for k, i in enumerate(ids)}


def in_the_way(placed: dict, zdraw: np.ndarray, label: np.ndarray, order: list) -> dict:
    """{thing: {the thing it hides: the share of that thing's outline it hides}} for each placed model (its zmap)
    that hides HIDES_MOST of another's outline; label: each cell's thing as its place in order, -1 none."""
    out = {}
    for k, zm in placed.items():
        me = order.index(k)
        hid = hidden(zm, zdraw, np.where(label == me, -1, label))
        got = {}
        for i in np.unique(label[hid]):
            share = float((hid & (label == i)).sum() / max(1, (label == i).sum()))
            if share >= HIDES_MOST:
                got[order[int(i)]] = round(share, 2)
        if got:
            out[k] = got
    return out


def walls_of(depth: dict) -> dict:
    """The room's walls in the room's own frame, from its measure in the set's (concept_depth: the set's frame is
    the room's, moved to the room's middle and scaled)."""
    cam = depth["camera"]
    W, D = float(depth["room_m"][0]), float(depth["room_m"][1])
    k = float(cam["scale"])
    return {"left": cam["cx"] - W / 2 / k, "right": cam["cx"] + W / 2 / k, "back": cam["cy"] + D / 2 / k}


def to_set(r: dict, cam: dict) -> dict:
    """A fit in the set's frame (the room's, moved to the room's middle and scaled)."""
    k = float(cam["scale"])
    pos, yaw = r["pos"], r["yaw"]
    return {"xy": [round(float((pos[0] - cam["cx"]) * k), 3), round(float((pos[1] - cam["cy"]) * k), 3)],
            "z": round(float(pos[2] * k), 3), "yaw_deg": round(math.degrees(yaw), 1),
            "facing": [round(math.sin(yaw), 4), round(-math.cos(yaw), 4)],      # (its front, -Y, turned by yaw)
            "size_m": [round(float(e * k), 3) for e in r["size"]], "stretch": r["stretch"],
            "iou": r["iou"], "like": r["like"], "off_m": r["off_m"],
            **({"at_wall": r["at_wall"]} if r.get("at_wall") else {}), **({"flat": True} if r.get("flat_at") else {})}


SIT_M = 0.2         # a thing whose bottom comes out this near another's top, over it, stands on that top


def sit(out: dict) -> dict:
    """Fitted things (to_set) that stand on other fitted things set on their tops: a thing off the floor whose
    middle lies over another's footprint, its bottom within SIT_M of that one's top. Each is fitted by itself, and
    the study's lamp stood 10 cm over its desk's top, in the air (12-06). -> {thing: what it stands on}."""
    on = {}
    for k, t in out.items():
        if t["z"] < FLOOR_M or t.get("at_wall") or t.get("flat"):
            continue
        best = None
        for j, u in out.items():
            if j == k or u["size_m"][0] * u["size_m"][1] <= t["size_m"][0] * t["size_m"][1]:
                continue
            top = u["z"] + u["size_m"][2]
            a = math.radians(u["yaw_deg"])
            dx, dy = t["xy"][0] - u["xy"][0], t["xy"][1] - u["xy"][1]
            lx, ly = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
            if abs(lx) <= u["size_m"][0] / 2 and abs(ly) <= u["size_m"][1] / 2 and abs(t["z"] - top) <= SIT_M \
                    and (best is None or abs(t["z"] - top) < abs(t["z"] - best[1])):
                best = (j, top)
        if best:
            t["z"] = round(best[1], 3)
            on[k] = best[0]
    return on


def outlines_out(img_p: Path, boxes_p: Path, out_p: Path) -> int:
    """sheet_fit.py --outlines DRAWING.png BOXES.json OUT.npz: each boxed thing's own outline in the drawing
    (BOXES.json: {"spec": {id: {"box"}}}, scenes/concept.py sheet_props), packed, for the cuts: a thing's cut is
    covered where the other things' outlines lie, not where their boxes do (scenes/concept.py recut)."""
    from PIL import Image
    import torch
    spec = json.loads(boxes_p.read_text()).get("spec") or {}
    boxes = {k: t["box"] for k, t in spec.items() if isinstance(t, dict) and t.get("box")}
    image = np.asarray(Image.open(img_p).convert("RGB"))
    mks = outlines(image, boxes, "cuda" if torch.cuda.is_available() else "cpu")
    np.savez_compressed(out_p, shape=np.array(image.shape[:2]), ids=np.array(list(mks)),
                        **{f"m_{i}": np.packbits(m) for i, m in enumerate(mks.values())})
    print(json.dumps({"outlines": len(mks)}))
    return 0


def main():
    from PIL import Image
    if sys.argv[1] == "--outlines":
        return outlines_out(*(Path(a) for a in sys.argv[2:5]))
    img_p, dep_p, th_p, out_p = (Path(a) for a in sys.argv[1:5])
    depth = json.loads(dep_p.read_text())
    things = json.loads(th_p.read_text()).get("things") or {}
    things = {k: t for k, t in things.items() if t.get("box") and t.get("glb") and Path(t["glb"]).exists()}
    if not depth.get("camera") or not things:
        out_p.write_text(json.dumps({"things": {}, "frame": "set"}))
        print(json.dumps({"fitted": 0, "why": "no camera in the measure" if not depth.get("camera") else "nothing to fit"}))
        return
    image = np.asarray(Image.open(img_p).convert("RGB"))
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pts, mask = CD.infer(image, dev)
    V = View(image, pts, mask, depth["camera"])
    mks = outlines(image, {k: t["box"] for k, t in things.items()}, dev)
    walls = walls_of(depth)
    out = {}
    # the drawing's own depth and each cell's thing, small: a model is not stood in front of what the drawing shows
    hq = (max(8, V.h // HIDE_Q), max(8, V.w // HIDE_Q))
    yy, xx = (np.arange(hq[0]) * V.h // hq[0])[:, None], (np.arange(hq[1]) * V.w // hq[1])[None, :]
    zdraw = np.where(V.mask[yy, xx], V.to_cam(V.room[yy, xx])[..., 2], np.inf)
    zdraw = np.where(np.isfinite(zdraw), zdraw, np.inf)
    order = sorted(things, key=lambda k: -int(mks[k].sum()))           # (a small thing's cells over a big one's)
    label = np.full(hq, -1, np.int64)
    for i, k in enumerate(order):
        label[mks[k][yy, xx]] = i
    placed = {}
    for i, k in enumerate(order):
        t = things[k]
        try:
            ag = AGAINST.get(((depth.get("things") or {}).get(f"spec:{k}") or {}).get("against"))
            r = fit(V, mks[k], t["glb"], walls, zdraw, np.where(label == i, -1, label), ag)
        except Exception as e:                      # (one thing that cannot be fitted stops no other)
            print(f"{k}: not fitted: {type(e).__name__}: {e}", file=sys.stderr)
            r = None
        if r:
            placed[k] = zmap(V, r.pop("pts"), hq)
            out[k] = dict(to_set(r, depth["camera"]), glb=str(t["glb"]), **({"asset": t["asset"]} if t.get("asset") else {}))
            print(f"{k}: yaw {out[k]['yaw_deg']:.0f}, size {out[k]['size_m']}, at {out[k]['xy']} z {out[k]['z']}, "
                  f"outline {r['iou']}, off {r['off_m']} m", file=sys.stderr)
    # a placed model that hides most of another thing the drawing shows is in the way (a wrong model, or a fit
    # that found no place for it): left out, and said (a hangar's window, made a 12 m solid, stood in front of its
    # ship and its crates and nothing told of it, 12-05)
    way = in_the_way(placed, zdraw, label, order)
    for k, hid in way.items():
        print(f"{k}: in the way of {', '.join(f'{a} ({s_:.0%})' for a, s_ in hid.items())}: left out", file=sys.stderr)
        out.pop(k, None)
    for k, j in sit(out).items():
        print(f"{k}: stands on {j}, set on its top", file=sys.stderr)
    out_p.write_text(json.dumps({"things": out, "frame": "set", "in_the_way": way}, indent=1))
    print(json.dumps({"fitted": len(out), "of": len(things), "in_the_way": sorted(way)}))


if __name__ == "__main__":
    main()
