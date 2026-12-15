"""Mesh-side gate for a generated spread-pose figure: do the arms come free of the body (no web of cloth between the
sleeve's underside and the garment's side)? A drawing can pass pose_gate.py and its mesh still web.

    python -I mesh_gate.py FIGURE.glb [...] [--min-free 0.70] [--min-gap 0.05] [--elbow 0.68]

The figure's vertices are projected on its front plane (x across, z up, z = 0 at the feet, as a fraction of its
height H) and sliced every 0.4 % of H; in each slice the occupied x cells (0.4 % of H wide) form runs. Per side, a
slice is separated when the outermost run on that side is not the run that holds the body's centre line. Measured:
  free   the highest slice, walking up from the hands, of the unbroken stretch of separated slices (a real armpit,
         with the arm out ~40-45 degrees, is at ~0.73 of the height);
  gap    the air between the body's run and the arm's run at elbow height (--elbow, the spread pose's elbow), / H.
  root   how thick the arm is where it leaves the body: from the armpit up to the arm's own top there (arm_root()).
A side passes when gap >= --min-gap and its armpit is high enough: free >= --min-free, OR the arm's root is no
thicker than ROOT_MAX with the armpit no more than ROOT_UNDER below --min-free. The second is the arm measured
against itself: a share of the whole height falls with whatever stands on the head (a man in a paper crown, his arms
level with 0.28 of air under each, had no figure in thirty drawings for an armpit at 0.668 of a height his crown
made, 12-13), and a web under the arm shows as a thick root whatever the height is.
The figure passes when both sides do and it has both its feet. One JSON line per figure; exit 1 on any fail.
Plain numpy over the vertex list (milliseconds; no meshing).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def load_points(path):
    import trimesh
    m = trimesh.load(path, force="mesh")
    P = np.asarray(m.vertices)
    # glTF is Y-up: front plane x-y -> x, z
    return np.c_[P[:, 0], P[:, 1]]


def runs(occ):
    d = np.diff(np.r_[0, occ.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def pocket(xn, zn, sg, cell):
    """(armpit height fraction, pocket width under it) by columns, or None. xn: x / H about the body's middle."""
    from collections import deque
    nx, nz = int(1.6 / cell), int(1.0 / cell) + 1
    xi = np.clip(((xn + 0.8) / cell).astype(int), 0, nx - 1)
    zi = np.clip((zn / cell).astype(int), 0, nz - 1)
    occ = np.zeros((nz, nx), bool)
    occ[zi, xi] = True
    for _ in range(2):          # close the sampling speckle
        occ = occ | (np.roll(occ, 1, 1) & np.roll(occ, -1, 1)) | (np.roll(occ, 1, 0) & np.roll(occ, -1, 0))
    c0 = int(0.8 / cell)
    # the body's side: its run through the middle where it is narrowest between the waist and the chest (0.50 to
    # 0.65 of the height). At 0.65 alone a child's level arms were in the row: the "body" was the whole span from
    # hand to hand, no column lay between it and the hand, and a mesh with 0.18 of air under each arm had no
    # armpit and was refused (a girl's five rounds of drawings and shapes, 12-08)
    body = []
    for k in range(int(0.50 / cell), int(0.65 / cell) + 1):
        b_ = [r for r in runs(occ[k]) if r[0] <= c0 < r[1]]
        if b_ and (not body or b_[0][1] - b_[0][0] < body[0][1] - body[0][0]):
            body = b_
    if not body:
        return None
    edge = body[0][1] if sg > 0 else body[0][0]
    # the hand's reach on this side (the farthest occupied column above mid-height): the pocket is closed there, so
    # the flood cannot pass round the hand and over the arm
    up = occ[int(0.5 / cell):]
    oc = np.nonzero(up.any(0))[0]
    reach = int(oc.max()) if sg > 0 else int(oc.min())
    seen = np.zeros_like(occ)
    q = deque()
    cols = range(edge + 1, reach) if sg > 0 else range(reach + 1, edge)
    for c in cols:
        if not occ[0, c]:
            seen[0, c] = True
            q.append((0, c))
    lim = int(0.02 / cell)
    while q:
        z, x = q.popleft()
        for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            z2, x2 = z + dz, x + dx
            if 0 <= z2 < nz and 0 <= x2 < nx and not seen[z2, x2] and not occ[z2, x2]:
                if (sg > 0 and (x2 <= edge - lim or x2 >= reach)) or (sg < 0 and (x2 >= edge + lim or x2 <= reach)):
                    continue
                seen[z2, x2] = True
                q.append((z2, x2))
    band = range(edge, min(nx, edge + int(0.12 / cell))) if sg > 0 else range(max(0, edge - int(0.12 / cell)), edge + 1)
    tops = [np.nonzero(seen[:, c])[0] for c in band]
    tops = [t.max() for t in tops if len(t)]
    if not tops:
        return None
    k_ap = max(tops)
    # the pocket's width a little under the armpit (0.04 of the height)
    kw = max(k_ap - int(0.04 / cell), 0)
    w = int(seen[kw].sum()) if False else int(np.sum(seen[kw, edge:edge + int(0.3 / cell)] if sg > 0
                                                       else seen[kw, max(0, edge - int(0.3 / cell)):edge]))
    return float(k_ap * cell), float(w * cell)


ROOT_MAX = 0.16      # / H. Measured on the 112 shaped figures of six stories (12-15): 0.07 to 0.15 on the 29 that
#                      passed and on the 14 taken as near misses; 0.19 and more where an arm was joined to the body
ROOT_UNDER = 0.06    # ... and only this far under --min-free (a cloak parted at the hip is no armpit)


def arm_root(xn, zn, sg, free, cell):
    """The arm's thickness (/ H) where it leaves the body on this side, or None: in the columns 0.02 to 0.06 outside
    the body's side at its narrowest, from the armpit (`free`) up to the top of the unbroken stretch of the figure
    over it. What stands over air above the arm (a hat's brim) is not part of it."""
    if free is None:
        return None
    nx, nz = int(1.6 / cell), int(1.0 / cell) + 1
    xi = np.clip(((xn + 0.8) / cell).astype(int), 0, nx - 1)
    zi = np.clip((zn / cell).astype(int), 0, nz - 1)
    occ = np.zeros((nz, nx), bool)
    occ[zi, xi] = True
    for _ in range(2):
        occ = occ | (np.roll(occ, 1, 1) & np.roll(occ, -1, 1)) | (np.roll(occ, 1, 0) & np.roll(occ, -1, 0))
    c0 = int(0.8 / cell)
    body = []
    for k in range(int(0.50 / cell), int(0.65 / cell) + 1):
        b_ = [r for r in runs(occ[k]) if r[0] <= c0 < r[1]]
        if b_ and (not body or b_[0][1] - b_[0][0] < body[0][1] - body[0][0]):
            body = b_
    if not body:
        return None
    edge = body[0][1] if sg > 0 else body[0][0] - 1
    tops = []
    for d in range(int(0.02 / cell), int(0.06 / cell)):
        c = edge + sg * d
        if not 0 <= c < nx:
            continue
        j = int(free / cell)
        while j < nz - 1 and not occ[j, c] and j < int((free + 0.05) / cell):
            j += 1
        if not occ[j, c]:
            continue
        t, air = j, 0
        while t + 1 < nz and air <= 2:
            t += 1
            air = 0 if occ[t, c] else air + 1
        tops.append((t - air) * cell)
    return float(np.median(tops) - free) if tops else None


FEET_BAND, FEET_MIN = 0.06, 20      # (bl_combo.py's own band for the ankles)


def gate(P2, min_free, min_gap, elbow, cell=0.004):
    x, z = P2[:, 0], P2[:, 1]
    H = z.max() - z.min()
    zn = (z - z.min()) / H
    cx = np.median(x[(zn > 0.45) & (zn < 0.6)])
    xn = (x - cx) / H
    nx = int(1.4 / cell)
    xi = np.clip(((xn + 0.7) / cell).astype(int), 0, nx - 1)
    zs = np.arange(0.40, 0.86, cell)
    occ = np.zeros((len(zs), nx), bool)
    zi = np.clip(((zn - 0.40) / cell).astype(int), -1, len(zs))
    ok = (zi >= 0) & (zi < len(zs))
    occ[zi[ok], xi[ok]] = True
    # close the surface sampling's speckle: a cell with occupied cells on both sides within 1 counts as occupied
    occ = occ | (np.roll(occ, 1, 1) & np.roll(occ, -1, 1))
    occ = occ | (np.roll(occ, 1, 0) & np.roll(occ, -1, 0))
    c0 = int(0.7 / cell)
    out = {"height": round(float(H), 3)}
    allok = True
    for side, sg in (("left_of_picture", -1), ("right_of_picture", 1)):
        sep, gaps = [], []
        for k in range(len(zs)):
            rs = runs(occ[k])
            body = [r for r in rs if r[0] <= c0 < r[1]]
            if not body:
                sep.append(False)
                gaps.append(0.0)
                continue
            b = body[0]
            outer = [r for r in rs if (r[0] >= b[1] if sg > 0 else r[1] <= b[0])]
            if not outer:
                sep.append(False)
                gaps.append(0.0)
                continue
            near = min(outer, key=lambda r: (r[0] - b[1]) if sg > 0 else (b[0] - r[1]))
            g = ((near[0] - b[1]) if sg > 0 else (b[0] - near[1])) * cell
            sep.append(True)
            gaps.append(g)
        sep = np.array(sep) & (np.array(gaps) >= 2 * cell)
        # free: walking down from the shoulders, the first slice from which the arm stays apart from the body for
        # 0.04 of the height below it (a real armpit; a single parted slice in the shoulder does not count)
        win = int(0.04 / cell)
        free = None
        for k in range(len(zs) - 1, win, -1):
            if zs[k] > 0.84:
                continue
            if sep[k - win:k + 1].all():
                free = float(zs[k])
                break
        ke = int(round((elbow - 0.40) / cell))
        gap = float(max(gaps[max(ke - 2, 0):ke + 3])) if 0 <= ke < len(zs) else 0.0
        by = None
        if free is None:
            # arms near horizontal: no slice parts arm from body (the arm joins the shoulder in each slice it is in),
            # so measured by columns as pose_gate.py does: the air pocket under the arm, reached from the floor on this
            # side, its top beside the body is the armpit; its width just under that is the gap
            pk = pocket(xn, zn, sg, cell)
            if pk is not None:
                free, gap = pk
                by = "columns"
        root = arm_root(xn, zn, sg, free, cell)
        thin = root is not None and root <= ROOT_MAX and free >= min_free - ROOT_UNDER
        p = free is not None and (free >= min_free or thin) and gap >= min_gap
        out[side] = {"free": round(free, 3) if free is not None else None, "gap_at_elbow": round(gap, 3), "pass": p}
        if root is not None:
            out[side]["root"] = round(root, 3)
        if by:
            out[side]["by"] = by
        allok &= p
    # both feet: the lowest 6 % of the height holds vertices on each side of the body's middle (12-08: a woman's
    # mesh came with one leg ending at the hem; the fitting, which finds an ankle on each side, stopped on it)
    low = zn < FEET_BAND
    out["feet"] = bool((low & (xn < 0)).sum() >= FEET_MIN and (low & (xn > 0)).sum() >= FEET_MIN)
    out["pass"] = bool(allok and out["feet"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figures", nargs="+")
    ap.add_argument("--min-free", type=float, default=0.70)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--elbow", type=float, default=0.68)
    a = ap.parse_args()
    ok = True
    for f in a.figures:
        r = gate(load_points(f), a.min_free, a.min_gap, a.elbow)
        r["file"] = f
        print(json.dumps(r), flush=True)
        ok &= r["pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
