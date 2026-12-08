"""A bed's lie box from its own mesh: where a lying person goes (numpy; reads the library asset's exported glTF).

    python tools/assets/characters/liebox.py <library>/prop/<id> [...] [--write]

The top surface is read on a 2 cm grid in plan as the highest vertex in each cell. The lying surface is the mode of
the heights over the bed's middle (the counterpane or sheet on the mattress); the lie box is the connected run of
cells within LIE_TOL of it around the middle (posts, rails and the head- and footboards stand above it and bound it).
The head end is the end whose board stands higher; the pillow is the cells near the head end standing PILLOW_MIN
above the surface. In the asset's frame (metres; x across, y along, front -Y, z up), one entry of the prop record's
"supports" list (format agreed with the scene side, 11-12):
  {"posture": "lying", "name": "mattress", "box": {"top_z_m", "x_m": [x0, x1], "y_m": [y0, y1]},
   "head": "+y" | "-y" | "+x" | "-x", "pillow_z_m": top of the pillow or null, "pillow_y_m": [y0, y1] or null,
   "cover_z_m": top of the bed's own cover over the mattress (the surface read here; the mattress under it is not
   seen from above) or null, "front_asset": [x, y], "source": "characters/liebox.py from the exported mesh"}
--write adds or replaces that entry in the asset's library record. Plain geometry over the vertex positions.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

CELL = 0.02
LIE_V = 5                 # the measure's version, kept with the box: a box of an older one is measured again
LIE_TOL = 0.05           # cells within this of the lying surface belong to it (a counterpane's creases)
PILLOW_MIN = 0.04        # a pillow stands at least this above the surface


def glb_points(path: Path, ups: bool = False):
    """The mesh's points in the asset's frame; with ups, also how far up the face each lies on looks (-1..1; a
    corner: the mean of its faces; 0 where the file has no faces)."""
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    blen = struct.unpack_from("<I", b, off)[0]
    bin_ = b[off + 8: off + 8 + blen]
    pts, nz = [], []
    for node in j["nodes"]:
        if "mesh" not in node:
            continue
        if any(k in node for k in ("matrix", "rotation", "scale")):
            raise SystemExit(f"{path}: node transforms are not handled here")
        t = np.array(node.get("translation", [0, 0, 0]), np.float32)
        for p in j["meshes"][node["mesh"]]["primitives"]:
            a = j["accessors"][p["attributes"]["POSITION"]]
            bv = j["bufferViews"][a["bufferView"]]
            o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            stride = bv.get("byteStride", 12)
            raw = np.frombuffer(bin_, np.uint8, a["count"] * stride, o).reshape(a["count"], stride)
            vp = raw[:, :12].copy().view(np.float32).reshape(-1, 3) + t
            pts.append(vp)
            vn = np.zeros(len(vp), np.float32)
            nz.append(vn)
            # a flat face is its three corners and nothing between: points are added across every face wider than
            # a cell (a made bed's mattress top was two big triangles, its slats underneath a thousand small ones,
            # and the lying surface was read off the slats)
            if "indices" in p:
                ia = j["accessors"][p["indices"]]
                ib = j["bufferViews"][ia["bufferView"]]
                dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[ia["componentType"]]
                io = ib.get("byteOffset", 0) + ia.get("byteOffset", 0)
                idx = np.frombuffer(bin_, dt, ia["count"], io).astype(np.int64).reshape(-1, 3)
                A_, B_, C_ = vp[idx[:, 0]], vp[idx[:, 1]], vp[idx[:, 2]]
                fn = np.cross(B_ - A_, C_ - A_)
                fy = (fn[:, 1] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)).astype(np.float32)   # (glTF y is up)
                cnt = np.zeros(len(vp), np.float32)
                for c_ in range(3):
                    np.add.at(vn, idx[:, c_], fy)
                    np.add.at(cnt, idx[:, c_], 1.0)
                vn /= np.maximum(cnt, 1.0)
                edge = np.maximum.reduce([np.linalg.norm(B_ - A_, axis=1), np.linalg.norm(C_ - B_, axis=1),
                                          np.linalg.norm(A_ - C_, axis=1)])
                for n_ in range(2, 41):
                    m_ = (np.ceil(edge / CELL) == n_) if n_ < 40 else (np.ceil(edge / CELL) >= 40)
                    if not m_.any():
                        continue
                    uu, vv = np.meshgrid(np.arange(n_ + 1) / n_, np.arange(n_ + 1) / n_)
                    k_ = (uu + vv) <= 1.0
                    uu, vv = uu[k_], vv[k_]
                    pts.append((A_[m_][:, None, :] * (1 - uu - vv)[None, :, None] + B_[m_][:, None, :] * uu[None, :, None]
                                + C_[m_][:, None, :] * vv[None, :, None]).reshape(-1, 3).astype(np.float32))
                    nz.append(np.repeat(fy[m_], len(uu)))
    g = np.concatenate(pts)
    P = np.stack([g[:, 0], -g[:, 2], g[:, 1]], 1)           # glTF y-up -> asset x, y, z (front -y)
    return (P, np.concatenate(nz)) if ups else P


# two lying surfaces one above the other stand at least this far apart: room to lie in. (At 0.35 a bed's own
# mattress, its top 0.38 m over its base, was a tier above a lower one: the bedroom's bed, with its bedding drawn
# thick, was refused as a bunk in every try and built from blocks, 12-08. Of the library's beds the two levels of
# an ordinary one are at most 0.34 m apart, a bunk's at least 0.54.)
TIER_GAP_M = 0.45


def tiers(P: np.ndarray) -> list:
    """The heights of the bed's lying surfaces, lowest first: the levels at which the middle of its footprint holds
    most of its vertices (a mattress top is a broad level sheet of them; one for a bed, two for a bunk)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    mx, my = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    mid = (np.abs(x - mx) < (x.max() - x.min()) * 0.3) & (np.abs(y - my) < (y.max() - y.min()) * 0.3)
    zs = z[mid]
    if len(zs) < 50:
        return []
    hist, edges = np.histogram(zs, bins=np.arange(zs.min(), zs.max() + 0.04, 0.02))
    out = []
    for i in np.argsort(hist)[::-1]:
        if hist[i] < 0.3 * hist.max():
            break
        zc = float(edges[i] + 0.01)
        # (a level under a sixth of the bed's height is what is stored beneath it, not somewhere to lie: a bunk's
        # drawers were taken for its lower tier)
        if zc - z.min() >= (z.max() - z.min()) / 6 and all(abs(zc - t) >= TIER_GAP_M for t in out):
            out.append(zc)
    return sorted(out)


CANOPY_GAP_M = 0.2        # an empty band of heights this deep over the bed's middle: what is above it is a canopy
CANOPY_UNDER = 0.5        # ... when at least this share of the middle's vertices lies under it
CANOPY_LOOKS_DOWN = 0.05  # ... and what stands just over the band looks down on it, by this share of its points
CANOPY_OVER_M = 0.1       # ... (the points within this of the band's top)


def under_canopy(P: np.ndarray, up: np.ndarray | None = None) -> float | None:
    """The height of the empty band's bottom over the middle of the bed's footprint, when a roof or canopy stands
    over its lying surface with nothing between (a manger with a little pitched roof on four posts: its lie box was
    read off the roof, and the baby was laid on top of it, 12-02); else None. up: how far up each point's face looks
    (glb_points): a canopy has an underside that looks down on the bed. A thick mattress is a solid: its top and
    the board it lies on, with the same empty band between them and nothing in it that looks down (a low platform
    bed was read as a canopy 0.3 m over a lower tier, its people laid on the board inside the mattress, and it
    was made again twice the size, 3 by 4.7 m in a small cabin, 12-07; of 17 library beds read as canopied, 4
    had an underside over the band, each a real bunk)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    mx, my = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    mid = (np.abs(x - mx) < (x.max() - x.min()) * 0.3) & (np.abs(y - my) < (y.max() - y.min()) * 0.3)
    zs = np.sort(z[mid])
    if len(zs) < 50:
        return None
    gaps = np.diff(zs)
    i = int(np.argmax(gaps))
    if gaps[i] < CANOPY_GAP_M or (i + 1) / len(zs) < CANOPY_UNDER:
        return None
    if up is not None:
        over = mid & (z >= zs[i + 1] - 1e-6) & (z < zs[i + 1] + CANOPY_OVER_M)
        if float((up[over] < -0.3).mean()) < CANOPY_LOOKS_DOWN:
            return None
    return float(zs[i])


MIN_LIE_W = 0.25          # a lying surface narrower than this is a rail or a board's edge, not a bed
DENSE_TOL = 0.08          # ... the bed is then read under the level where the middle holds most of its vertices


def dense_level(P: np.ndarray) -> float | None:
    """The height at which the middle of the footprint holds most of its vertices (the hay or the mattress)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    mx, my = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    mid = (np.abs(x - mx) < (x.max() - x.min()) * 0.3) & (np.abs(y - my) < (y.max() - y.min()) * 0.3)
    zs = z[mid]
    if len(zs) < 50:
        return None
    hist, edges = np.histogram(zs, bins=np.arange(zs.min(), zs.max() + 0.04, 0.02))
    return float(edges[int(np.argmax(hist))] + 0.01)


def lie_box(P: np.ndarray, whole: bool = True, up: np.ndarray | None = None) -> dict:
    if whole:
        cut = under_canopy(P, up)
        if cut is not None:                 # measured with the canopy taken away; how high it stands is kept
            low = lie_box(P[P[:, 2] <= cut + 0.02], whole=False)
            low["headroom_m"] = round(float(P[:, 2].max()) - low["box"]["top_z_m"], 3)
            low["canopy"] = True
            return low
        box = lie_box(P, whole=False) if not tiers(P)[1:] else None
        if box is not None and box["width_m"] < MIN_LIE_W:
            # a strip a hand wide: the top edge of a board leaning over the bed (a manger's tall back board, its hay
            # half a metre under it, 12-02). Read again under the level its middle is made of
            lz = dense_level(P)
            if lz is not None:
                low = lie_box(P[P[:, 2] <= lz + DENSE_TOL], whole=False)
                if low["width_m"] >= MIN_LIE_W:
                    low["headroom_m"] = round(float(P[:, 2].max()) - low["box"]["top_z_m"], 3)
                    low["under_board"] = True
                    return low
        if box is not None:
            return box
    # a bunk: the lying surface people use is the lowest one, measured with what stands over it taken away
    tz = tiers(P) if whole else []
    if len(tz) >= 2:
        # (its extent is the tier's above it, which the mesh shows whole; the lower one is half hidden in the
        # shape model's mesh and measured a patch 0.6 m long)
        low = lie_box(P, False)
        up_z = low["box"]["top_z_m"]
        # (the mattress fills its frame: the frame's own footprint less its posts, where the upper tier's rails
        # left only a patch of level surface to measure)
        x_, y_ = P[:, 0], P[:, 1]
        low["box"]["x_m"] = [round(float(x_.min()) + 0.06, 3), round(float(x_.max()) - 0.06, 3)]
        low["box"]["y_m"] = [round(float(y_.min()) + 0.06, 3), round(float(y_.max()) - 0.06, 3)]
        low["length_m"] = round(low["box"]["y_m"][1] - low["box"]["y_m"][0], 3)
        low["width_m"] = round(low["box"]["x_m"][1] - low["box"]["x_m"][0], 3)
        if low.get("pillow_y_m"):
            hy = low["box"]["y_m"][1] if low["head"] == "+y" else low["box"]["y_m"][0]
            low["pillow_y_m"] = sorted([round(hy, 3), round(hy - 0.35 if low["head"] == "+y" else hy + 0.35, 3)])
        lz = tz[-2]                              # the tier under the top one (a level lower still is storage)
        low["box"]["top_z_m"] = low["cover_z_m"] = round(lz, 3)
        if low.get("pillow_z_m") is not None:
            low["pillow_z_m"] = round(lz + (low["pillow_z_m"] - up_z), 3)
        low.update(tiers=2, headroom_m=round(tz[-1] - lz, 3))
        return low
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    x0, y0 = x.min(), y.min()
    ix = ((x - x0) / CELL).astype(int)
    iy = ((y - y0) / CELL).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    top = np.full((nx, ny), np.nan)
    order = np.argsort(z)
    top[ix[order], iy[order]] = z[order]                    # last write wins: the highest vertex per cell
    # a sparse mesh leaves cells with no vertex (a flat counterpane's big faces): filled from the highest of the
    # cells round them, up to 3 cells away
    for _ in range(3):
        nan_ = np.isnan(top)
        if not nan_.any():
            break
        pad = np.pad(top, 1, constant_values=np.nan)
        nb = np.stack([pad[1 + dx:nx + 1 + dx, 1 + dy:ny + 1 + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        with np.errstate(all="ignore"):
            fill = np.nanmax(np.where(np.isnan(nb), -np.inf, nb), axis=0)
        fill[np.isinf(fill)] = np.nan
        top[nan_] = fill[nan_]
    cx, cy = nx // 2, ny // 2
    mid = top[max(cx - 10, 0):cx + 10, max(cy - 20, 0):cy + 20]
    vals = mid[~np.isnan(mid)]
    hist, edges = np.histogram(vals, bins=np.arange(vals.min(), vals.max() + 0.02, 0.01))
    surf = float(edges[np.argmax(hist)] + 0.005)
    ok = np.abs(top - surf) < LIE_TOL
    ok[np.isnan(top)] = False
    # the connected run of surface cells round the middle
    seen = np.zeros_like(ok)
    if not ok[cx, cy] and ok.any():          # (the middle cell holds no surface vertex: the nearest that does)
        ii, kk_ = np.nonzero(ok)
        j_ = int(np.argmin((ii - cx) ** 2 + (kk_ - cy) ** 2))
        cx, cy = int(ii[j_]), int(kk_[j_])
    stack = [(cx, cy)] if ok[cx, cy] else []
    while stack:
        i, k = stack.pop()
        if i < 0 or k < 0 or i >= nx or k >= ny or seen[i, k] or not ok[i, k]:
            continue
        seen[i, k] = True
        stack += [(i + 1, k), (i - 1, k), (i, k + 1), (i, k - 1)]
    # the box: the rows and columns where most of the run is (a crease or a post corner does not set an edge)
    cols = np.nonzero(seen.sum(1) > 0.5 * seen.sum(1).max())[0]
    rows = np.nonzero(seen.sum(0) > 0.5 * seen.sum(0).max())[0]
    bx = [float(x0 + cols.min() * CELL), float(x0 + (cols.max() + 1) * CELL)]
    by = [float(y0 + rows.min() * CELL), float(y0 + (rows.max() + 1) * CELL)]
    # the head end: the end whose board stands higher (beyond the box along y, within the bed's width)
    inx = (x > bx[0]) & (x < bx[1])
    hi_lo = float(z[inx & (y < by[0])].max()) if (inx & (y < by[0])).any() else 0.0
    hi_hi = float(z[inx & (y > by[1])].max()) if (inx & (y > by[1])).any() else 0.0
    head = "+y" if hi_hi >= hi_lo else "-y"
    # the pillow: cells inside the bed's width near the head end, standing above the surface
    pil = (top > surf + PILLOW_MIN)
    xs_ok = np.zeros(nx, bool)
    xs_ok[cols.min():cols.max() + 1] = True
    pil &= xs_ok[:, None]
    yc = y0 + (np.arange(ny) + 0.5) * CELL
    near_head = (yc > by[1] - 0.6) if head == "+y" else (yc < by[0] + 0.6)
    inside_y = (yc > by[0] - 0.3) & (yc < by[1] + 0.3)
    board_free = top < surf + 0.30                       # not the headboard
    pil &= near_head[None, :] & inside_y[None, :] & board_free
    # the pillow is the connected run of those cells round the highest one (a turned-down sheet edge also stands
    # above the surface, apart from it)
    if pil.any():
        t_ = np.where(pil, top, -np.inf)
        i0, k0 = np.unravel_index(int(np.argmax(t_)), t_.shape)
        comp = np.zeros_like(pil)
        st_ = [(i0, k0)]
        while st_:
            i, k = st_.pop()
            if i < 0 or k < 0 or i >= nx or k >= ny or comp[i, k] or not pil[i, k]:
                continue
            comp[i, k] = True
            st_ += [(i + 1, k), (i - 1, k), (i, k + 1), (i, k - 1)]
        pil = comp
    pz = float(np.nanmax(np.where(pil, top, np.nan))) if pil.any() else None
    py = None
    if pil.any():
        kk = np.nonzero(pil.any(0))[0]
        py = [round(float(y0 + kk.min() * CELL), 3), round(float(y0 + (kk.max() + 1) * CELL), 3)]
        # the whole lying surface, the head end under the pillow included
        by = [min(by[0], py[0]), max(by[1], py[1])]
    return {"posture": "lying", "name": "mattress",
            "box": {"top_z_m": round(surf, 3), "x_m": [round(bx[0], 3), round(bx[1], 3)],
                    "y_m": [round(by[0], 3), round(by[1], 3)]},
            "head": head, "pillow_z_m": None if pz is None else round(pz, 3), "pillow_y_m": py,
            "cover_z_m": round(surf, 3), "front_asset": [0.0, -1.0] if head == "+y" else [0.0, 1.0],
            "length_m": round(by[1] - by[0], 3), "width_m": round(bx[1] - bx[0], 3),
            "source": "characters/liebox.py from the exported mesh", "v": LIE_V}


TURN_BY = 1.15            # a lying surface this much wider than long is a bed that runs along its model's x


def measure(P: np.ndarray, up: np.ndarray | None = None) -> dict:
    """The lie box in the frame the bed is long in. The box is read along the model's y; a model made with its bed
    along x read as a bed wider than long, and whoever lay in it lay across it, head and legs over its sides (a
    1.3 m cot 0.7 m wide, the child's legs in the bed beside it, 12-08). Such a one is measured turned a quarter:
    "turn_deg": 90, its box, head end and pillow in that turned frame (x' = y, y' = -x), its "front_asset" (the
    foot's direction) in the model's own."""
    box = lie_box(P, up=up)
    if box["width_m"] <= TURN_BY * box["length_m"]:
        return box
    Q = P.copy()
    Q[:, 0], Q[:, 1] = P[:, 1], -P[:, 0]
    turned = lie_box(Q, up=up)
    if turned["length_m"] <= turned["width_m"]:
        return box
    fy = turned["front_asset"][1]                    # the foot's way in the turned frame, -y' or +y': +x or -x
    turned.update(turn_deg=90, front_asset=[-fy, 0.0])
    return turned


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    for d in args:
        d = Path(d)
        rec = json.loads((d / "asset.json").read_text())
        P, up = glb_points(d / rec["export"]["glb"], ups=True)
        box = measure(P, up=up)
        print(d.name, json.dumps(box))
        if write:
            sup = [s for s in rec.get("supports", []) if not (s.get("posture") == "lying" and s.get("name") == "mattress")]
            sup.append(box)
            rec["supports"] = sup
            (d / "asset.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
