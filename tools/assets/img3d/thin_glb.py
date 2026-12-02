"""A pole-like shape made thin: its surface drawn in along its normals (numpy; a glTF binary in, one out).

    python tools/assets/img3d/thin_glb.py <in.glb> <out.glb> --thin-m 0.035 --longest-m 1.5

Picture-to-3D makes a staff, a crook or a spear as thick as a wrist: a thin thing is a few voxels across at its
resolution (a shepherd's crook 1.5 m long came out 11.7 cm thick, 12-02). Its thickness is read from the slices
along its longest side (the thinner ones: a crook's hook or a spear's head is not its shaft), and every vertex moves
in along its normal by half the difference, so the shaft is `thin_m` across at `longest_m` long and a hook keeps its
curve. Vertices at one place share one normal (a UV seam does not open). The rest of the file is kept as it was.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

SLICES = 24
SHAFT_Q = 0.3              # the shaft's thickness: this quantile of the slices' widths (hooks and heads are wider)


def _bin(b: bytearray):
    jl = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(bytes(b[20:20 + jl]))
    boff = 20 + jl + 8                                  # the BIN chunk's data
    return j, boff


def _view(b, j, boff, acc_i, comps, dtype):
    a = j["accessors"][acc_i]
    bv = j["bufferViews"][a["bufferView"]]
    o = boff + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", comps * np.dtype(dtype).itemsize)
    if stride != comps * np.dtype(dtype).itemsize:
        raise SystemExit("interleaved buffers are not handled here")
    return o, a["count"]


def shaft_thickness(P: np.ndarray) -> tuple:
    """(the shaft's thickness, the index of the longest axis) from slices along the longest axis."""
    ext = P.max(0) - P.min(0)
    ax = int(np.argmax(ext))
    others = [i for i in range(3) if i != ax]
    t = (P[:, ax] - P[:, ax].min()) / max(ext[ax], 1e-9)
    widths = []
    for k in range(SLICES):
        m = (t >= k / SLICES) & (t < (k + 1) / SLICES)
        if m.sum() < 8:
            continue
        q = P[m][:, others]
        widths.append(float(max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))))
    return (float(np.quantile(widths, SHAFT_Q)) if widths else 0.0), ax


STEP_K = 0.7               # each pass draws every point this share of its way out from the local middle
PASSES = 8


def local_middles(P: np.ndarray, cell: float) -> np.ndarray:
    """Each point's local middle: the mean of the points in the 3x3x3 block of cells round its own (cells `cell`
    wide). On a pole's shaft that lies toward its middle line; a hook's or a head's own bend keeps its own."""
    k = np.floor(P / cell).astype(np.int64)
    k -= k.min(0)
    dims = k.max(0) + 3
    key = (k[:, 0] + 1) * dims[1] * dims[2] + (k[:, 1] + 1) * dims[2] + (k[:, 2] + 1)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(uk), 3))
    np.add.at(sums, inv, P)
    tot, num = np.zeros_like(P), np.zeros(len(P))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nk = key + dx * dims[1] * dims[2] + dy * dims[2] + dz
                i = np.searchsorted(uk, nk)
                i = np.minimum(i, len(uk) - 1)
                hit = uk[i] == nk
                tot[hit] += sums[i[hit]]
                num[hit] += cnt[i[hit]]
    return tot / np.maximum(num, 1)[:, None]


def drawn_in(P: np.ndarray, have: float, want: float) -> np.ndarray:
    """P with its shaft drawn in toward its own middle line until it is `want` across (or PASSES are spent)."""
    Q = P.copy()
    for _ in range(PASSES):
        t, _ = shaft_thickness(Q)
        if t <= want * 1.05:
            break
        # (two grids half a cell apart, averaged: one grid's cells drew the points into bands)
        h = t * 0.25
        mid = sum(local_middles(Q + o, t * 0.5) - o for o in (np.zeros(3), np.full(3, h), np.array([h, 0, h]),
                                                             np.array([0, h, h]))) / 4
        Q = mid + (Q - mid) * max(STEP_K, want / t)
    return Q


def welded_normals(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, the same for every vertex at one place."""
    key = np.round(P / max(float(np.ptp(P, axis=0).max()), 1e-9) * 2 ** 20).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    acc = np.zeros((inv.max() + 1, 3))
    for c in range(3):
        np.add.at(acc, inv[F[:, c]], fn)
    n = acc[inv]
    # (outward whichever way the faces are wound: a mesh whose signed volume is negative is wound inward, and the
    # crook drawn "in" came out thicker, 12-02)
    vol = float(np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])).sum())
    if vol < 0:
        n = -n
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def thin(src: Path, dst: Path, thin_m: float, longest_m: float) -> dict:
    """Write dst: src with every mesh's shaft drawn in to thin_m (at longest_m long). -> what was done."""
    b = bytearray(Path(src).read_bytes())
    j, boff = _bin(b)
    allp = []
    prims = [p for m in j["meshes"] for p in m["primitives"]]
    for p in prims:
        o, cnt = _view(b, j, boff, p["attributes"]["POSITION"], 3, np.float32)
        allp.append(np.frombuffer(bytes(b[o:o + cnt * 12]), np.float32).reshape(-1, 3))
    P_all = np.concatenate(allp).astype(np.float64)
    have, _ = shaft_thickness(P_all)
    L = float(np.ptp(P_all, axis=0).max())
    want = thin_m / longest_m * L
    d = (have - want) / 2
    out = {"thick_was_m": round(have / L * longest_m, 4), "thick_m": round(min(have, want) / L * longest_m, 4),
           "moved": d > 0}
    if d > 0:
        for p in prims:
            o, cnt = _view(b, j, boff, p["attributes"]["POSITION"], 3, np.float32)
            P = np.frombuffer(bytes(b[o:o + cnt * 12]), np.float32).reshape(-1, 3).astype(np.float64)
            # (drawn toward its own middle, not along its normals: the shape model's mesh has an inner shell too,
            # wound the other way, and moved along its normals the crook came out thicker, 12-02)
            Q = drawn_in(P, have, want).astype(np.float32)
            b[o:o + cnt * 12] = Q.tobytes()
            a = j["accessors"][p["attributes"]["POSITION"]]
            a["min"], a["max"] = [float(v) for v in Q.min(0)], [float(v) for v in Q.max(0)]
        js = json.dumps(j, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        jl = struct.unpack_from("<I", b, 12)[0]
        rest = b[20 + jl:]
        b = bytearray(b[:12]) + struct.pack("<I", len(js)) + b"JSON" + js + rest
        struct.pack_into("<I", b, 8, len(b))
    Path(dst).write_bytes(bytes(b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--thin-m", type=float, required=True)
    ap.add_argument("--longest-m", type=float, required=True)
    a = ap.parse_args()
    print(json.dumps(thin(Path(a.src), Path(a.dst), a.thin_m, a.longest_m)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
