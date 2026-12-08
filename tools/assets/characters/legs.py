"""What a made thing stands on, read from its mesh: its legs, and any leg that stops short of the floor.

    python tools/assets/characters/legs.py ASSET.glb [...]

A study's desk, drawn with the chair behind it showing between its legs, was made with a fifth and a sixth leg
under its middle, hanging from its top and ending in the air (the user, 12-07: "that 5th leg is hanging down but
not reaching"; "chairs, desks, etc should have 4 legs ... unless explicitly described as a different number").

The mesh's points are cut into level slices, each slice's points gathered into separate parts on a grid. A leg is a
part that stays small and separate from the slice at the floor up through LEG_TALL of the thing's height (a
bookcase's bun feet join its body well below that and are no legs: a thing with no legs is not judged). A part of
a leg's size that runs separate through the same heights but has nothing under it at the floor hangs. -> {"legs",
"hanging", "feet"}."""
import sys
from pathlib import Path

import numpy as np

GRID = 72           # cells along the footprint's longer side
SLICES = 24         # level slices from the floor to LEG_TOP of the height
LEG_TOP = 0.5       # legs are looked for below this share of the thing's height
LEG_TALL = 0.2      # a part separate from the floor up to this share of the height is a leg
LEG_AREA = 0.06     # ... while it covers at most this share of the footprint's box
HANG_GAP = 0.05     # a part ending this share of the height above the floor, with nothing under it, hangs
STANDS_ON = 3       # a thing with this many legs stands on them: only such a thing's hanging parts are judged (a
                    # ceiling light's brackets hang, and are no fault)
LEGS_MOST = 4       # a thing on legs has at most this many, unless its words say another number


def _parts(mask: np.ndarray) -> list:
    """The separate parts of a grid mask (8-connected), each a boolean mask."""
    seen = np.zeros_like(mask)
    out = []
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        part = np.zeros_like(mask)
        stack = [(y0, x0)]
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            part[y, x] = True
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        out.append(part)
    return out


def _grow(m: np.ndarray, n: int = 1) -> np.ndarray:
    for _ in range(n):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        m = g
    return m


def legs(P: np.ndarray) -> dict:
    """P: the mesh's points (z up, any unit). -> {"legs": how many legs it stands on, "hanging": how many parts of
    a leg's size stop short of the floor, "feet": the separate parts at the floor}."""
    P = np.asarray(P, np.float64)
    lo, hi = P.min(0), P.max(0)
    H = hi[2] - lo[2]
    side = max(hi[0] - lo[0], hi[1] - lo[1])
    if H <= 0 or side <= 0:
        return {"legs": 0, "hanging": 0, "feet": 0}
    cell = side / GRID
    gx, gy = int((hi[0] - lo[0]) / cell) + 3, int((hi[1] - lo[1]) / cell) + 3
    ix = ((P[:, 0] - lo[0]) / cell).astype(int) + 1
    iy = ((P[:, 1] - lo[1]) / cell).astype(int) + 1
    k = np.clip(((P[:, 2] - lo[2]) / (H * LEG_TOP) * SLICES).astype(int), 0, SLICES)
    sl = []
    for i in range(SLICES):
        m = np.zeros((gy, gx), bool)
        s = k == i
        m[iy[s], ix[s]] = True
        sl.append(_grow(m))                                    # (a point cloud's gaps closed by a cell)
    box = gx * gy
    small = LEG_AREA * box
    n_tall = int(round(LEG_TALL / LEG_TOP * SLICES))
    n_gap = max(1, int(round(HANG_GAP / LEG_TOP * SLICES)))
    feet = _parts(sl[0] | sl[1])

    def runs_up(part, i0):
        """How many slices from i0 upward the part stays a small part of its own."""
        cur, n = part, 0
        for i in range(i0, SLICES):
            nxt = [q for q in _parts(sl[i]) if (q & _grow(cur, 2)).any()]
            if len(nxt) != 1 or nxt[0].sum() > small:
                break
            cur, n = nxt[0], n + 1
        return n

    n_legs = sum(1 for f in feet if f.sum() <= small and runs_up(f, 1) >= n_tall)
    hanging = 0
    if n_legs >= STANDS_ON:
        floor_ = _grow(sl[0] | sl[1], 2)
        for i in range(n_gap, SLICES - n_tall):
            below = np.zeros((gy, gx), bool)
            for j in range(0, i):
                below |= sl[j]
            below = _grow(below, 2)
            for q in _parts(sl[i]):
                # (a part that begins at this height: nothing under it in any slice below, down to the floor)
                if q.sum() <= small and not (q & below).any() and not (q & floor_).any() and runs_up(q, i) >= n_tall:
                    hanging += 1
    return {"legs": n_legs, "hanging": hanging, "feet": len(feet)}


def says_legs(look: str) -> bool:
    """A thing's words give its legs a number of their own ("three-legged stool", "six legs")."""
    import re
    return bool(re.search(r"\b(?:\d+|one|two|three|five|six|seven|eight|ten|twelve|many)[- ]?legg?(?:s|ed)\b",
                          str(look or ""), re.I)) or bool(re.search(r"\b(?:tripod|trestle|pedestal)\b",
                                                                    str(look or ""), re.I))


def fault(P: np.ndarray, look: str = "") -> str:
    """Why a made thing's legs are not a thing's legs, or ""."""
    g = legs(P)
    if g["hanging"]:
        return f"{g['hanging']} leg(s) of it stop short of the floor"
    if g["legs"] > LEGS_MOST and not says_legs(look):
        return f"it stands on {g['legs']} legs"
    return ""


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import liebox
    for a in sys.argv[1:]:
        P = liebox.glb_points(Path(a))
        print(Path(a).stem, legs(P), fault(P) or "ok", flush=True)
