"""A built set's drawing-eye still set beside the place's drawing, by numbers: no model is asked.

    python set_match.py SHEET.png STILL.png DEPTH.json OUT.json

The still is taken from the drawing's own eye (place_build: the wide_eye camera), so a thing the drawing shows in
a box of the picture stands, in a set that matches, in the same box of the still. For the whole picture and for
each drawn thing's box (DEPTH.json "drawn": scenes/concept.py drawn_things):

    "light"   how much lighter (+) or darker (-) the still is there than the drawing (CIE L, 0-100)
    "colour"  how far its colour is from the drawing's there (the distance of the two mean a, b)
    "shape"   how alike the two are in light and shade there, -1..1 (their brightness, each less its own mean,
              correlated at a coarse size: a thing in its place, turned as drawn, is light where the drawing is)

and "score", 0-100: the things' shapes (those under 0 as 0), each weighted by its box's size, less what the
whole picture's light and colour are off. It tells a room that got worse from one that got better between two
builds, and which things of a room to look at first ("worst"); it stops nothing. It is a coarse measure: a
thing gone still leaves the floor and wall behind it, which the drawing has there too, so it counts as less alike,
not as unlike.
(12-05: two days of rooms were judged by eye and by a vision model's yes or no; a hangar with its window standing
as a 12 m solid before everything passed every check.)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SIDE = 384          # both pictures are compared at this width
GRID = 24           # a thing's box is compared at this many cells across its longer side
LIGHT_FREE, COLOUR_FREE = 8.0, 8.0     # how far the whole picture's light and colour may be off at no cost
LIGHT_K, COLOUR_K = 0.6, 0.6           # ... and what each unit past that costs the score


def lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-1, ...x3) -> CIE Lab (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ev_off(sheet, still) -> float:
    """By how many stops the still is lighter (+) or darker (-) than the drawing: the difference of the two
    pictures' log-average luminance (a few very bright or black patches move it little)."""
    from PIL import Image

    def logavg(p):
        im = (p if isinstance(p, Image.Image) else Image.open(p)).convert("RGB").resize((96, 54), Image.BILINEAR)
        c = np.asarray(im, dtype=np.float64) / 255
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return float(np.log2(c @ np.array([0.2126, 0.7152, 0.0722]) + 0.01).mean())
    return round(logavg(still) - logavg(sheet), 2)


def shape(a: np.ndarray, b: np.ndarray) -> float:
    """Two patches' light and shade, correlated (-1..1) at GRID cells (0 for a patch too small or flat)."""
    from PIL import Image
    h, w = a.shape
    if h < 4 or w < 4:
        return 0.0
    k = GRID / max(h, w)
    size = (max(3, round(w * k)), max(3, round(h * k)))
    x, y = (np.asarray(Image.fromarray(p.astype(np.float32)).resize(size, Image.BILINEAR), dtype=np.float64)
            for p in (a, b))
    x, y = x - x.mean(), y - y.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-6 else 0.0


def beside(a: np.ndarray, b: np.ndarray) -> dict:
    """One region of the drawing (a) and of the still (b), both Lab."""
    ma, mb = a.reshape(-1, 3).mean(0), b.reshape(-1, 3).mean(0)
    return {"light": round(float(mb[0] - ma[0]), 1), "colour": round(float(np.hypot(*(mb[1:] - ma[1:]))), 1),
            "shape": round(shape(a[..., 0], b[..., 0]), 3)}


def match(sheet, still, things: list) -> dict:
    """{"whole": beside, "things": {id: beside + name}, "score", "worst": [ids]} for the drawing and the still
    (pictures or paths) and the drawing's things ([{"id", "name", "box" 0-1}])."""
    from PIL import Image

    def read(p):
        im = p if isinstance(p, Image.Image) else Image.open(p)
        im = im.convert("RGB")
        return lab(np.asarray(im.resize((SIDE, max(8, round(SIDE * im.height / im.width))), Image.BILINEAR),
                              dtype=np.float64) / 255)
    a = read(sheet)
    b = read(still)
    if b.shape != a.shape:                          # (another shape of picture: the still drawn onto the drawing's)
        b = lab(np.asarray((still if isinstance(still, Image.Image) else Image.open(still)).convert("RGB")
                           .resize((a.shape[1], a.shape[0]), Image.BILINEAR), dtype=np.float64) / 255)
    h, w = a.shape[:2]
    out, tot, wsum = {}, 0.0, 0.0
    for t in things or []:
        bx = t.get("box")
        if not bx or len(bx) != 4:
            continue
        x0, y0, x1, y1 = int(bx[0] * w), int(bx[1] * h), int(np.ceil(bx[2] * w)), int(np.ceil(bx[3] * h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        r = beside(a[y0:y1, x0:x1], b[y0:y1, x0:x1])
        out[str(t.get("of") or t["id"])] = dict(r, name=t.get("name"))
        area = (x1 - x0) * (y1 - y0)
        tot += max(0.0, r["shape"]) * area
        wsum += area
    whole = dict(beside(a, b), ev=ev_off(sheet, still))
    base = 100.0 * (tot / wsum if wsum else max(0.0, whole["shape"]))
    score = base - LIGHT_K * max(0.0, abs(whole["light"]) - LIGHT_FREE) - COLOUR_K * max(0.0, whole["colour"] - COLOUR_FREE)
    worst = sorted(out, key=lambda k: out[k]["shape"])[:5]
    return {"whole": whole, "things": out, "score": round(max(0.0, score), 1), "worst": worst}


def main():
    sheet, still, depth, outp = (Path(x) for x in sys.argv[1:5])
    try:
        things = json.loads(depth.read_text()).get("drawn") or []
    except (OSError, ValueError):
        things = []
    res = match(sheet, still, things)
    outp.write_text(json.dumps(res, indent=1))
    w = res["whole"]
    print(json.dumps({"score": res["score"], "light": w["light"], "colour": w["colour"], "shape": w["shape"],
                      "worst": [f"{k} {res['things'][k].get('name')} {res['things'][k]['shape']}" for k in res["worst"]]}))


if __name__ == "__main__":
    main()
