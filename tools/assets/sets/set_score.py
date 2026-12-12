"""A set scored against the drawing it was built from: the set's render through the drawing's own camera (the
"_wide_eye" shot) beside the drawing, measured, not judged by eye (12-05: eighty rules were each judged by eye on the
one room they were made for, and no room came to look like its drawing).

  things    for each thing the drawing's reading lists (world_sheet.json "shows"), whether the vision model finds it
            in the render, and how near its box is to where the drawing has it (box overlap over union)
  shape     how the surfaces face, by MoGe-2's normals of both pictures: the share of the picture whose surfaces
            face within 30 degrees of the drawing's (walls, floor, a hood's slope, a bed's side)
  colour    the pictures' colours, blurred to 32x18, as the median Lab distance (dE) between them
  score     0..100: things found x 30 + their box overlap x 20 + shape x 30 + colour x 20 (dE 0 -> 20, 40+ -> 0)

  python set_score.py DRAWING RENDER WORLD_SHEET_JSON OUT_JSON [--no-shape]
     (the vision model is the one VL_URL names; its boxes of the drawing are kept beside it, asked once)
  python set_score.py --normals PICTURE OUT_NPY     (in the MoGe venv: the picture's normals, 1/4 size)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))            # tools/: vl_judge
sys.path.insert(0, str(HERE.parent / "scenes"))     # concept: the box questions and readers
MOGE_PY = Path(os.environ.get("STORY_GUIDES_PY", Path.home() / "tts-ab" / ".venv-hyworld" / "bin" / "python"))
SHAPE_DEG = 30.0
SIDE = 1280                                          # the side the pictures are asked at (concept BOX_SIDE)
SEEN_ASK = ("Is there a {n} in this picture? Answer yes or no.")


def moge_model(cls):
    """MoGe-2 from the copy on disk when there is one: the hub's repo moved its model.pt away (12-11: 404), its ref
    moved with it, and the load failed with the checkpoint cached; a stable was laid out from its plan, unmeasured."""
    from pathlib import Path as _P
    from huggingface_hub import constants
    on_disk = sorted((q for q in _P(constants.HF_HUB_CACHE).glob("models--Ruicheng--moge-2-vitl-normal/snapshots/*/model.pt")
                      if q.exists()), key=lambda q: q.stat().st_mtime)
    return cls.from_pretrained(str(on_disk[-1]) if on_disk else "Ruicheng/moge-2-vitl-normal")


def names_of(shows: list) -> list:
    """[(name, count)] of the drawing's reading: "Plastic stool; 1; near, left; ..." -> ("plastic stool", 1)."""
    out = []
    for s in shows or []:
        f = [x.strip() for x in str(s).split(";")]
        nm = re.sub(r"\s*/\s*", " or ", f[0].lower()).strip(" .")
        n = int(f[1]) if len(f) > 1 and f[1].isdigit() else 1
        if nm and nm not in [o[0] for o in out]:
            out.append((nm, max(1, min(n, 6))))
    return out


def ask_boxes(judge, im, things: list) -> dict:
    """{name: [boxes]} of each thing found in the picture (none: [])."""
    import concept as CO
    out = {}
    for nm, n in things:
        seen = judge.ask(im, SEEN_ASK.format(n=nm), max_new_tokens=4, max_side=SIDE).strip().lower()
        if not seen.startswith("y"):
            out[nm] = []
            continue
        if n > 1:
            bs = CO.boxes_of_list(judge.ask(im, CO.ALL_BOX_ASK.format(n=nm), max_new_tokens=160, max_side=SIDE))
        else:
            b = CO.box_of(judge.ask(im, CO.BOX_ASK.format(n=nm), max_new_tokens=40, max_side=SIDE))
            bs = [b] if b else []
        out[nm] = [b for b in bs if b][:n]
    return out


def match(want: list, got: list) -> list:
    """Each wanted box's best overlap among the found ones, each found box used once."""
    import concept as CO
    left, out = list(got), []
    for b in want:
        best = max(left, key=lambda c: CO.box_iou(b, c), default=None)
        out.append(round(CO.box_iou(b, best), 3) if best else 0.0)
        if best:
            left.remove(best)
    return out


def things_part(drawing: Path, render: Path, sheet: dict, keep: Path) -> dict:
    from PIL import Image
    import vl_judge as VJ
    judge = VJ.Judge()
    things = names_of(sheet.get("shows"))
    din = Image.open(drawing).convert("RGB")
    rim = Image.open(render).convert("RGB").resize(din.size)
    want = json.loads(keep.read_text()) if keep.exists() else {}
    if sorted(want) != sorted(nm for nm, _ in things):
        want = ask_boxes(judge, din, things)
        keep.write_text(json.dumps(want, indent=1))
    got = ask_boxes(judge, rim, [(nm, n) for nm, n in things if want.get(nm)])
    per = {}
    for nm, _ in things:
        if not want.get(nm):
            continue                                     # (the drawing's reading listed it; no box of it was found)
        ious = match(want[nm], got.get(nm) or [])
        per[nm] = {"want": len(want[nm]), "found": min(len(got.get(nm) or []), len(want[nm])),
                   "iou": round(float(np.mean(ious)), 3)}
    n = sum(v["want"] for v in per.values()) or 1
    return {"things": per, "found": round(sum(v["found"] for v in per.values()) / n, 3),
            "iou": round(sum(v["iou"] * v["want"] for v in per.values()) / n, 3),
            "missing": sorted(k for k, v in per.items() if v["found"] < v["want"])}


def colour_part(drawing: Path, render: Path) -> dict:
    from PIL import Image, ImageFilter
    from skimage.color import rgb2lab
    a = Image.open(drawing).convert("RGB")
    b = Image.open(render).convert("RGB").resize(a.size)
    small = [np.asarray(x.filter(ImageFilter.GaussianBlur(radius=max(a.size) / 64)).resize((32, 18))) / 255.0
             for x in (a, b)]
    la, lb = rgb2lab(small[0]), rgb2lab(small[1])
    de = np.linalg.norm(la - lb, axis=-1)
    return {"de_median": round(float(np.median(de)), 2), "light_diff": round(float(np.mean(lb[..., 0] - la[..., 0])), 2)}


def normals_of(pic: Path, cache: Path) -> np.ndarray:
    if not cache.exists():
        subprocess.run([str(MOGE_PY), str(Path(__file__).resolve()), "--normals", str(pic), str(cache)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return np.load(cache)


def shape_part(drawing: Path, render: Path, cache_dir: Path) -> dict:
    na = normals_of(drawing, cache_dir / (drawing.stem + ".normals.npy"))
    nb = normals_of(render, cache_dir / (render.stem + ".normals.npy"))
    if nb.shape != na.shape:
        from PIL import Image
        nb = np.stack([np.asarray(Image.fromarray(nb[..., i].astype(np.float32)).resize(na.shape[1::-1]))
                       for i in range(3)], -1)
    ok = np.isfinite(na).all(-1) & np.isfinite(nb).all(-1)
    cos = np.clip((na * nb).sum(-1) / (np.linalg.norm(na, axis=-1) * np.linalg.norm(nb, axis=-1) + 1e-6), -1, 1)
    deg = np.degrees(np.arccos(cos))[ok]
    return {"faces_alike": round(float((deg <= SHAPE_DEG).mean()), 3), "deg_median": round(float(np.median(deg)), 1)}


def score(t: dict, s: dict | None, c: dict) -> float:
    sh = s["faces_alike"] if s else 0.0
    col = max(0.0, 1.0 - c["de_median"] / 40.0)
    return round(30 * t["found"] + 20 * t["iou"] + 30 * sh + 20 * col, 1)


def main(argv: list) -> int:
    if argv[:1] == ["--normals"]:
        import torch
        from PIL import Image
        from moge.model.v2 import MoGeModel
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        im = Image.open(argv[1]).convert("RGB")
        im = im.resize((im.width // 2, im.height // 2))
        m = moge_model(MoGeModel).to(dev).eval()
        with torch.no_grad():
            out = m.infer(torch.tensor(np.asarray(im) / 255, dtype=torch.float32, device=dev).permute(2, 0, 1))
        n = out["normal"].cpu().numpy()
        n[~(out["mask"].cpu().numpy() > 0)] = np.nan
        np.save(argv[2], n[::2, ::2].astype(np.float32))
        return 0
    drawing, render, sheet_js, out = (Path(x) for x in argv[:4])
    sheet = json.loads(sheet_js.read_text())
    t = things_part(drawing, render, sheet, drawing.with_name(drawing.stem + ".score_boxes.json"))
    s = None if "--no-shape" in argv else shape_part(drawing, render, out.parent)
    c = colour_part(drawing, render)
    r = {"drawing": str(drawing), "render": str(render), "score": score(t, s, c), "things": t, "shape": s, "colour": c}
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps({"score": r["score"], "found": t["found"], "iou": t["iou"],
                      "faces_alike": s and s["faces_alike"], "de": c["de_median"], "missing": t["missing"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
