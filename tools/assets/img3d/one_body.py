"""Whether a made model is one body (model_img3d.py lesser_side: the rule itself, kept there because that script is
copied beside each asset it builds and run alone in Blender). Here: the same rule read from that script, and a made
.glb judged by it, for the library (places/pieces.py: a thing that came in pieces is made again).

    python one_body.py MODEL.glb [...]
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

_NS = {}
exec(re.search(r"# --- one body ---\n(.*?)# --- one body end ---",
               (Path(__file__).with_name("model_img3d.py")).read_text(), re.S).group(1), _NS)
lesser_side = _NS["lesser_side"]
_TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


def triangles(glb) -> tuple:
    """A .glb's triangles as (least corner, greatest corner, area) rows, every mesh of it together, in its own
    frame (a made thing's export is one mesh at its finished size)."""
    b = Path(glb).read_bytes()
    jl = struct.unpack_from("<I", b, 12)[0]
    j, boff = json.loads(b[20:20 + jl]), 20 + jl + 8

    def arr(i, comps):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = np.dtype(_TYPES[a["componentType"]])
        o = boff + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        st = bv.get("byteStride") or comps * dt.itemsize
        raw = np.frombuffer(b, np.uint8, count=(a["count"] - 1) * st + comps * dt.itemsize, offset=o)
        if st == comps * dt.itemsize:
            return raw.view(dt).reshape(-1, comps)
        return np.stack([raw[k * st:k * st + comps * dt.itemsize].view(dt) for k in range(a["count"])])
    lo, hi, ar = [], [], []
    for m in j.get("meshes") or []:
        for p in m.get("primitives") or []:
            if p.get("mode", 4) != 4 or "POSITION" not in p.get("attributes", {}):
                continue
            P = arr(p["attributes"]["POSITION"], 3).astype(np.float64)
            F = arr(p["indices"], 1).reshape(-1, 3).astype(np.int64) if "indices" in p else \
                np.arange(len(P) // 3 * 3).reshape(-1, 3)
            T = P[F]
            lo.append(T.min(1))
            hi.append(T.max(1))
            ar.append(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1))
    if not lo:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(lo), np.concatenate(hi), np.concatenate(ar)


def in_pieces(glb) -> bool:
    """Whether a made model has a part with air all round it (a lesser side past a plane that touches nothing)."""
    lo, hi, ar = triangles(glb)
    return bool(len(ar) and lesser_side(lo, hi, ar).any())


def judged(glb) -> bool:
    """in_pieces, kept beside the model once judged (one_body.json: {"in_pieces", "size"}; judged again when the
    file's size changes)."""
    glb = Path(glb)
    side = glb.with_name("one_body.json")
    try:
        got = json.loads(side.read_text())
        if got.get("size") == glb.stat().st_size:
            return bool(got["in_pieces"])
    except (OSError, ValueError, KeyError):
        pass
    try:
        v = in_pieces(glb)
    except Exception:                     # noqa: BLE001  (a model that cannot be read is not called broken here)
        return False
    try:
        side.write_text(json.dumps({"in_pieces": v, "size": glb.stat().st_size}))
    except OSError:
        pass
    return v


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f, "in pieces" if in_pieces(f) else "one body")
