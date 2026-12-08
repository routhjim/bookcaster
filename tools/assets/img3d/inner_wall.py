"""Delete the hidden inner wall of a picture-to-3D mesh (torch on a GPU; trimesh for the file).

    python -I inner_wall.py IN.glb OUT.glb [--voxel-frac 0.0016] [--push 1.5]
    python -I inner_wall.py --serve        # resident: JSON rows {"inp", "out"} on stdin, torch loaded once

TRELLIS.2's surface comes out as a hollow double wall: a second surface about 0.4% of the height (one remesh band
each side) behind ~98% of the visible surface, the two joined through small holes; for some shapes (the dragon) two
separate full shells. Rigging, cutting and weighting all go wrong on it. Method: rasterise the surface into a voxel
grid (voxel = voxel-frac x the largest extent, ~3 mm on a 1.8 m figure), grow it by close-frac (the gap between the
walls is ~0.4% of the height and opens to the outside through small holes), flood the air in from the grid's border
(repeated 3x3x3 max-pooling restricted to empty voxels, on the GPU), then keep a face when its centre moved `push` + close
voxels along its normal lands in that outside air. Faces of the inner wall look into the sealed gap or the hollow
inside and go. Writes OUT.glb (texture and UVs kept) and prints the share of faces kept. No CPU fallback.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--no-glass", action="store_true",
                help="nothing of this model is glass (a figure: the clear edges of its hair's texture are hair)")
ap.add_argument("--voxel-frac", type=float, default=0.0016)
ap.add_argument("--push", type=float, default=1.5)
ap.add_argument("--close-frac", type=float, default=0.006, help="gap closing, fraction of the largest extent")
ap.add_argument("--method", default="rays", choices=("rays", "air"))
ap.add_argument("--rays", type=int, default=24)
ap.add_argument("--chunk", type=int, default=32768)

if not torch.cuda.is_available():
    raise SystemExit("no GPU visible (HIP_VISIBLE_DEVICES): this step never runs on the CPU")
dev = "cuda"


def glb_plain(path):
    """A GLB of one mesh with one triangle primitive whose attributes and indices each fill a buffer view of
    their own (what the generator writes) -> (json, binary chunk, primitive), else None. Such a file is cut by
    rewriting those views and leaving every other byte, its pictures above all, as it is."""
    import struct
    b = open(path, "rb").read()
    if len(b) < 28 or struct.unpack("<I", b[:4])[0] != 0x46546C67:
        return None
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    o = 20 + jl
    bl, bt = struct.unpack("<II", b[o:o + 8])
    if bt != 0x004E4942 or len(j.get("buffers") or []) != 1 or len(j.get("meshes") or []) != 1:
        return None
    prims = j["meshes"][0].get("primitives") or []
    if len(prims) != 1 or prims[0].get("mode", 4) != 4 or "indices" not in prims[0] or "targets" in prims[0]:
        return None
    acc = [prims[0]["indices"]] + list(prims[0]["attributes"].values())
    views = [j["accessors"][i].get("bufferView") for i in acc]
    if len(set(views)) != len(views) or any(v is None for v in views):
        return None
    for i in acc:
        ac = j["accessors"][i]
        if ac.get("sparse") or ac.get("byteOffset") or j["bufferViews"][ac["bufferView"]].get("byteStride"):
            return None
    if j["accessors"][prims[0]["indices"]]["componentType"] != 5125:
        return None
    if any(j["accessors"][i]["componentType"] != 5126 for i in prims[0]["attributes"].values()):
        return None
    if len(j.get("nodes") or []) != 1 or any(k in j["nodes"][0] for k in ("matrix", "translation", "rotation", "scale")):
        return None
    return j, b[o + 8:o + 8 + bl], prims[0]


def glb_view(j, binary, ai, dtype, width):
    ac = j["accessors"][ai]
    bv = j["bufferViews"][ac["bufferView"]]
    return np.frombuffer(binary, dtype=dtype, count=ac["count"] * width, offset=bv.get("byteOffset", 0)).reshape(-1, width)


def glb_cut(path, j, binary, prim, keep):
    """The file again with only the kept faces and the vertices they use; every other buffer view as it was."""
    import struct
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    faces = glb_view(j, binary, prim["indices"], "<u4", 1).reshape(-1, 3)[keep]
    used = np.unique(faces)
    remap = np.zeros(int(j["accessors"][prim["attributes"]["POSITION"]]["count"]), dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    new = {j["accessors"][prim["indices"]]["bufferView"]: remap[faces].astype("<u4").tobytes()}
    j["accessors"][prim["indices"]]["count"] = int(faces.size)
    for nm, ai in prim["attributes"].items():
        ac = j["accessors"][ai]
        arr = np.ascontiguousarray(glb_view(j, binary, ai, "<f4", width[ac["type"]])[used])
        new[ac["bufferView"]] = arr.tobytes()
        ac["count"] = int(len(used))
        if nm == "POSITION":
            ac["min"], ac["max"] = [float(x) for x in arr.min(0)], [float(x) for x in arr.max(0)]
    out, off = [], 0
    for i, bv in enumerate(j["bufferViews"]):
        data = new[i] if i in new else binary[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        out.append(data)
        bv["byteOffset"], bv["byteLength"] = off, len(data)
        padn = (-len(data)) % 4
        if padn:
            out.append(b"\0" * padn)
        off += len(data) + padn
    j["buffers"][0]["byteLength"] = off
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + off))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", off, 0x004E4942))
        for d in out:
            f.write(d)


SEE_THROUGH = 128     # a face whose colour picture is this clear or clearer there (alpha of 255) is glass


def face_uv_alpha(uv, faces, pic):
    """Each face's alpha in its colour picture, read at the middle of the face (uv as the file holds it: v runs down
    from the picture's top row)."""
    al = np.asarray(pic.getchannel("A"))
    h, w = al.shape
    c = uv[faces].mean(1)
    return al[np.clip((c[:, 1] * h).astype(int), 0, h - 1), np.clip((c[:, 0] * w).astype(int), 0, w - 1)]


def glass_plain(j, binary, prim):
    """The faces of a plain file that are see-through glass (bool a face), else None: its colour picture has an
    alpha channel and they are clear in it. The generator gives a pane of glass a clear texture and builds what
    stands behind it: a bookcase drawn with glass doors came out with its shelves of books inside, every one of
    them cut away as a hidden inner wall behind a pane written opaque and dark (the study's bookcases, 12-07)."""
    import io
    from PIL import Image
    try:
        mat = j["materials"][prim["material"]]
        img = j["images"][j["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
        bv = j["bufferViews"][img["bufferView"]]
        o = bv.get("byteOffset", 0)
        pic = Image.open(io.BytesIO(binary[o:o + bv["byteLength"]]))
        if "A" not in pic.getbands() or "TEXCOORD_0" not in prim["attributes"]:
            return None
        uv = glb_view(j, binary, prim["attributes"]["TEXCOORD_0"], "<f4", 2)
        faces = glb_view(j, binary, prim["indices"], "<u4", 1).reshape(-1, 3)
        g = face_uv_alpha(uv, faces, pic) < SEE_THROUGH
        return g if g.any() else None
    except (KeyError, IndexError, TypeError, OSError, ValueError):
        return None


def run(a):
    """One mesh: a.inp -> a.out (the options of the command line) -> the report printed as INNER_WALL. Glass (a
    face clear in its colour picture) hides nothing and is left out of the mesh: what stands behind it is seen
    through it and kept."""
    t0 = time.time()
    TT = {}
    plain = glb_plain(a.inp)
    if plain:
        V = torch.tensor(glb_view(plain[0], plain[1], plain[2]["attributes"]["POSITION"], "<f4", 3).copy(),
                         dtype=torch.float32, device=dev)
        Fc = torch.tensor(glb_view(plain[0], plain[1], plain[2]["indices"], "<u4", 1).reshape(-1, 3).astype(np.int64),
                          dtype=torch.long, device=dev)
    else:
        sc = trimesh.load(a.inp, process=False)
        geoms = list(sc.geometry.items()) if isinstance(sc, trimesh.Scene) else [("mesh", sc)]
        name, m = max(geoms, key=lambda kv: len(kv[1].faces))
        V = torch.tensor(np.asarray(m.vertices), dtype=torch.float32, device=dev)
        Fc = torch.tensor(np.asarray(m.faces), dtype=torch.long, device=dev)
    # (a figure has no glass: the generator gives hair's wisps a clear texture too, and read as panes they were
    # left out of the mesh, a woman drawn with dark hair tied back stood in the engine bald, 12-08)
    glass = glass_plain(*plain) if plain and not a.no_glass else None
    if glass is not None:
        solid = torch.tensor(~glass, device=dev)
        Fc = Fc[solid]                 # (glass is no wall: it is not drawn into the grid, nor judged)
    TT["load"] = round(time.time() - t0, 1)
    lo, hi = V.min(0).values, V.max(0).values
    vox = float((hi - lo).max()) * a.voxel_frac
    pad = 3
    dims = (((hi - lo) / vox).ceil().long() + 2 * pad).tolist()
    origin = lo - pad * vox
    occ = torch.zeros(dims, dtype=torch.bool, device=dev)
    T = V[Fc]                                                        # (F, 3, 3)
    # rasterise: points on each face at better than half-voxel spacing
    e = torch.stack([(T[:, 1] - T[:, 0]).norm(dim=1), (T[:, 2] - T[:, 1]).norm(dim=1), (T[:, 0] - T[:, 2]).norm(dim=1)], 1)
    n_sub = int(min(64, max(2, float(e.max() / (0.5 * vox)) + 1)))
    for i in range(n_sub + 1):
        for j in range(n_sub + 1 - i):
            u, v = i / n_sub, j / n_sub
            P = T[:, 0] * (1 - u - v) + T[:, 1] * u + T[:, 2] * v
            idx = ((P - origin) / vox).long()
            for k in range(3):
                idx[:, k].clamp_(0, dims[k] - 1)
            occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    # The outside air (a flood from the grid's border) is what the "air" method keeps faces by. The default "rays"
    # method never reads it: it was flooded all the same, hundreds of pooling passes over the whole grid, most of this
    # step's seconds for a result nobody used (11-28).
    close = max(1, int(round(a.close_frac * float((hi - lo).max()) / vox)))
    occ0 = occ
    it = 0
    air = None
    if a.method == "air":
        # close the gap between the two walls (and the small holes that join it to the outside): grow the solid by
        # `close` voxels before flooding, so the outside air cannot run into the gap
        if close:
            occ = F.max_pool3d(occ.float()[None, None], 2 * close + 1, 1, close)[0, 0] > 0.5
        # flood the outside air from the border through empty voxels
        air = torch.zeros_like(occ, dtype=torch.float32)
        air[0], air[-1], air[:, 0], air[:, -1], air[:, :, 0], air[:, :, -1] = 1, 1, 1, 1, 1, 1
        free = (~occ).float()
        air *= free
        while True:
            nxt = F.max_pool3d(air[None, None], 3, 1, 1)[0, 0] * free
            it += 1
            if it % 16 == 0 and torch.equal(nxt, air):
                break
            air = nxt
            if it > 4 * max(dims):
                break
        # grow the air back into the creases the closing filled (folds, eye sockets), through free voxels of the original
        # surface only, so it stops at the outer wall and does not enter the gap behind it
        free0 = (~occ0).float()
        def grow6(x):
            """one step of 6-connected growth (a one-voxel surface does not leak diagonally, as a 3x3x3 window would)"""
            y = x.clone()
            y[1:] = torch.maximum(y[1:], x[:-1]); y[:-1] = torch.maximum(y[:-1], x[1:])
            y[:, 1:] = torch.maximum(y[:, 1:], x[:, :-1]); y[:, :-1] = torch.maximum(y[:, :-1], x[:, 1:])
            y[:, :, 1:] = torch.maximum(y[:, :, 1:], x[:, :, :-1]); y[:, :, :-1] = torch.maximum(y[:, :, :-1], x[:, :, 1:])
            return y


        for _ in range(close + 1):
            air = torch.maximum(air, grow6(air) * free0)
        air = air > 0.5
    C = T.mean(1)
    N0 = torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    N0 = N0 / N0.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if a.method == "rays":
        # visibility: march a cone of rays from each face, on both sides, through the surface voxels (occ0) and keep
        # the face when any ray leaves the grid without touching the surface again; the inner wall's rays all meet the
        # outer wall within a few voxels or stay in the sealed hollow
        g = torch.Generator(device=dev).manual_seed(0)
        dirs = torch.randn(a.rays, 3, device=dev, generator=g)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        occf = occ0
        dimt = torch.tensor(dims, device=dev)
        keep = torch.zeros(len(Fc), dtype=torch.bool, device=dev)
        steps = torch.arange(1.5, float(max(dims)) * 1.8, 0.8, device=dev)
        for c0 in range(0, len(Fc), a.chunk):
            cc, nn_ = C[c0:c0 + a.chunk], N0[c0:c0 + a.chunk]
            esc = torch.zeros(len(cc), dtype=torch.bool, device=dev)
            for sg in (1.0, -1.0):
                n = nn_ * sg
                # rays in the hemisphere around n: flip the random directions that point away from it, lean them to n
                d = dirs[None, :, :].expand(len(cc), -1, -1)
                d = torch.where(((d * n[:, None, :]).sum(-1, keepdim=True) < 0), -d, d)
                d = d + n[:, None, :]
                d = d / d.norm(dim=-1, keepdim=True)
                o = (cc - origin) / vox
                # the rays still on their way, as flat rows (origin, direction, the face each belongs to): a ray that
                # has left the grid or met the surface is dropped, and so is every ray of a face already seen to
                # escape, so each step works on what is left. (Every step used to run over the whole chunk's rays
                # until the last one ended: a few long rays kept 786,000 marching for hundreds of steps.)
                of = o[:, None, :].expand(-1, a.rays, -1).reshape(-1, 3)
                df = d.reshape(-1, 3)
                fi = torch.arange(len(cc), device=dev).repeat_interleave(a.rays)
                live = ~esc[fi]
                of, df, fi = of[live], df[live], fi[live]
                for t in steps:
                    if len(fi) == 0:
                        break
                    p = (of + df * t).long()
                    out = ((p < 0) | (p >= dimt)).any(-1)
                    if out.any():
                        esc[fi[out]] = True
                    inb = ~out
                    pc = p[inb]
                    hit = occf[pc[:, 0], pc[:, 1], pc[:, 2]]
                    on = inb.nonzero()[:, 0][~hit]
                    on = on[~esc[fi[on]]]
                    of, df, fi = of[on], df[on], fi[on]
            keep[c0:c0 + a.chunk] = esc
        keep = keep.cpu().numpy()
    else:
        keep = None
    # keep the faces that look out into that air
    C = T.mean(1)
    N = torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    N = N / N.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if keep is None:
        keep_air = torch.zeros(len(Fc), dtype=torch.bool, device=dev)
        for s in (a.push, a.push + 1.0, a.push + 2.0):              # a few depths: thin parts, grazing normals
            for sg in (1.0, -1.0):                                   # either side: the port's winding is not reliable
                q = ((C + sg * N * s * vox - origin) / vox).long()
                for k in range(3):
                    q[:, k].clamp_(0, dims[k] - 1)
                keep_air |= air[q[:, 0], q[:, 1], q[:, 2]]
        keep = keep_air.cpu().numpy()
    if glass is not None:                          # (back to a row a face of the file: the glass itself goes)
        k2 = np.zeros(len(glass), dtype=bool)
        k2[~glass] = keep
        keep = k2
    TT["faces"] = round(time.time() - t0 - TT["load"], 1)
    t_x = time.time()
    if plain:
        # (the mesh's own views rewritten, the pictures' bytes untouched: writing it through the mesh library
        # encoded both 4096^2 pictures again, nine seconds of a fourteen-second step)
        glb_cut(a.out, plain[0], plain[1], plain[2], keep)
    else:
        m2 = m.copy()
        m2.update_faces(keep)
        m2.remove_unreferenced_vertices()
        if isinstance(sc, trimesh.Scene):
            sc.geometry[name] = m2
            sc.export(a.out)
        else:
            m2.export(a.out)
    rep = {"faces_in": int(len(keep)), "faces_kept": int(keep.sum()), "kept_frac": round(float(keep.mean()), 3),
           "glass": int(glass.sum()) if glass is not None else 0,
           "voxel_m": round(vox, 5), "close_vox": close, "grid": dims, "flood_iters": it, "seconds": round(time.time() - t0, 1),
           "parts_s": dict(TT, export=round(time.time() - t_x, 1))}
    print("INNER_WALL", json.dumps(rep), flush=True)
    return rep


def serve():
    """One process for many meshes, torch and its GPU context set up once (each mesh used to start Python and
    torch anew: more of the step's seconds than the work itself, 12-01). A JSON row {"inp", "out", ...options} a
    line; each answered by its INNER_WALL line (or INNER_WALL_FAILED) and then INNER_DONE {"out", "rc"}."""
    for row in sys.stdin:
        if not row.strip():
            continue
        rc, j = 1, None
        try:
            j = json.loads(row)
            a = ap.parse_args([j["inp"], j["out"]] + [str(x) for x in j.get("args") or []])
            run(a)
            rc = 0
        except Exception as exc:                    # (one mesh's failure: said, and the worker keeps serving)
            print("INNER_WALL_FAILED", json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]}), flush=True)
            torch.cuda.empty_cache()
        print("INNER_DONE", json.dumps({"out": j.get("out") if isinstance(j, dict) else None, "rc": rc}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve()
    else:
        run(ap.parse_args())
