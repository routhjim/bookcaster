"""Model script (run_asset.py) for a picture-to-3D asset: the .glb that img3d.py wrote, with its own texture.

Spec keys:
    "source_glb"   img3d.py's .glb (base-colour texture on xatlas UVs)
    "yaw_deg"      turn about Z after import so the asset's front faces -Y (contract)       [0]
    "height_m"     scale so the height is this (else the spec's size_m[2])
    "max_tris"     decimate to this many triangles when over it (tier budget)              [the tier's budget - 2%]
    "bump_m"       detail-normal depth from the colour's luminance (0 = none)              [0.002 x height]
    "rough"        [lo, hi]: roughness from luminance, bright -> lo, dark -> hi              [0.45, 0.8]
    "keep_uvs": true (the port's atlas is non-overlapping and inside 0-1)
    "seen_from_inside": true for a shell whose faces look inward (img3d/pano_shell.py): its winding is kept
    "emit_texture" strength: the texture also as emission (an outdoor place's land and sky give their own light)

The port gives base colour only. A normal map and a roughness map are derived here as node maths on the colour (a
bump from its luminance, roughness from its luminance) and the harness bakes them on its GPU like any material.
The decimation (Blender's collapse) is the one CPU step: ~1-3 s for a few tens of thousands of faces.
"""
import math
import time

import bpy
from mathutils import Matrix

aid = SPEC["id"]
SPECK_POINTS = 40           # a loose piece of at most this many points that touches no other piece is a speck
TIER_TRIS = {"hero": 250000, "mid": 60000, "background": 8000}
t0 = time.time()
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=SPEC["source_glb"])
meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
for o in bpy.data.objects:
    if o not in before and o.type != "MESH":
        o.select_set(False)
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
ob = bpy.context.view_layer.objects.active
ob.parent = None
ob.matrix_world = ob.matrix_world.copy()
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# --- one body ---
GAP_K = 0.02                # a made thing with empty air this wide (of its extent that way) all through it is in two
GAP_LESSER = 0.35           # ... and the lesser side, under this share of its surface, is not the thing


def lesser_side(lo, hi, area, gap_k=GAP_K, lesser=GAP_LESSER):
    """Of a shape's faces (each one's least and greatest corner, n x 3, and its area), those on the lesser side of
    a plane that cuts through the shape touching none of it: a thing shaped from one picture is one body, and a
    part with air all round it is not of it (a mooring post came with its cap of snow hung a hand above its stump,
    and stood so beside the singer in every key of a harbour, 12-15). -> a mask of the faces to drop (none when
    there is no such plane, or neither side is clearly the lesser)."""
    import numpy as np
    lo, hi, area = np.asarray(lo, float), np.asarray(hi, float), np.asarray(area, float)
    drop = np.zeros(len(area), bool)
    for _ in range(4):                                  # (a second and third part, each in its turn)
        keep = ~drop
        if keep.sum() < 2:
            break
        best = None
        for ax in range(3):
            a, b = lo[keep, ax], hi[keep, ax]
            order = np.argsort(a)
            reach = np.maximum.accumulate(b[order])     # how far the faces so far reach along the axis
            gaps = a[order][1:] - reach[:-1]            # the air before each next face
            ext = float(b.max() - a.min()) or 1.0
            i = int(np.argmax(gaps)) if len(gaps) else -1
            if i >= 0 and gaps[i] > gap_k * ext and (best is None or gaps[i] / ext > best[0]):
                best = (gaps[i] / ext, ax, float(reach[i] + gaps[i] / 2))
        if best is None:
            break
        _, ax, cut = best
        low = keep & (hi[:, ax] < cut)
        high = keep & (lo[:, ax] > cut)
        tot = float(area[keep].sum()) or 1.0
        side = low if area[low].sum() <= area[high].sum() else high
        if float(area[side].sum()) / tot >= lesser:
            break
        drop |= side
    return drop
# --- one body end ---


# (a thing, not a place's land or a shell seen from inside it, which are in as many parts as they are)
if not SPEC.get("seen_from_inside") and SPEC.get("piece_kind") != "terrain" and SPEC.get("one_body", True):
    try:
        import numpy as _np1
        _me = ob.data
        _co = _np1.array([v.co[:] for v in _me.vertices])
        _fv = [list(p.vertices) for p in _me.polygons]
        if _fv:
            _lo = _np1.array([_co[f].min(0) for f in _fv])
            _hi = _np1.array([_co[f].max(0) for f in _fv])
            _ar = _np1.array([p.area for p in _me.polygons])
            _drop = lesser_side(_lo, _hi, _ar)
            if _drop.any():
                import bmesh as _bm1
                _b = _bm1.new()
                _b.from_mesh(_me)
                _b.faces.ensure_lookup_table()
                _bm1.ops.delete(_b, geom=[_b.faces[i] for i in _np1.nonzero(_drop)[0]], context="FACES")
                _b.to_mesh(_me)
                _b.free()
                _me.update()
                print(f"[img3d model] one body: {int(_drop.sum())} faces with air all round them removed "
                      f"({float(_ar[_drop].sum() / _ar.sum()):.0%} of the surface)")
    except Exception as _e1:                    # noqa: BLE001  (the shape as it came, rather than no shape)
        print(f"[img3d model] one body: not looked at ({type(_e1).__name__}: {_e1})")
yaw = SPEC.get("yaw_deg", 0)
if yaw == "auto":
    # the generator's front is not reliable for three-quarter drawings (a fireplace came out facing +X). The front
    # axis: the one whose extent ratio matches the spec's width:depth; the front side of it: the less flat end
    # (the back of furniture and architecture is a flat panel or a wall face)
    import numpy as np
    P = np.array([v.co[:] for v in ob.data.vertices])
    lo_, hi_ = P.min(0), P.max(0)
    ext = hi_ - lo_
    sw, sd = SPEC["size_m"][0], SPEC["size_m"][1]
    swap = (sw > sd * 1.15 and ext[0] < ext[1] * 0.87) or (sd > sw * 1.15 and ext[1] < ext[0] * 0.87)
    ax = 0 if swap else 1

    def flat(end):
        lim = (hi_[ax] - 0.02 * ext[ax]) if end > 0 else (lo_[ax] + 0.02 * ext[ax])
        return float(((P[:, ax] >= lim) if end > 0 else (P[:, ax] <= lim)).mean())
    front_end = 1 if flat(1) < flat(-1) else -1
    if abs(flat(1) - flat(-1)) < 0.004 and not swap:
        front_end = -1                     # no clear back: keep the generator's front (-Y)
    yaw = {(1, 1): -90, (1, -1): 90, (0, 1): 180, (0, -1): 0}[(1 if swap else 0, front_end)] if True else 0
    if ax == 1:
        yaw = 180 if front_end > 0 else 0
    print(f"[img3d model] auto yaw: front axis {'X' if swap else 'Y'}, front end {front_end:+d}, flat "
          f"+{flat(1):.3f} -{flat(-1):.3f} -> yaw {yaw}")
yaw = float(yaw)
ob.data.transform(Matrix.Rotation(math.radians(yaw), 4, "Z"))
zs = [v.co.z for v in ob.data.vertices]
h = max(zs) - min(zs)
want_h = float(SPEC.get("height_m") or SPEC["size_m"][2])
TINT_FROM_PCT = 50          # a made thing's colour is the middle of its picture's lighter half
TINT_GRAIN = 0.5           # ... each pixel keeping this much of its own colour's difference from the middle
TINT_MOST = 4.0             # a made thing's colours are moved toward its words' colour by at most this factor
FIT_K = (0.7, 1.6)          # how far a box of furniture is stretched or drawn in each way to its footprint
FLAT_K = 0.25               # a thing whose height is under this share of its footprint's longest side is flat
sz_ = [float(v) for v in SPEC.get("size_m") or [0, 0, 0]]
flat_ = not SPEC.get("longest_m") and len(sz_) >= 3 and sz_[2] < FLAT_K * max(sz_[:2]) and \
    (not SPEC.get("height_m") or float(SPEC["height_m"]) <= sz_[2] + 1e-6)
xs_, ys_ = [v.co.x for v in ob.data.vertices], [v.co.y for v in ob.data.vertices]
if flat_ and h > 0.5 * max(max(xs_) - min(xs_), max(ys_) - min(ys_)):
    # a flat thing the shape model made standing up (a rug drawn as it hangs: 0.8 m tall, 12-04) is laid down,
    # its face up
    thin_y = (max(ys_) - min(ys_)) <= (max(xs_) - min(xs_))     # (its face toward -Y, else toward -X)
    ob.data.transform(Matrix.Rotation(math.radians(-90), 4, "X") if thin_y else Matrix.Rotation(math.radians(90), 4, "Y"))
    zs = [v.co.z for v in ob.data.vertices]
    h = max(zs) - min(zs)
    xs_, ys_ = [v.co.x for v in ob.data.vertices], [v.co.y for v in ob.data.vertices]
    print(f"[img3d model] flat thing stood up: laid down, height now {h:.3f}")
span_ = max(max(xs_) - min(xs_), max(ys_) - min(ys_))
if SPEC.get("longest_m"):               # a thing sized by its longest side, whichever way up it came
    want_h = float(SPEC["longest_m"]) * h / max(h, span_)
elif flat_ and span_ > 0:
    # a flat thing (a rug, a sheaf of papers) by its footprint: by its 2 cm height, the shape model's few
    # centimetres of relief made a rug 3 cm across (12-04)
    want_h = max(sz_[:2]) * h / span_
BOX_MOST = 2.0              # a made thing's longest side is at most this many times its asked box's longest


def no_longer_than_asked(want_h, h, span, sz):
    """The height to scale a made thing to, so that no side of it is longer than BOX_MOST times the longest side it
    was asked at, whichever way up the shape model made it. (A hanging rigging rope, asked 0.23 by 0.23 by 2.66 m,
    was made lying; scaled by its height alone it was 30 m long and 2 m thick across a ship's deck, in front of
    the camera of every other shot, 12-15. Of the library's 1706 made things 4 were over twice their box; a group
    of people made as one thing is up to 1.8 times one person's.)"""
    most = BOX_MOST * max([float(v) for v in sz] or [0.0])
    long_ = max(h, span) * want_h / h
    return want_h * most / long_ if most > 0 and long_ > most else want_h


_wh = want_h if SPEC.get("longest_m") else no_longer_than_asked(want_h, h, span_, sz_)
if _wh < want_h:
    print(f"[img3d model] longer than it was asked: height {want_h:.3f} -> {_wh:.3f} m")
    want_h = _wh
ob.data.transform(Matrix.Scale(want_h / h, 4))
if flat_ and want_h > 2 * sz_[2]:
    # ... and no thicker than twice what it should be (a rug's drawn folds are no 20 cm of pile)
    ob.data.transform(Matrix.Scale(2 * sz_[2] / want_h, 4, (0.0, 0.0, 1.0)))
    want_h = 2 * sz_[2]
if SPEC.get("fit_box") and len(sz_) >= 2:
    # a box of a piece of furniture (a desk, a bookcase) stretched to the footprint it was made at, each way within
    # FIT_K: by its height alone, the study's "large writing desk" came out 1.04 m by 0.56, a small cabinet (12-04)
    xs_, ys_ = [v.co.x for v in ob.data.vertices], [v.co.y for v in ob.data.vertices]
    fk_ = SPEC.get("fit_k") or FIT_K
    fx = min(max(sz_[0] / max(max(xs_) - min(xs_), 1e-6), fk_[0]), fk_[1])
    fy = min(max(sz_[1] / max(max(ys_) - min(ys_), 1e-6), fk_[0]), fk_[1])
    ob.data.transform(Matrix.Diagonal((fx, fy, 1.0, 1.0)))
    print(f"[img3d model] fitted to its footprint: x {fx:.2f}, y {fy:.2f}")
ob.data.update()
# a cabin people sit inside is opened where they look out: the shape model closes a canopy with a solid skin, and from
# the seats nothing outside could be seen; the faces inside the spec's "sight_cut_m" box (asset frame, metres) go
cut = SPEC.get("sight_cut_m")
if cut:
    import bmesh as _bm
    b_ = _bm.new()
    b_.from_mesh(ob.data)
    # (the box is in the finished asset's frame: the middle of its footprint at the origin, standing on z = 0)
    cs = [v.co for v in b_.verts]
    off = [(min(c[0] for c in cs) + max(c[0] for c in cs)) / 2, (min(c[1] for c in cs) + max(c[1] for c in cs)) / 2,
           min(c[2] for c in cs)]
    gone = [f for f in b_.faces if all(cut[k][0] <= f.calc_center_median()[i] - off[i] <= cut[k][1]
                                       for i, k in enumerate("xyz"))]
    _bm.ops.delete(b_, geom=gone, context="FACES")
    b_.to_mesh(ob.data)
    b_.free()
    print(f"[img3d model] sight cut: {len(gone)} faces removed in {cut}")
# triangle budget
limit = int(SPEC.get("max_tris") or TIER_TRIS[SPEC.get("tier", "hero")] * 0.98)
tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
t_dec = 0.0
if tris > limit:
    t = time.time()
    md = ob.modifiers.new("dec", "DECIMATE")
    md.ratio = limit / tris
    md.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=md.name)
    t_dec = time.time() - t
import bmesh  # noqa: E402

bm = bmesh.new()
bm.from_mesh(ob.data)
# specks: a piece of the shape with almost none of its points, joined to nothing (the generator leaves a few; one of
# four points beside a helmet failed the whole object as a floating part)
bm.verts.ensure_lookup_table()
seen_, isl_ = set(), []
for v0 in bm.verts:
    if v0.index in seen_:
        continue
    stack, grp = [v0], []
    seen_.add(v0.index)
    while stack:
        v_ = stack.pop()
        grp.append(v_)
        for e_ in v_.link_edges:
            o_ = e_.other_vert(v_)
            if o_.index not in seen_:
                seen_.add(o_.index)
                stack.append(o_)
    isl_.append(grp)
if len(isl_) > 1:
    # (the shape comes in many pieces, one for each patch of its texture: a speck is a piece of a few points
    # whose box touches no other piece's, the harness's own measure of a floating part)
    import numpy as _np
    bx_ = [(_np.min([v_.co[:] for v_ in g_], 0), _np.max([v_.co[:] for v_ in g_], 0)) for g_ in isl_]
    eps_ = 0.002                                        # (2 mm: the mesh is at its finished size here)
    # (each small piece's box against all the others' at once: one against one, a tree of 25,000 pieces, a leaf
    # each, took nine minutes here, 12-27)
    lo_, hi_ = _np.array([b_[0] for b_ in bx_]), _np.array([b_[1] for b_ in bx_])

    def _alone(i_):
        t_ = _np.all(lo_[i_] <= hi_ + eps_, axis=1) & _np.all(lo_ <= hi_[i_] + eps_, axis=1)
        t_[i_] = False
        return not t_.any()
    gone_ = [v_ for i_, g_ in enumerate(isl_) if len(g_) <= SPECK_POINTS and _alone(i_) for v_ in g_]
    if gone_:
        bmesh.ops.delete(bm, geom=gone_, context="VERTS")
        print(f"[img3d model] {len(gone_)} points of specks removed ({len(isl_)} pieces in all)")
loose = [e for e in bm.edges if not e.link_faces]
bmesh.ops.delete(bm, geom=loose, context="EDGES")
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
if not SPEC.get("seen_from_inside"):                    # (a shell made to face inward keeps its own winding)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)   # the collapse can leave a face wound against its neighbours
bm.to_mesh(ob.data)
bm.free()
print(f"[img3d model] tris {tris} -> {sum(len(p.vertices) - 2 for p in ob.data.polygons)} (decimate {t_dec:.1f}s on "
      f"CPU); height {h:.3f} -> {want_h} m; yaw {yaw}")
# material: the port's colour, plus derived bump and roughness
src = None
for m in ob.data.materials:
    if m and m.use_nodes:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                src = n.image
                break
    if src:
        break
if src is None:
    raise RuntimeError("the .glb has no base-colour image")
def _lab(rgb):
    """sRGB (0-1, rows) -> CIE Lab (D65)."""
    import numpy as np
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]],
                       dtype=np.float32) / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def _srgb(lab):
    """CIE Lab (D65, rows) -> sRGB (0-1)."""
    import numpy as np
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    xyz = np.where(f > 0.2069, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    c = xyz @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]],
                       dtype=np.float32)
    c = np.clip(c, 0.0, None)
    return np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)


tint = SPEC.get("tint_rgb")
if tint and len(tint) == 3:
    # the colour its words name ("dark brown"): the picture's colours moved so their middle is that colour, each
    # pixel by the same factor per channel, its grain and detail kept, by at most TINT_MOST either way (the shape
    # model's textures come out paler and greyer than they were drawn: the study's dark oak bookcases were pale
    # grey, 12-04)
    import numpy as np
    src.colorspace_settings.name = "sRGB"   # (set after, it would load the picture again and lose the tint)
    px = np.empty(len(src.pixels), dtype=np.float32)
    src.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    seen = px[px[:, 3] > 0.5][:, :3]
    seen = seen[seen.sum(1) > 0.05] if len(seen) else seen
    if len(seen) > 64:
        # (its surfaces' colour: the lighter part of its picture, not the middle; the dark of a bookcase's insides
        # and the gaps between its books took the middle, and its pale frame was never darkened, 12-04)
        lum_ = seen @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        mid = np.median(seen[lum_ >= np.percentile(lum_, TINT_FROM_PCT)], axis=0)
        want = np.array([float(v) / 255.0 for v in tint], dtype=np.float32)   # (a byte image's pixels are sRGB)
        # (only darkened or deepened, never lightened: a texture already darker than the words, its median the dark
        # of a bookcase's insides, was lightened 1.7 times and stood pale; a desk lightened 2.2 times in its red
        # stood orange, 12-04)
        # in Lab: its lightness only darkened (as above), its hue and colourfulness those of the words, each pixel
        # keeping TINT_GRAIN of its own difference from the middle (a factor per channel can only darken: a red
        # bed meant grey stayed red, the study's grey bookcase meant mahogany stayed grey, 12-04)
        lab, mid_lab, want_lab = _lab(px[:, :3]), _lab(mid[None])[0], _lab(want[None])[0]
        kl = float(np.clip(want_lab[0] / max(mid_lab[0], 1e-3), 1.0 / TINT_MOST, 1.0))
        lab[:, 0] *= kl
        lab[:, 1:] = want_lab[1:] + (lab[:, 1:] - mid_lab[1:]) * TINT_GRAIN
        px[:, :3] = np.clip(_srgb(lab), 0.0, 1.0)
        src.pixels.foreach_set(px.ravel())
        src.pack()                          # (kept as tinted: an unpacked picture is read again from its file)
        print(f"[img3d model] tinted toward {list(tint)}: lightness x {kl:.2f}, ab {mid_lab[1:].round(1).tolist()} "
              f"-> {want_lab[1:].round(1).tolist()}")
m = bpy.data.materials.new(f"img3d_{aid}")
m.use_nodes = True
nt = m.node_tree
pr = nt.nodes["Principled BSDF"]
uv = nt.nodes.new("ShaderNodeUVMap")
uv.uv_map = ob.data.uv_layers[0].name
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = src
tx.image.colorspace_settings.name = "sRGB"
tx.interpolation = "Cubic"
nt.links.new(uv.outputs["UV"], tx.inputs["Vector"])
nt.links.new(tx.outputs["Color"], pr.inputs["Base Color"])
lum = nt.nodes.new("ShaderNodeRGBToBW")
nt.links.new(tx.outputs["Color"], lum.inputs["Color"])
lo, hi = SPEC.get("rough", [0.45, 0.8])
mr = nt.nodes.new("ShaderNodeMapRange")
mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.05, 0.6
mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = hi, lo
nt.links.new(lum.outputs["Val"], mr.inputs["Value"])
nt.links.new(mr.outputs["Result"], pr.inputs["Roughness"])
bump_m = float(SPEC.get("bump_m", 0.002 * want_h))
if bump_m > 0:
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Distance"].default_value = bump_m
    bp.inputs["Strength"].default_value = 1.0
    nt.links.new(lum.outputs["Val"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], pr.inputs["Normal"])
pr.inputs["Specular IOR Level"].default_value = 0.4
pr.inputs["Metallic"].default_value = 0.0
if SPEC.get("emit_texture"):            # a place's land and sky that give their own picture's light (img3d/shell_one.py)
    nt.links.new(tx.outputs["Color"], pr.inputs["Emission Color"])
    pr.inputs["Emission Strength"].default_value = float(SPEC["emit_texture"])
ob.data.materials.clear()
ob.data.materials.append(m)
for p in ob.data.polygons:
    p.material_index = 0
# regions (as models/from_views.py): faces whose texture colour (hsv) and place (box, 0..1 of the bounds) match get a
# real material instead: "glass" (transmissive; the harness exports it as glass), "emit" (a flame, coals: emissive in
# the region's colour x strength). The generator makes glass and flames solid and unlit; this gives them back.
regs = list(SPEC.get("regions") or [])
# a place's water (shell_one: "water_region", its faces by their own corner of the texture): the same picture, but
# smooth and bright to the light, so it shines where the land beside it does not (as the land's it lay matt, 11-18)
if isinstance(SPEC.get("water_region"), dict) and SPEC["water_region"].get("uv"):
    regs.append(dict(SPEC["water_region"], material="water"))
if regs:
    import colorsys
    import numpy as np
    W_, H_ = src.size
    pxa = np.empty(W_ * H_ * 4, np.float32)
    src.pixels.foreach_get(pxa)
    pxa = pxa.reshape(H_, W_, 4)
    me = ob.data
    uvl = me.uv_layers.active.data
    co = np.array([v.co[:] for v in me.vertices])
    lo, hi = co.min(0), co.max(0)
    for ri, r in enumerate(regs):
        mat = bpy.data.materials.new(f"{r.get('name', 'region')}_{aid}")
        mat.use_nodes = True
        bs = mat.node_tree.nodes["Principled BSDF"]
        c = r.get("color", [1.0, 0.8, 0.5])
        bs.inputs["Base Color"].default_value = (*c, 1.0)
        if r["material"] == "water":
            tw = mat.node_tree.nodes.new("ShaderNodeTexImage")
            tw.image = src
            mat.node_tree.links.new(tw.outputs["Color"], bs.inputs["Base Color"])
            bs.inputs["Roughness"].default_value = r.get("rough", 0.04)
            bs.inputs["Specular IOR Level"].default_value = 1.0
            bs.inputs["IOR"].default_value = 1.33
            if SPEC.get("emit_texture"):
                mat.node_tree.links.new(tw.outputs["Color"], bs.inputs["Emission Color"])
                bs.inputs["Emission Strength"].default_value = float(SPEC["emit_texture"]) * r.get("emit_share", 0.6)
        elif r["material"] == "glass":
            bs.inputs["Transmission Weight"].default_value = 1.0
            bs.inputs["Roughness"].default_value = r.get("rough", 0.05)
            bs.inputs["IOR"].default_value = r.get("ior", 1.5)
        else:
            bs.inputs["Emission Color"].default_value = (*r.get("glow", c), 1.0)
            bs.inputs["Emission Strength"].default_value = r.get("strength", 8.0)
        ob.data.materials.append(mat)
        k = len(ob.data.materials) - 1
        n = 0
        for p in me.polygons:
            u = np.mean([uvl[li].uv[:] for li in p.loop_indices], axis=0)
            rgb = pxa[min(H_ - 1, int(u[1] * H_)), min(W_ - 1, int(u[0] * W_)), :3]
            h, s_, v = colorsys.rgb_to_hsv(*rgb)
            ok = True
            if "uv" in r:
                ok = r["uv"][0] <= u[0] <= r["uv"][1] and r["uv"][2] <= u[1] <= r["uv"][3]
            if ok and "hsv" in r:
                (h0, h1), (s0, s1), (v0, v1) = r["hsv"]
                ok = (h0 <= h <= h1 or (h0 > h1 and (h >= h0 or h <= h1))) and s0 <= s_ <= s1 and v0 <= v <= v1
            if ok and "box" in r:
                cc = (np.array(p.center[:]) - lo) / np.maximum(hi - lo, 1e-6)
                b = r["box"]
                ok = b[0] <= cc[0] <= b[1] and b[2] <= cc[1] <= b[3] and b[4] <= cc[2] <= b[5]
            if ok:
                p.material_index = k
                n += 1
        print(f"[img3d model] region {r.get('name')}: {n} faces -> {r['material']}")
ob.name = f"img3d_{aid}"
print(f"[img3d model] done in {time.time() - t0:.1f}s")
