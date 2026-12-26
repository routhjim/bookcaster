"""UE side: the set builder's master materials and per-set material instances.

Masters (made once per project under /Game/Sets/_Shared/, rebuilt when MASTER_VERSION changes):
  M_SetSurface  opaque, world-aligned procedural: two-colour large-scale variation, grime (optionally stretched
                vertically into streaks), roughness variation, panel/slab joints on a world grid (darker, rougher
                lines on every face, whatever its orientation). No textures, no UVs: a scaled cube and a 60 m wall
                read the same, and nothing stretches.
  M_SetGlass    translucent, surface-lit, see-through glass (tint, opacity, roughness).
  M_SetEmissive unlit light source surface (colour x intensity in nits).
Instances: /Game/Sets/<set_id>/Materials/MI_<name>, parameters from the resolved spec (build_set.py).
"""

import unreal

EAL = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
AT = unreal.AssetToolsHelpers.get_asset_tools()
SHARED = "/Game/Sets/_Shared"
MASTER_VERSION = 10
PICTURE_MIX = 0.5               # a picture's own second reading, larger and aslant, mixed in this much: a cut patch's
#                                 repeat no longer shows as a grid of itself. (12-26: mixed into a wall drawn as a
#                                 seamless tile of rubble stone it left no stone: the stable stood in brown blotches)

# Every parameter reads Custom Primitive Data (per mesh component, saved in the level), so one master serves all
# sets and a new look never compiles a shader. Indices (floats): vectors take 4 slots (RGBA).
CPD = {
    "surface": {"ColorA": 0, "ColorB": 4, "GrimeColor": 8, "GrimeStretch": 12, "PanelSizeM": 16,
                "ColorScaleM": 20, "MottleScaleM": 21, "MottleAmount": 22, "GrimeAmount": 23, "GrimeScaleM": 24,
                "RoughA": 25, "RoughB": 26, "RoughScaleM": 27, "GrimeRough": 28, "JointWidthM": 29,
                "JointDarken": 30, "JointRough": 31, "Metallic": 32, "Specular": 33, "GrimeContrast": 34},
    "glass": {"Tint": 0, "Opacity": 4, "Roughness": 5, "Specular": 6},
    "emissive": {"Color": 0, "Intensity": 4},
}
_CUR = {"master": None}


def _expr(m, cls, x, y, **props):
    e = MEL.create_material_expression(m, cls, x, y)
    for k, v in props.items():
        e.set_editor_property(k, v)
    return e


def _link(a, b, inp, out=""):
    if not MEL.connect_material_expressions(a, out, b, inp):     # returns False on a wrong pin name: fail loudly
        raise RuntimeError(f"material link failed: {a.get_class().get_name()} -> {b.get_class().get_name()}.{inp!r}")


def _bin(m, cls, a, b, x, y, ia="A", ib="B"):
    e = _expr(m, cls, x, y)
    _link(a, e, ia)
    _link(b, e, ib)
    return e


def _scalar(m, name, v, x, y):
    return _expr(m, unreal.MaterialExpressionScalarParameter, x, y, parameter_name=name, default_value=v,
                 use_custom_primitive_data=True, primitive_data_index=CPD[_CUR["master"]][name])


def _vector(m, name, rgb, x, y):
    e = _expr(m, unreal.MaterialExpressionVectorParameter, x, y, parameter_name=name,
              default_value=unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0),
              use_custom_primitive_data=True, primitive_data_index=CPD[_CUR["master"]][name])
    if name in ("Tint", "ColorA", "ColorB", "GrimeColor", "Color", "GrimeStretch", "PanelSizeM"):
        rgb_ = _expr(m, unreal.MaterialExpressionComponentMask, x + 150, y, r=True, g=True, b=True, a=False)
        _link(e, rgb_, "")
        return rgb_
    return e


def _mask(m, src, ch, x, y):          # (one channel of a vector)
    e = _expr(m, unreal.MaterialExpressionComponentMask, x, y, r=ch == "r", g=ch == "g", b=ch == "b", a=False)
    _link(src, e, "")
    return e


def _noise(m, pos, levels, x, y):
    e = _expr(m, unreal.MaterialExpressionNoise, x, y, scale=1.0, levels=levels, output_min=0.0, output_max=1.0,
              noise_function=unreal.NoiseFunction.NOISEFUNCTION_GRADIENT_ALU, quality=1)
    _link(pos, e, "")          # the first pin ("World Position" in 5.8; the name "Position" does not connect)
    return e


def _new_material(name):
    path = f"{SHARED}/{name}"
    if EAL.does_asset_exist(path):
        m = EAL.load_asset(path)
        if EAL.get_metadata_tag(m, "set_master_version") == str(MASTER_VERSION):
            return m, False
        MEL.delete_all_material_expressions(m)
        return m, True
    if not EAL.does_directory_exist(SHARED):
        EAL.make_directory(SHARED)
    return AT.create_asset(name, SHARED, unreal.Material, unreal.MaterialFactoryNew()), True


def _finish(m):
    MEL.layout_material_expressions(m)
    MEL.recompile_material(m)
    EAL.set_metadata_tag(m, "set_master_version", str(MASTER_VERSION))
    EAL.save_loaded_asset(m)


def master_surface():
    _CUR["master"] = "surface"
    m, fresh = _new_material("M_SetSurface")
    if not fresh:
        return m
    wp = _expr(m, unreal.MaterialExpressionWorldPosition, -2400, 0)
    to_m = _expr(m, unreal.MaterialExpressionConstant, -2400, 120, r=0.01)
    pm = _bin(m, unreal.MaterialExpressionMultiply, wp, to_m, -2200, 0)              # metres
    # large colour variation
    cscale = _scalar(m, "ColorScaleM", 4.0, -2200, 200)
    p1 = _bin(m, unreal.MaterialExpressionDivide, pm, cscale, -2000, 100)
    n1 = _noise(m, p1, 5, -1800, 100)
    ca = _vector(m, "ColorA", (0.2, 0.2, 0.2), -1800, -200)
    cb = _vector(m, "ColorB", (0.3, 0.3, 0.3), -1800, -100)
    base = _expr(m, unreal.MaterialExpressionLinearInterpolate, -1500, -100)
    _link(ca, base, "A"); _link(cb, base, "B"); _link(n1, base, "Alpha")
    # fine mottle: multiplies the colour by 1 +- MottleAmount
    mscale = _scalar(m, "MottleScaleM", 0.25, -2200, 300)
    p3 = _bin(m, unreal.MaterialExpressionDivide, pm, mscale, -2000, 300)
    n3 = _noise(m, p3, 3, -1800, 300)
    mamt = _scalar(m, "MottleAmount", 0.15, -1800, 450)
    half = _expr(m, unreal.MaterialExpressionConstant, -1800, 520, r=0.5)
    n3c = _bin(m, unreal.MaterialExpressionSubtract, n3, half, -1600, 300)
    n3s = _bin(m, unreal.MaterialExpressionMultiply, n3c, mamt, -1450, 300)
    one = _expr(m, unreal.MaterialExpressionConstant, -1450, 450, r=1.0)
    mott = _bin(m, unreal.MaterialExpressionAdd, n3s, one, -1300, 300)
    base2 = _bin(m, unreal.MaterialExpressionMultiply, base, mott, -1200, -100)
    # grime: noise on position stretched in Z (streaks), thresholded by GrimeAmount
    gstretch = _vector(m, "GrimeStretch", (1.0, 1.0, 1.0), -2200, 600)
    gscale = _scalar(m, "GrimeScaleM", 1.5, -2200, 700)
    pg = _bin(m, unreal.MaterialExpressionMultiply, pm, gstretch, -2000, 600)
    pg2 = _bin(m, unreal.MaterialExpressionDivide, pg, gscale, -1850, 600)
    ng = _noise(m, pg2, 4, -1700, 600)
    gamt = _scalar(m, "GrimeAmount", 0.3, -1700, 760)
    gthr = _bin(m, unreal.MaterialExpressionAdd, ng, gamt, -1500, 600)              # ng + amt - 1, x3, saturate
    gthr2 = _bin(m, unreal.MaterialExpressionSubtract, gthr, one, -1350, 600)
    three = _scalar(m, "GrimeContrast", 2.0, -1350, 720)          # edge hardness of stains
    gmul = _bin(m, unreal.MaterialExpressionMultiply, gthr2, three, -1200, 600)
    gmask = _expr(m, unreal.MaterialExpressionSaturate, -1050, 600)
    _link(gmul, gmask, "")
    gcol = _vector(m, "GrimeColor", (0.05, 0.045, 0.04), -1050, 450)
    col = _expr(m, unreal.MaterialExpressionLinearInterpolate, -900, -100)
    _link(base2, col, "A"); _link(gcol, col, "B"); _link(gmask, col, "Alpha")
    # roughness variation
    rscale = _scalar(m, "RoughScaleM", 3.0, -2200, 900)
    p2 = _bin(m, unreal.MaterialExpressionDivide, pm, rscale, -2000, 900)
    n2 = _noise(m, p2, 4, -1800, 900)
    ra = _scalar(m, "RoughA", 0.4, -1800, 1050)
    rb = _scalar(m, "RoughB", 0.8, -1800, 1120)
    rough = _expr(m, unreal.MaterialExpressionLinearInterpolate, -1500, 900)
    _link(ra, rough, "A"); _link(rb, rough, "B"); _link(n2, rough, "Alpha")
    grough = _scalar(m, "GrimeRough", 0.85, -1500, 1050)
    rough2 = _expr(m, unreal.MaterialExpressionLinearInterpolate, -1300, 900)
    _link(rough, rough2, "A"); _link(grough, rough2, "B"); _link(gmask, rough2, "Alpha")
    # joints: per axis, distance to the nearest grid line, weighted by how much the face runs along that axis
    psize = _vector(m, "PanelSizeM", (1000.0, 1000.0, 1000.0), -2200, 1300)
    pd = _bin(m, unreal.MaterialExpressionDivide, pm, psize, -1850, 1350)
    # joints sit half a panel off the origin: an axis without joints (panel 1000 m) then never draws its one
    # line, which otherwise ran through the set's origin (x = 0, y = 0) on every surface
    halfc = _expr(m, unreal.MaterialExpressionConstant, -1850, 1450, r=0.5)
    pdh = _bin(m, unreal.MaterialExpressionAdd, pd, halfc, -1775, 1350)
    fr = _expr(m, unreal.MaterialExpressionFrac, -1700, 1350)
    _link(pdh, fr, "")
    fr1 = _bin(m, unreal.MaterialExpressionSubtract, one, fr, -1550, 1450)
    fmin = _bin(m, unreal.MaterialExpressionMin, fr, fr1, -1400, 1350)
    dist = _bin(m, unreal.MaterialExpressionMultiply, fmin, psize, -1250, 1350)      # metres to the joint
    jw = _scalar(m, "JointWidthM", 0.01, -1250, 1500)
    dn = _bin(m, unreal.MaterialExpressionDivide, dist, jw, -1100, 1350)
    dsat = _expr(m, unreal.MaterialExpressionSaturate, -950, 1350)
    _link(dn, dsat, "")
    jv = _bin(m, unreal.MaterialExpressionSubtract, one, dsat, -800, 1350)
    nrm = _expr(m, unreal.MaterialExpressionVertexNormalWS, -1100, 1600)
    nab = _expr(m, unreal.MaterialExpressionAbs, -950, 1600)
    _link(nrm, nab, "")
    nw = _bin(m, unreal.MaterialExpressionSubtract, one, nab, -800, 1600)
    jvw = _bin(m, unreal.MaterialExpressionMultiply, jv, nw, -650, 1450)
    jx, jy, jz = (_mask(m, jvw, c, -500, 1400 + 80 * i) for i, c in enumerate("rgb"))
    jxy = _bin(m, unreal.MaterialExpressionMax, jx, jy, -350, 1420)
    joint = _bin(m, unreal.MaterialExpressionMax, jxy, jz, -200, 1450)
    jdark = _scalar(m, "JointDarken", 0.5, -350, 1600)
    jcol = _bin(m, unreal.MaterialExpressionMultiply, col, jdark, -350, -50)
    col2 = _expr(m, unreal.MaterialExpressionLinearInterpolate, -150, -100)
    _link(col, col2, "A"); _link(jcol, col2, "B"); _link(joint, col2, "Alpha")
    jrough = _scalar(m, "JointRough", 0.9, -200, 1700)
    rough3 = _expr(m, unreal.MaterialExpressionLinearInterpolate, -150, 900)
    _link(rough2, rough3, "A"); _link(jrough, rough3, "B"); _link(joint, rough3, "Alpha")
    metal = _scalar(m, "Metallic", 0.0, -150, 700)
    spec = _scalar(m, "Specular", 0.5, -150, 780)
    MEL.connect_material_property(col2, "", unreal.MaterialProperty.MP_BASE_COLOR)
    MEL.connect_material_property(rough3, "", unreal.MaterialProperty.MP_ROUGHNESS)
    MEL.connect_material_property(metal, "", unreal.MaterialProperty.MP_METALLIC)
    MEL.connect_material_property(spec, "", unreal.MaterialProperty.MP_SPECULAR)
    _finish(m)
    return m


def master_glass():
    _CUR["master"] = "glass"
    m, fresh = _new_material("M_SetGlass")
    if not fresh:
        return m
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    m.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE)
    m.set_editor_property("two_sided", True)
    tint = _vector(m, "Tint", (0.8, 0.85, 0.85), -600, 0)
    op = _scalar(m, "Opacity", 0.15, -600, 150)
    ro = _scalar(m, "Roughness", 0.05, -600, 250)
    sp = _scalar(m, "Specular", 0.5, -600, 350)
    MEL.connect_material_property(tint, "", unreal.MaterialProperty.MP_BASE_COLOR)
    MEL.connect_material_property(op, "", unreal.MaterialProperty.MP_OPACITY)
    MEL.connect_material_property(ro, "", unreal.MaterialProperty.MP_ROUGHNESS)
    MEL.connect_material_property(sp, "", unreal.MaterialProperty.MP_SPECULAR)
    _finish(m)
    return m


def master_emissive():
    _CUR["master"] = "emissive"
    m, fresh = _new_material("M_SetEmissive")
    if not fresh:
        return m
    m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    c = _vector(m, "Color", (1, 1, 1), -600, 0)
    i = _scalar(m, "Intensity", 1000.0, -600, 150)
    e = _bin(m, unreal.MaterialExpressionMultiply, c, i, -300, 0)
    MEL.connect_material_property(e, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    _finish(m)
    return m


def _link_any(a, b, names, out=""):
    for n in names:
        if MEL.connect_material_expressions(a, out, b, n):
            return
    raise RuntimeError(f"material link failed: {a.get_class().get_name()} -> {b.get_class().get_name()}.{names!r}")


def master_picture():
    """A surface that wears a picture, laid over it by its place in the world (three flat projections, each on the
    faces that look its way): a scaled cube and a long wall wear it at the same size, nothing stretches. "Tex",
    "TileM" (metres to one repeat) and "Mix" (how much of the picture read again larger is mixed in, to break a cut
    patch's repeat; 0 for a surface drawn as a seamless tile, whose stones, boards and joints are its look) are set
    on an instance per picture."""
    _CUR["master"] = "picture"
    m, fresh = _new_material("M_SetPicture")
    if not fresh:
        return m
    wp = _expr(m, unreal.MaterialExpressionWorldPosition, -2000, 0)
    to_m = _expr(m, unreal.MaterialExpressionConstant, -2000, 120, r=0.01)
    pm = _bin(m, unreal.MaterialExpressionMultiply, wp, to_m, -1800, 0)
    tile = _expr(m, unreal.MaterialExpressionScalarParameter, -1800, 150, parameter_name="TileM", default_value=2.0)
    p = _bin(m, unreal.MaterialExpressionDivide, pm, tile, -1600, 0)
    nrm = _expr(m, unreal.MaterialExpressionVertexNormalWS, -1600, 500)
    nab = _expr(m, unreal.MaterialExpressionAbs, -1450, 500)
    _link(nrm, nab, "")
    big = _expr(m, unreal.MaterialExpressionConstant2Vector, -1600, 300, r=0.31, g=0.37)
    half = _expr(m, unreal.MaterialExpressionScalarParameter, -1300, 700, parameter_name="Mix", default_value=PICTURE_MIX)
    total = None
    for i, (chans, facing) in enumerate(((("r", "g"), "b"), (("r", "b"), "g"), (("g", "b"), "r"))):
        uv = _expr(m, unreal.MaterialExpressionComponentMask, -1400, i * 220, r="r" in chans, g="g" in chans,
                   b="b" in chans, a=False)
        _link(p, uv, "")
        s1 = _expr(m, unreal.MaterialExpressionTextureSampleParameter2D, -1150, i * 220, parameter_name="Tex")
        _link_any(uv, s1, ("UVs", "Coordinates"))
        # (the same picture read again larger and aslant, mixed in: one repeat no longer shows as a grid of itself)
        uv2 = _bin(m, unreal.MaterialExpressionMultiply, uv, big, -1300, i * 220 + 110)
        s2 = _expr(m, unreal.MaterialExpressionTextureSampleParameter2D, -1150, i * 220 + 110, parameter_name="Tex")
        _link_any(uv2, s2, ("UVs", "Coordinates"))
        s = _expr(m, unreal.MaterialExpressionLinearInterpolate, -1000, i * 220)
        _link_any(s1, s, ("A",), "RGB")
        _link_any(s2, s, ("B",), "RGB")
        _link(half, s, "Alpha")
        w = _mask(m, nab, facing, -1150, 720 + i * 90)
        part = _expr(m, unreal.MaterialExpressionMultiply, -850, i * 220)
        _link(s, part, "A")
        _link(w, part, "B")
        if total is None:
            total = part
        else:
            total = _bin(m, unreal.MaterialExpressionAdd, total, part, -600 + i * 100, 100)
    rough = _expr(m, unreal.MaterialExpressionConstant, -400, 400, r=0.9)
    MEL.connect_material_property(total, "", unreal.MaterialProperty.MP_BASE_COLOR)
    MEL.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    _finish(m)
    return m


def master_pane():
    """A pane that shines with one picture, laid on it once by its place in the world: across it along "UAxis"
    (metres) from "U0" over "Width", down it from "Top" over "Height"; "Intensity" its white's nits. Unlit: a
    window's own light. Set on an instance per pane."""
    _CUR["master"] = "pane"
    m, fresh = _new_material("M_SetPane")
    if not fresh:
        return m
    m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    wp = _expr(m, unreal.MaterialExpressionWorldPosition, -2000, 0)
    to_m = _expr(m, unreal.MaterialExpressionConstant, -2000, 120, r=0.01)
    pm = _bin(m, unreal.MaterialExpressionMultiply, wp, to_m, -1800, 0)
    ax4 = _expr(m, unreal.MaterialExpressionVectorParameter, -1800, 200, parameter_name="UAxis",
                default_value=unreal.LinearColor(1.0, 0.0, 0.0, 1.0))
    ax = _expr(m, unreal.MaterialExpressionComponentMask, -1650, 200, r=True, g=True, b=True, a=False)
    _link(ax4, ax, "")
    along = _bin(m, unreal.MaterialExpressionDotProduct, pm, ax, -1500, 0)
    u0 = _expr(m, unreal.MaterialExpressionScalarParameter, -1500, 150, parameter_name="U0", default_value=0.0)
    wd = _expr(m, unreal.MaterialExpressionScalarParameter, -1500, 250, parameter_name="Width", default_value=1.0)
    u = _bin(m, unreal.MaterialExpressionDivide, _bin(m, unreal.MaterialExpressionSubtract, along, u0, -1300, 0), wd,
             -1150, 0)
    pz = _expr(m, unreal.MaterialExpressionComponentMask, -1650, 400, r=False, g=False, b=True, a=False)
    _link(pm, pz, "")
    top = _expr(m, unreal.MaterialExpressionScalarParameter, -1500, 400, parameter_name="Top", default_value=2.0)
    hg = _expr(m, unreal.MaterialExpressionScalarParameter, -1500, 500, parameter_name="Height", default_value=1.0)
    v = _bin(m, unreal.MaterialExpressionDivide, _bin(m, unreal.MaterialExpressionSubtract, top, pz, -1300, 400), hg,
             -1150, 400)
    uv = _bin(m, unreal.MaterialExpressionAppendVector, u, v, -1000, 200)
    tex = _expr(m, unreal.MaterialExpressionTextureSampleParameter2D, -850, 200, parameter_name="Tex")
    _link_any(uv, tex, ("UVs", "Coordinates"))
    it = _expr(m, unreal.MaterialExpressionScalarParameter, -850, 450, parameter_name="Intensity", default_value=300.0)
    e = _expr(m, unreal.MaterialExpressionMultiply, -600, 200)
    _link_any(tex, e, ("A",), "RGB")
    _link(it, e, "B")
    MEL.connect_material_property(e, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    _finish(m)
    return m


def pane_instance(set_id, name, master, mat):
    """The instance of the pane master for one pane: its picture brought in as the set's own texture, and where
    the pane stands (presets.py "pane"; the set's metres and y turned to the engine's)."""
    mi = picture_instance(set_id, name, master, mat["texture"], 1.0, tile=False)
    ax = mat["u_axis"]
    MEL.set_material_instance_vector_parameter_value(mi, "UAxis", unreal.LinearColor(float(ax[0]), -float(ax[1]), 0.0, 1.0))
    for k, v in (("U0", mat["u0"]), ("Width", mat["width_m"]), ("Top", mat["top_m"]), ("Height", mat["height_m"]),
                 ("Intensity", mat["nits"])):
        MEL.set_material_instance_scalar_parameter_value(mi, k, float(v))
    MEL.update_material_instance(mi)
    EAL.save_loaded_asset(mi)
    return mi


def picture_instance(set_id, name, master, texture_file, tile_m, tile=True, mix=PICTURE_MIX):
    """The instance of the picture master that wears one picture: the file brought in as the set's own texture."""
    base = f"/Game/Sets/{set_id}"
    safe = "".join(c if c.isalnum() else "_" for c in name)
    task = unreal.AssetImportTask()
    task.filename = texture_file
    task.destination_path = f"{base}/Textures"
    task.destination_name = f"T_{safe}"
    task.replace_existing = True
    task.automated = True
    task.save = True
    AT.import_asset_tasks([task])
    tex = EAL.load_asset(f"{base}/Textures/T_{safe}")
    if tex is None:
        raise RuntimeError(f"the picture {texture_file} was not brought in for {name}")
    path = f"{base}/Materials/MI_{safe}"
    mi = EAL.load_asset(path) if EAL.does_asset_exist(path) else AT.create_asset(
        f"MI_{safe}", f"{base}/Materials", unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mi.set_editor_property("parent", master)
    MEL.set_material_instance_texture_parameter_value(mi, "Tex", tex)
    if tile:
        MEL.set_material_instance_scalar_parameter_value(mi, "TileM", float(tile_m))
        MEL.set_material_instance_scalar_parameter_value(mi, "Mix", float(mix))
    MEL.update_material_instance(mi)
    EAL.save_loaded_asset(mi)
    return mi


MASTERS = {"surface": master_surface, "glass": master_glass, "emissive": master_emissive, "picture": master_picture,
           "pane": master_pane}


def masters():
    """The three masters (built once per project; MASTER_VERSION bumps rebuild them)."""
    return {k: f() for k, f in MASTERS.items()}


def apply_cpd(comp, floats):
    """Write a material's parameter floats (presets.resolve -> "cpd") into a component's saved custom primitive
    data, four at a time."""
    for i in range(0, len(floats), 4):
        q = list(floats[i:i + 4]) + [0.0] * (4 - len(floats[i:i + 4]))
        comp.set_default_custom_primitive_data_vector4(i, unreal.Vector4(q[0], q[1], q[2], q[3]))
