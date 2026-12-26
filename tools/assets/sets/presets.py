"""Material presets for set specs (stdlib). A spec material is {"preset": name, ...overrides}; resolve() turns it
into the UE master + parameters (set_materials.py). Colours are sRGB hex in the spec, linear in UE.

Overrides any preset accepts (all optional):
  color        "#rrggbb"   main colour (ColorA); ColorB is derived from it by `variation`
  color2       "#rrggbb"   second colour for the large-scale variation (instead of the derived one)
  variation    0..1        how different the derived ColorB is (lighter) from color
  roughness    [a, b]      roughness range of the large-scale variation
  metallic     0..1
  grime        0..1        how much of the surface carries dirt (0 clean .. 1 filthy)
  grime_color  "#rrggbb"
  grime_contrast  edge hardness of stains (1 soft wash .. 3 hard blotches; default 1.6)
  streaks      true/false  stretch the grime vertically (rain/drip streaks on walls)
  panel_m      [x, y, z]   joint grid in metres along set X, Y, Z (0 or null = no joints on that axis)
  joint_m      joint line width in metres
  feature_m    size in metres of the large colour patches
Glass: tint "#rrggbb", opacity 0..1, roughness. Emissive: color "#rrggbb", nits (luminance of the surface).
"""

PRESETS = {
    "worn_concrete": {"master": "surface", "color": "#77746e", "color2": "#97938a", "feature_m": 5.0,
                      "mottle": [0.9, 0.18], "grime": 0.35, "grime_color": "#3b3833", "grime_m": 2.5,
                      "roughness": [0.25, 0.85], "rough_m": 3.5, "grime_rough": 0.9, "panel_m": [6, 6, 0],
                      "joint_m": 0.012, "joint_darken": 0.35},
    "painted_steel": {"master": "surface", "color": "#5d5f5c", "variation": 0.12, "feature_m": 2.0,
                      "mottle": [0.9, 0.08], "grime": 0.3, "grime_color": "#2c2a26", "grime_m": 1.2, "streaks": True,
                      "roughness": [0.35, 0.6], "rough_m": 1.5, "grime_rough": 0.75, "panel_m": [0, 0, 0],
                      "joint_m": 0.008, "joint_darken": 0.5},
    "bare_steel": {"master": "surface", "color": "#7d8083", "variation": 0.15, "feature_m": 1.5, "metallic": 1.0,
                   "mottle": [0.8, 0.12], "grime": 0.25, "grime_color": "#3a3836", "grime_m": 0.8,
                   "roughness": [0.3, 0.55], "rough_m": 0.8, "grime_rough": 0.7, "panel_m": [0, 0, 0]},
    "galvanized_steel": {"master": "surface", "color": "#9a9d9f", "variation": 0.12, "feature_m": 0.6, "metallic": 1.0,
                         "mottle": [0.8, 0.12], "grime": 0.1, "grime_color": "#6d6e6c", "grime_m": 1.0,
                         "roughness": [0.3, 0.5], "rough_m": 0.5, "grime_rough": 0.6, "panel_m": [0, 0, 0]},
    "stainless_steel": {"master": "surface", "color": "#b9bcbe", "variation": 0.05, "feature_m": 1.0, "metallic": 1.0,
                        "mottle": [0.8, 0.04], "grime": 0.0, "roughness": [0.18, 0.28], "rough_m": 0.4,
                        "panel_m": [0, 0, 0]},
    "epoxy_floor": {"master": "surface", "color": "#e3e5e4", "color2": "#eceeed", "feature_m": 3.0,
                    "mottle": [0.8, 0.04], "grime": 0.08, "grime_color": "#b9bbba", "grime_m": 1.5,
                    "roughness": [0.06, 0.16], "rough_m": 2.0, "grime_rough": 0.3, "panel_m": [0, 0, 0]},
    "white_panel": {"master": "surface", "color": "#e8eaea", "variation": 0.03, "feature_m": 3.0,
                    "mottle": [0.8, 0.03], "grime": 0.04, "grime_color": "#c3c6c6", "grime_m": 1.5,
                    "roughness": [0.3, 0.4], "rough_m": 2.0, "grime_rough": 0.45, "panel_m": [1.2, 1.2, 0],
                    "joint_m": 0.006, "joint_darken": 0.6},
    "paint_line": {"master": "surface", "color": "#c79a1c", "variation": 0.1, "feature_m": 1.0,
                   "mottle": [0.6, 0.15], "grime": 0.45, "grime_color": "#4a443a", "grime_m": 0.6,
                   "roughness": [0.45, 0.75], "rough_m": 1.0, "grime_rough": 0.85, "panel_m": [0, 0, 0]},
    "rubber": {"master": "surface", "color": "#1e1f1f", "variation": 0.05, "feature_m": 1.0, "mottle": [0.6, 0.1],
               "grime": 0.1, "grime_color": "#3a3a38", "roughness": [0.75, 0.9], "panel_m": [0, 0, 0]},
    "plastic": {"master": "surface", "color": "#d8dada", "variation": 0.04, "feature_m": 1.0, "mottle": [0.6, 0.05],
                "grime": 0.05, "grime_color": "#a0a2a2", "roughness": [0.35, 0.45], "panel_m": [0, 0, 0]},
    # domestic interiors (same surface master: parameters only, no shader work)
    "painted_plaster": {"master": "surface", "color": "#cdc4a6", "variation": 0.05, "feature_m": 1.5,
                        "mottle": [0.5, 0.05], "grime": 0.12, "grime_color": "#8c8268", "grime_m": 1.2,
                        "grime_contrast": 1.2, "roughness": [0.75, 0.9], "rough_m": 1.0, "grime_rough": 0.9,
                        "panel_m": [0, 0, 0], "specular": 0.4},
    "painted_wood": {"master": "surface", "color": "#e4ddc9", "variation": 0.04, "feature_m": 0.8,
                     "mottle": [0.3, 0.04], "grime": 0.15, "grime_color": "#9b927c", "grime_m": 0.5,
                     "roughness": [0.3, 0.45], "rough_m": 0.6, "grime_rough": 0.6, "panel_m": [0, 0, 0]},
    "wood_floor": {"master": "surface", "color": "#5e3f26", "color2": "#7a5434", "feature_m": 0.35,
                   "mottle": [0.12, 0.12], "grime": 0.2, "grime_color": "#2e2015", "grime_m": 0.8,
                   "grime_contrast": 1.3, "roughness": [0.35, 0.6], "rough_m": 0.5, "grime_rough": 0.7,
                   "panel_m": [0.15, 1.8, 0], "joint_m": 0.003, "joint_darken": 0.45, "streaks": False},
    "dark_wood": {"master": "surface", "color": "#3d2416", "color2": "#57331d", "feature_m": 0.25,
                  "mottle": [0.08, 0.1], "grime": 0.1, "grime_color": "#1e130c", "grime_m": 0.6,
                  "roughness": [0.28, 0.45], "rough_m": 0.4, "grime_rough": 0.55, "panel_m": [0, 0, 0]},
    "fabric": {"master": "surface", "color": "#5b1e1c", "variation": 0.08, "feature_m": 0.4,
               "mottle": [0.05, 0.08], "grime": 0.05, "grime_color": "#2a0f0e", "roughness": [0.85, 0.95],
               "rough_m": 0.5, "panel_m": [0, 0, 0], "specular": 0.3},
    "brass": {"master": "surface", "color": "#b48a42", "variation": 0.1, "feature_m": 0.3, "metallic": 1.0,
              "mottle": [0.1, 0.08], "grime": 0.2, "grime_color": "#4a3a1e", "grime_m": 0.3,
              "roughness": [0.22, 0.4], "rough_m": 0.3, "grime_rough": 0.6, "panel_m": [0, 0, 0]},
    "glass": {"master": "glass", "tint": "#e6eceb", "opacity": 0.12, "roughness": 0.03},
    "frosted_glass": {"master": "glass", "tint": "#eef1f0", "opacity": 0.45, "roughness": 0.25},
    "emissive": {"master": "emissive", "color": "#ffffff", "nits": 8000.0},
    # a surface that wears a picture of itself, laid over it by where it is in the world: "texture" (a file that
    # tiles), "tile_m" (how wide one repeat of it is). A place's own surfaces as its drawn sheet shows them.
    "picture": {"master": "picture", "texture": "", "tile_m": 2.0},
    # a pane that shines with one picture, laid on it once by where the pane stands in the set: "texture" (the
    # picture, its left edge the pane's left as the room sees it), "nits" (how bright its white is), "u_axis" and
    # "u0" (the set's direction the picture runs along, metres, and where its left edge is on it), "width_m",
    # "top_m", "height_m". A window as its drawing shows it (world_parts.py room).
    "pane": {"master": "pane", "texture": "", "nits": 300.0, "u_axis": [1.0, 0.0, 0.0], "u0": 0.0, "width_m": 1.0,
             "top_m": 2.0, "height_m": 1.0},
}


def srgb_to_linear(h):
    h = h.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return [round(x, 5) for x in out]


# Custom-primitive-data layout: must match ue/set_materials.py CPD (vectors take 4 floats).
CPD = {
    "surface": {"ColorA": 0, "ColorB": 4, "GrimeColor": 8, "GrimeStretch": 12, "PanelSizeM": 16,
                "ColorScaleM": 20, "MottleScaleM": 21, "MottleAmount": 22, "GrimeAmount": 23, "GrimeScaleM": 24,
                "RoughA": 25, "RoughB": 26, "RoughScaleM": 27, "GrimeRough": 28, "JointWidthM": 29,
                "JointDarken": 30, "JointRough": 31, "Metallic": 32, "Specular": 33, "GrimeContrast": 34},
    "glass": {"Tint": 0, "Opacity": 4, "Roughness": 5, "Specular": 6},
    "emissive": {"Color": 0, "Intensity": 4},
}


def resolve(m):
    r = _resolve(m)
    if r["master"] in ("picture", "pane"):   # (its look is a picture and a few numbers: an instance, no primitive data)
        r["cpd"] = []
        return r
    lay = CPD[r["master"]]
    n = max(i + (4 if k in r.get("vectors", {}) else 1) for k, i in lay.items())
    f = [0.0] * n
    for k, v in r.get("vectors", {}).items():
        f[lay[k]:lay[k] + 3] = [float(x) for x in v]
        f[lay[k] + 3] = 1.0
    for k, v in r.get("scalars", {}).items():
        f[lay[k]] = float(v)
    r["cpd"] = [round(x, 6) for x in f]
    return r


def _resolve(m):
    if m.get("preset") not in PRESETS:
        raise ValueError(f"unknown material preset {m.get('preset')!r}; known: {sorted(PRESETS)}")
    p = dict(PRESETS[m["preset"]])
    p.update({k: v for k, v in m.items() if k != "preset"})
    if p["master"] == "picture":
        if not p.get("texture"):
            raise ValueError("a picture material needs its \"texture\" file")
        r = {"master": "picture", "texture": str(p["texture"]), "tile_m": float(p.get("tile_m") or 2.0)}
        if p.get("mix") is not None:     # (a seamless tile is worn as it is drawn: ue/set_materials.py PICTURE_MIX)
            r["mix"] = float(p["mix"])
        return r
    if p["master"] == "pane":
        if not p.get("texture"):
            raise ValueError("a pane material needs its \"texture\" file")
        return {"master": "pane", "texture": str(p["texture"]), "nits": float(p.get("nits") or 300.0),
                "u_axis": [float(v) for v in p["u_axis"]], "u0": float(p["u0"]), "width_m": float(p["width_m"]),
                "top_m": float(p["top_m"]), "height_m": float(p["height_m"])}
    if p["master"] == "glass":
        return {"master": "glass", "vectors": {"Tint": srgb_to_linear(p["tint"])},
                "scalars": {"Opacity": p["opacity"], "Roughness": p["roughness"], "Specular": p.get("specular", 0.5)}}
    if p["master"] == "emissive":
        return {"master": "emissive", "vectors": {"Color": srgb_to_linear(p["color"])},
                "scalars": {"Intensity": p["nits"]}}
    a = srgb_to_linear(p["color"])
    if "color2" in p and "variation" not in m:
        b = srgb_to_linear(p["color2"])
    else:
        v = p.get("variation", 0.1)
        b = [min(1.0, c * (1 + v * 2.5)) for c in a]
    panel = [x if x else 1000.0 for x in p.get("panel_m", [0, 0, 0])]
    stretch = [1.0, 1.0, 0.12] if p.get("streaks") else [1.0, 1.0, 1.0]
    mot = p.get("mottle", [0.8, 0.08])
    return {"master": "surface",
            "vectors": {"ColorA": a, "ColorB": b, "GrimeColor": srgb_to_linear(p.get("grime_color", "#333333")),
                        "GrimeStretch": stretch, "PanelSizeM": panel},
            "scalars": {"ColorScaleM": p.get("feature_m", 3.0), "MottleScaleM": mot[0], "MottleAmount": mot[1],
                        "GrimeAmount": p.get("grime", 0.2), "GrimeScaleM": p.get("grime_m", 1.5),
                        "RoughA": p["roughness"][0], "RoughB": p["roughness"][1], "RoughScaleM": p.get("rough_m", 2.0),
                        "GrimeRough": p.get("grime_rough", 0.8), "JointWidthM": p.get("joint_m", 0.01),
                        "JointDarken": p.get("joint_darken", 0.5), "JointRough": p.get("joint_rough", 0.9),
                        "Metallic": p.get("metallic", 0.0), "Specular": p.get("specular", 0.5),
                        "GrimeContrast": p.get("grime_contrast", 1.6)}}
