"""12-04: the shape model made the study's rug standing up (0.8 m tall), and the model script scaled it by its 2 cm
height: 2.4 cm across. A flat thing made upright is laid down and sized by its footprint. Needs Blender (skipped
without it). Run: python tools/tests/test_flat_model_1204.py"""
import subprocess
import sys
import tempfile
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A))
import config as C  # noqa: E402

if not Path(C.BLENDER).exists():
    print("skipped: no Blender")
    sys.exit(0)
d = Path(tempfile.mkdtemp())
script = d / "run.py"
script.write_text(f'''
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1)
o = bpy.context.active_object
o.scale = (1.0, 0.05, 0.8)                     # a rug drawn as it hangs: wide, thin, tall
bpy.ops.object.transform_apply(scale=True)
bpy.ops.export_scene.gltf(filepath="{d}/slab.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)
SPEC = {{"id": "t", "source_glb": "{d}/slab.glb", "size_m": [2.4, 1.6, 0.02], "height_m": 0.02, "tier": "mid",
        "yaw_deg": 0}}
src = open("{A}/img3d/model_img3d.py").read()
exec(compile(src[:src.index("# triangle budget")], "model_img3d", "exec"), {{"SPEC": SPEC, "__name__": "m"}})
ob = [o for o in bpy.data.objects if o.type == "MESH"][0]
vs = [v.co for v in ob.data.vertices]
print("DIMS", *[round(max(v[i] for v in vs) - min(v[i] for v in vs), 3) for i in range(3)])
# a desk shaped too narrow for its height: stretched to its footprint, within bounds, its height kept
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1)
o = bpy.context.active_object
o.scale = (1.04, 0.56, 0.76)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.export_scene.gltf(filepath="{d}/desk.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)
SPEC = {{"id": "d", "source_glb": "{d}/desk.glb", "size_m": [1.5, 0.8, 0.75], "height_m": 0.75, "tier": "mid",
        "yaw_deg": 0, "fit_box": True}}
exec(compile(src[:src.index("# triangle budget")], "model_img3d", "exec"), {{"SPEC": SPEC, "__name__": "m"}})
ob = [o for o in bpy.data.objects if o.type == "MESH"][0]
vs = [v.co for v in ob.data.vertices]
print("DESK", *[round(max(v[i] for v in vs) - min(v[i] for v in vs), 3) for i in range(3)])
# a pale thing its words call dark brown: its texture's middle moved to that colour
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1)
o = bpy.context.active_object
bpy.ops.object.transform_apply(scale=True)
o.data.uv_layers.new(name="UVMap")
img = bpy.data.images.new("pale", 16, 16)
img.pixels = [0.8, 0.8, 0.78, 1.0] * 256
img.filepath_raw = "{d}/pale.png"
img.file_format = "PNG"
img.save()
mt = bpy.data.materials.new("m"); mt.use_nodes = True
tn = mt.node_tree.nodes.new("ShaderNodeTexImage"); tn.image = img
mt.node_tree.links.new(tn.outputs["Color"], mt.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
o.data.materials.append(mt)
bpy.ops.export_scene.gltf(filepath="{d}/pale.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)
SPEC = {{"id": "t2", "source_glb": "{d}/pale.glb", "size_m": [1, 1, 1], "height_m": 1.0, "tier": "mid", "yaw_deg": 0,
        "tint_rgb": [90, 60, 40]}}
src2 = src[:src.index("lum = nt.nodes.new")]
exec(compile(src2, "model_img3d", "exec"), {{"SPEC": SPEC, "__name__": "m"}})
im2 = next(n.image for n in bpy.data.materials["img3d_t2"].node_tree.nodes if n.type == "TEX_IMAGE")
print("TINT", *[round(v * 255) for v in im2.pixels[:3]])
''')
out = subprocess.run([str(C.BLENDER), "-b", "--factory-startup", "--python", str(script)], capture_output=True,
                     text=True, timeout=300).stdout
line = next(ln for ln in out.splitlines() if ln.startswith("DIMS"))
x, y, z = (float(v) for v in line.split()[1:])
assert abs(x - 2.4) < 1e-3 and y > 1.0 and z <= 0.04 + 1e-6, line      # (laid down, its long side 2.4 m, 4 cm thick)
desk = next(ln for ln in out.splitlines() if ln.startswith("DESK"))
x, y, z = (float(v) for v in desk.split()[1:])
assert abs(x - 1.5) < 0.01 and abs(y - 0.8) < 0.01 and abs(z - 0.75) < 0.01, desk
tl = next(ln for ln in out.splitlines() if ln.startswith("TINT"))
r_, g_, b_ = (int(v) for v in tl.split()[1:])
assert abs(r_ - 90) <= 6 and abs(g_ - 60) <= 6 and abs(b_ - 40) <= 12, tl   # (within the factor of 4)
print("ok")
