"""12-02: a shepherd's crook 1.5 m long came out of picture-to-3D 11.7 cm thick. A carried pole is asked thin
(places/pieces.py pole_thin_m) and drawn in to that after shaping (img3d/thin_glb.py)."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1] / "assets"
sys.path[:0] = [str(A), str(A / "places"), str(A / "img3d")]

import pieces as P  # noqa: E402
import thin_glb as T  # noqa: E402


def test_a_staff_is_asked_thin_and_is_a_new_thing():
    assert P.pole_thin_m("A rough wooden staff with a curved top, made of plain timber") == 0.035
    assert P.pole_thin_m("a small wooden wand") == 0.015
    assert P.pole_thin_m("a clay jar, a stick drawn on its side") is None
    st = P.generation_request({"kind": "hand_thing", "look": "a rough wooden staff", "longest_m": 1.5})
    jar = P.generation_request({"kind": "hand_thing", "look": "a clay jar", "longest_m": 0.3})
    spec = st.get("spec") or st
    blob = json.dumps(st)
    assert '"thin_m": 0.035' in blob and '"thin_m"' not in json.dumps(jar)
    assert spec is not None


def _tube_glb(path: Path, r=0.06, length=1.0, n=24, rings=40):
    pts, tris = [], []
    for i in range(rings):
        z = length * i / (rings - 1)
        for k in range(n):
            a = 2 * np.pi * k / n
            pts.append([r * np.cos(a), z, r * np.sin(a)])
    for i in range(rings - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            tris += [[a, b, a + n], [b, b + n, a + n]]
    P_ = np.array(pts, np.float32)
    F = np.array(tris, np.uint32)
    bin_ = P_.tobytes() + F.tobytes()
    j = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(bin_)}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": P_.nbytes},
                         {"buffer": 0, "byteOffset": P_.nbytes, "byteLength": F.nbytes}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(P_), "type": "VEC3",
                        "min": P_.min(0).tolist(), "max": P_.max(0).tolist()},
                       {"bufferView": 1, "componentType": 5125, "count": F.size, "type": "SCALAR"}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}], "nodes": [{"mesh": 0}]}
    js = json.dumps(j).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    out = b"glTF" + struct.pack("<II", 2, 0) + struct.pack("<I", len(js)) + b"JSON" + js \
        + struct.pack("<I", len(bin_)) + b"BIN\0" + bin_
    out = out[:8] + struct.pack("<I", len(out)) + out[12:]
    path.write_bytes(out)


def test_a_thick_tube_is_drawn_in_to_its_thickness(tmp_path):
    src, dst = tmp_path / "a.glb", tmp_path / "b.glb"
    _tube_glb(src)                                   # 12 cm across, a metre long
    got = T.thin(src, dst, 0.035, 1.0)
    assert got["moved"] and abs(got["thick_was_m"] - 0.12) < 0.01
    b = bytearray(dst.read_bytes())
    j, bo = T._bin(b)
    o, c = T._view(b, j, bo, 0, 3, np.float32)
    Q = np.frombuffer(bytes(b[o:o + c * 12]), np.float32).reshape(-1, 3).astype(float)
    t, ax = T.shaft_thickness(Q)
    assert ax == 1 and t < 0.045 and np.ptp(Q[:, 1]) > 0.9
