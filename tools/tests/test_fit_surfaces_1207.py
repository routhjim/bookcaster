"""The fit sees a model's faces, not its corners alone: a flat face has few corners, and the far side showed through."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "img3d"))


def test_a_flat_face_is_covered_with_its_own_colour(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image
    import sheet_fit as SF
    # a thin slab, glTF frame: its front (+Z) white, its back (-Z) black, two triangles a face
    v = np.array([[-1, 0, .1], [1, 0, .1], [1, 2, .1], [-1, 2, .1], [-1, 0, -.1], [1, 0, -.1], [1, 2, -.1], [-1, 2, -.1]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6]])
    uv = np.array([[.1, .5]] * 4 + [[.9, .5]] * 4)          # front corners in the white half, back in the black
    tex = Image.new("RGB", (8, 8), (255, 255, 255))
    tex.paste((0, 0, 0), (4, 0, 8, 8))
    m = trimesh.Trimesh(v, f, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=tex)))
    glb = tmp_path / "slab.glb"
    m.export(glb)
    pts, col, ext, long_m = SF.load_model(glb)
    assert len(pts) == SF.MODEL_POINTS and abs(long_m - 2.0) < 1e-6
    front = pts[:, 1] < 0                                   # (its front, glTF +Z, is -Y)
    assert 0.4 < front.mean() < 0.6
    assert col[front].mean() > 0.95 and col[~front].mean() < 0.05
    # spread over the face, not at its corners: the middle of the front is covered
    mid = front & (np.abs(pts[:, 0]) < 0.25) & (np.abs(pts[:, 2] - 0.5) < 0.25)
    assert mid.sum() > 0.1 * front.sum()
