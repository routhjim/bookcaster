"""11-28: every ROCm shape runs the generator build made on this machine when there is one. Made-up folders only."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("img3d", ""):
    sys.path.insert(0, str(A / sub))
import img3d as I  # noqa: E402


def setup(tmp_path, monkeypatch, local):
    for b in ("rocm", "vulkan") + ((I.SERVE_BUILD,) if local else ()):
        (tmp_path / f"bin-{b}").mkdir()
        (tmp_path / f"bin-{b}" / "trellis-cli").write_text("")
    idx = tmp_path / "hip-index"
    idx.write_text("#!/bin/sh\necho 1\n")
    idx.chmod(0o755)
    monkeypatch.setattr(I, "HOME_T", tmp_path)
    monkeypatch.setattr(I, "HIP_INDEX", idx)
    monkeypatch.setattr(I, "OMP", "/some/omp")
    monkeypatch.delenv("ASSETS_TRELLIS_PLAIN", raising=False)


def test_a_rocm_shape_takes_the_local_build_when_it_is_there(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, local=True)
    assert I.device_env("65", "rocm")[1].name == f"bin-{I.SERVE_BUILD}"
    assert I.device_env("65", "vulkan")[1].name == "bin-vulkan"
    monkeypatch.setenv("ASSETS_TRELLIS_PLAIN", "1")
    assert I.device_env("65", "rocm")[1].name == "bin-rocm"


def test_without_a_local_build_nothing_changes(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, local=False)
    assert I.device_env("65", "rocm")[1].name == "bin-rocm" and I.serve_build() is None
