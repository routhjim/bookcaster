"""12-05: a warm Blender spare told to quit is alive a moment longer; handed a bake then, it left without it and every
bake failed in 0.3 s. A spare with a quit file is not handed a job. Run: python tools/tests/test_spare_quit_1205.py"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import assetd as D  # noqa: E402

alive = NS(poll=lambda: None)
d1, d2 = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
for d in (d1, d2):
    (d / "ready").touch()
(d1 / "quit").touch()
quitting, good = NS(taken=False, proc=alive, dir=d1), NS(taken=False, proc=alive, dir=d2)
cls = next(c for c in vars(D).values() if isinstance(c, type) and "ready_spare" in vars(c))
assert cls.ready_spare(NS(spares=[quitting])) is None
assert cls.ready_spare(NS(spares=[quitting, good])) is good
print("ok spare quit")
