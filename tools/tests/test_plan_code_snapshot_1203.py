"""12-03: a saved plan's code stamp is read from shot_flow.py as it was imported, not from the disk mid-run (the
file was edited while a run went on and inspect read a cut string at the old lines: the run failed). The stamp is
the same as inspect's, so no saved plan is dropped by the change. Run: python tools/tests/test_plan_code_snapshot_1203.py"""
import inspect
import sys
from pathlib import Path
T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T.parent)]
import shot_flow as SF  # noqa: E402

g = vars(SF)
names = [n for n in SF._plan_reach() if callable(g[n])]
assert names and all(SF._source_of(n) == inspect.getsource(g[n]) for n in names)
before = SF._plan_code()
real = inspect.getsource
inspect.getsource = lambda *a, **k: (_ for _ in ()).throw(OSError("the disk is not read"))
try:
    assert SF._plan_code() == before
finally:
    inspect.getsource = real
print("ok")
