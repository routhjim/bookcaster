"""12-04: a --line-cmd job runs with the scheduler's environment; the vision judge's VL_* settings (which model
answers) go with the job, so a run told to ask another model does. Run: python tools/tests/test_line_env_pass_1204.py"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import assetd as S  # noqa: E402

sent = {}
S._client = lambda msg, *a: sent.update(msg) or 0
os.environ["VL_URL"] = "http://desk:1"
os.environ["VL_THINK"] = "1"
S.client_line_cmd(["igpu", "choose", "--id", "x", "--", "true"])
assert sent["env_extra"] == {"VL_URL": "http://desk:1", "VL_THINK": "1"}, sent
del os.environ["VL_URL"], os.environ["VL_THINK"]
sent.clear()
S.client_line_cmd(["igpu", "choose", "--id", "x", "--", "true"])
assert "env_extra" not in sent, sent
print("ok")
