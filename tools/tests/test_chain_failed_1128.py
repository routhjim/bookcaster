"""A piece whose detached bake and import chain failed is not waited for (11-28): one failed bake held a place for
the whole wait."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "places"))
import generate as G


def _sched(lib, aid, state):
    d = lib / "prop" / aid / "logs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "sched.json").write_text(json.dumps({"id": aid, "state": state}))


def test_a_failed_chain_ends_the_wait_at_once(tmp_path):
    _sched(tmp_path, "mug_01_tr", "failed")
    naps = []
    assert G.wait_record("mug_01_tr", tmp_path, wait_s=600, nap=naps.append) is False
    assert naps == []


def test_a_running_chain_is_waited_for_until_its_record_lands(tmp_path):
    _sched(tmp_path, "mug_01_tr", "running")

    def nap(s):
        naps.append(s)
        if len(naps) == 2:
            (tmp_path / "prop" / "mug_01_tr" / "asset.json").write_text("{}")
    naps = []
    assert G.wait_record("mug_01_tr", tmp_path, wait_s=600, nap=nap) is True
    assert len(naps) == 2


def test_no_account_yet_is_not_a_failure(tmp_path):
    assert G.chain_failed("mug_01_tr", tmp_path) is False
