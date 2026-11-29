"""A place in the open is built as a solid world by default: its own written plan, or the book's own world."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("sets", "places", "scenes", ""):
    sys.path.insert(0, str(A / sub))
import story_keys as SK  # noqa: E402
import world_plan as WQ  # noqa: E402

PLAN = {"schema": "world/1", "stage_m": [16, 8, 6], "night": False,
        "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
        "parts": [{"kind": "building", "name": "pump house", "at": [4, 2, 0], "size_m": [3, 3, 2.5]}],
        "spots": {"p1": {"at": [4, 2], "facing": [0, -1]}}}
SPEC = {"place": "Meadow (outside)", "kind": "outdoors", "pieces": [{"id": "p1", "kind": "landmark", "look": "a hand pump"}]}


def test_a_spot_in_a_solid_is_told_where_to_go():
    f = WQ.faults(PLAN, SPEC)
    assert len(f) == 1 and 'spot "p1"' in f[0] and "[4, 2]" in f[0]
    to = WQ.clear_of([4.2, 2.0], [4, 2, 1.5, 1.5, 0, 2.5, 0])
    assert to == [6.1, 2.0]                                   # (out of the nearest side, clear of it)
    good = json.loads(json.dumps(PLAN))
    good["spots"]["p1"]["at"] = WQ.clear_of([4, 2], [4, 2, 1.5, 1.5, 0, 2.5, 0])
    assert WQ.faults(good, SPEC) == []


class _S(SK.Story):
    def __init__(self, book, work):
        self.book, self.work = book, work

    def d(self, place):
        return self.work


def test_which_world_a_place_is_built_from(tmp_path):
    s = _S(tmp_path, tmp_path / "w")
    (tmp_path / "w").mkdir()
    assert s.world_args("Meadow (outside)") == []
    (tmp_path / "w" / "world_plan.json").write_text(json.dumps(PLAN))
    assert s.world_args("Meadow (outside)") == ["--world-plan", tmp_path / "w" / "world_plan.json"]
    (tmp_path / "world.json").write_text(json.dumps({"places": {"Meadow (outside)": {}}}))
    assert s.world_args("Meadow (outside)") == ["--world", tmp_path / "world.json"]       # (the book's own first)
    assert s.world_args("Jetty (outside)")[0] == "--world-plan"
