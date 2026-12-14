"""Every thing of a world plan stands on a spot of its own, round the people, not in their middle
(tools/assets/scenes/world_plan.py spots_apart). A ship's deck had all twelve of its things at [0, 0], built there one
in the other: a great lump where the people stand (12-14)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "sets"))
import world_plan as W  # noqa: E402


def test_things_on_one_spot_or_in_the_middle_are_faults_and_spread_ones_are_not():
    same = {"p1": {"at": [0, 0]}, "p2": {"at": [0, 0]}, "p3": {"at": [3, 2]}, "p4": {"at": [3.2, 2.1]}}
    f = W.spots_apart(same, ["p1", "p2", "p3", "p4"], 1.5)
    assert any('"p1"' in x and "middle" in x for x in f)
    assert any('"p2" at [0, 0] is where spot "p1"' in x for x in f)
    assert any('"p4"' in x and 'spot "p3"' in x for x in f)
    apart = {"p1": {"at": [3, 0]}, "p2": {"at": [-3, 1]}, "p3": {"at": [0, 3]}}
    assert W.spots_apart(apart, ["p1", "p2", "p3"], 1.5) == []
