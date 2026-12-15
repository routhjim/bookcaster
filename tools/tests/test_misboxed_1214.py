"""A drawn thing measured SAID_OFF_K times the size its drawing's reader said it is was boxed wrong: its measure is not
used and a piece cut for it alone is not made (tools/assets/sets/place_build.py misboxed, with_world). A harbour's
"evergreen garland", said 1 m, was boxed over its ship and sail, measured 12 m, and built a 12 m grey shape before
the eye, 12-14."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "assets" / d) for d in ("sets", "")]
import place_build as PB  # noqa: E402


def test_a_thing_measured_far_past_its_said_size_is_misboxed():
    m = {"s9": {"_seen_size_m": [12.1, 9.7, 5.4]}, "s2": {"_seen_size_m": [0.4, 0.35, 2.0]},
         "s7": {"_seen_size_m": [0.2, 0.2, 0.57]}, "p1": {"_seen_size_m": [3, 3, 3]}}
    depth = {"drawn": [{"id": "s9", "name": "garland", "said_m": 1.0, "said_dim": "longest"},
                       {"id": "s2", "name": "post", "said_m": 1.5, "said_dim": "h"},
                       {"id": "s7", "name": "lantern", "said_m": 0.4, "said_dim": "h"}]}
    assert PB.misboxed(m, depth) == ["s9"]
