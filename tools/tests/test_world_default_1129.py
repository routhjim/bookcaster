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


def test_the_plan_is_asked_to_dress_the_place_and_hills_stand_far():
    """Every dressing kind the builder has is offered to the plan's writer, and a hill is far land."""
    import world_plan as WPL
    import world_parts as WP
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty", "pieces": []}
    t = WPL.prompt(spec, None, "night")
    for k in WP.KINDS:
        assert f'"{k}"' in t, k
    plan = {"schema": "world/1", "stage_m": [20, 20, 8], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
            "parts": [{"kind": "hill", "name": "near hill", "at": [60, 0, 0], "size_m": [80, 200, 30], "material": "grass"},
                      {"kind": "garland", "name": "swag", "from": [-4, 6, 2.2], "to": [4, 6, 2.2], "sag_m": 0.3},
                      {"kind": "lantern", "name": "lantern", "at": [5, 5, 1.8]},
                      {"kind": "bench", "name": "bench", "at": [-5, 5, 0], "size_m": [1.6, 0.4, 0.45]}],
            "spots": {}}
    f = WPL.faults(plan, spec)
    assert len(f) == 1 and "near hill" in f[0] and "far land" in f[0], f
    plan["parts"][0]["at"] = [200, 0, 0]
    assert WPL.faults(plan, spec) == []
    w = WP.build(plan)
    steps = [e for e in w["structure"] if e.get("name") == "near hill"]
    assert len(steps) == WP.HILL_STEPS and steps[1]["size_m"][0] < 0.8 * steps[0]["size_m"][0]   # a slope, not a wall


def test_the_makers_mood_is_said_and_the_dressing_is_kept_small():
    import world_plan as WPL
    spec = {"place": "Meadow (outside)", "kind": "outdoors", "room": "a meadow by a jetty", "pieces": []}
    assert "feeling" not in WPL.prompt(spec, None, "night")
    assert "this feeling in how the place is built and dressed: quiet and wintry" in WPL.prompt(spec, None, "night", "quiet and wintry")
    plan = {"schema": "world/1", "stage_m": [20, 20, 8], "ground": [{"name": "meadow", "material": "grass", "z_m": 0}],
            "parts": [{"kind": "block", "name": f"pebble {i}", "at": [5 + i * 0.1, 5, 0], "size_m": [0.2, 0.2, 0.1],
                       "material": "stone"} for i in range(5)]
            + [{"kind": "lantern", "name": f"lantern {i}", "at": [6, -8 + i * 0.4, 1.8]} for i in range(WPL.MAX_DRESSING + 1)],
            "spots": {}}
    f = WPL.faults(plan, spec)
    assert any("dressing parts: at most" in x for x in f) and any("too small to be parts" in x for x in f), f
    # an answer that ran on until it was cut off is told so
    said = []

    def ask(url, text, cache):
        said.append(text)
        return '{"schema": "world/1", "parts": [' + '{"kind": "block"},' * 200
    WPL.write(spec, None, "night", "", None, log=lambda m: None, ask_=ask)
    assert "cut off before its end" in said[1]
