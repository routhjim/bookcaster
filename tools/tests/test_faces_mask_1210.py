"""The faces mask's levels: a side-on person between the facing and turned-away ones, all within the mask's range,
nothing at 1.0 (the drawing would start from noise and lose the frame's composition); heads unchanged."""
import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location("guides", Path(__file__).parents[1] / "assets/redraw/guides.py")
G = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(G)
except ImportError:              # (guides.py runs in the hyworld venv: cv2, torch)
    G = None


def test_faces_levels_in_range_and_ordered():
    if G is None:
        return
    f = G.FACES
    for k in ("room", "body", "away", "away_head", "head", "side", "side_head"):
        assert f["bg"] <= f[k] <= f["st"], k
    assert f["st"] < 1.0
    assert f["away"] <= f["side"] <= f["body"]
    assert f["away_head"] <= f["side_head"] <= f["head"]


def test_heads_side_on_as_before():
    if G is None:
        return
    h = G.HEADS
    assert h["side"] == G.HEADS_BODY and h["side_head"] == G.HEADS_ST


def test_story_keys_runs_the_mask_at_its_own_ends():
    if G is None:
        return
    import re
    src = (Path(__file__).parents[1] / "assets/story_keys.py").read_text()
    st, bg = map(float, re.search(r"^FACES_ST, FACES_BG = ([\d.]+), ([\d.]+)", src, re.M).groups())
    assert (st, bg) == (G.FACES["st"], G.FACES["bg"])


def test_side_on_as_facing():
    if G is None:
        return
    assert G.FACES["side"] == G.FACES["body"] and G.FACES["side_head"] == G.FACES["head"]


def test_the_open_holds_its_land_at_the_opens_share():
    if G is None:
        return
    import re
    src = (Path(__file__).parents[1] / "assets/story_keys.py").read_text()
    sheet_bg = float(re.search(r"^SHEET_BG = ([\d.]+)", src, re.M).group(1))
    o = G.FACES_OPEN
    assert o["bg"] == sheet_bg <= o["room"] < G.FACES["room"]   # (the land at the open's share, the stage a little more)
    assert o["st"] == G.FACES["st"] and o["head"] == G.FACES["head"] and o["body"] == G.FACES["body"]
    for k in ("room", "body", "away", "away_head", "head", "side", "side_head"):
        assert o["bg"] <= o[k] <= o["st"], k


def test_a_rooms_keys_can_be_tried_nearer_their_set():
    # 12-25: at the room's 0.85 a stable's keys left their set; the trial runs them under the open's masks, whose
    # two ends are the strengths the run is given
    src = (Path(__file__).parents[1] / "assets/story_keys.py").read_text()
    assert 'os.environ.get("STORY_KEYS_INSIDE", "open")' in src
    assert 'run.update(strength_bg=SHEET_BG, mask_people="faces_open")' in src
    assert 'run.update(strength_bg=LINES_BG, mask_people="faces_lines")' in src
    job = (Path(__file__).parents[2] / "tts_reader/bookcaster.py").read_text()
    assert '"STORY_KEYS_INSIDE"' in job          # (it reaches the job)
