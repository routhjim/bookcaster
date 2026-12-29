"""The depth guide's heads are smoothed each alone, by their own size: the rest of the guide is the engine's own
(tools/assets/redraw/redraw.py soft_heads). The smoothing was laid through a picture that holds a share for the room
and the bodies too, at a blur an eighth of the frame wide: the whole guide was washed and the heads were not in it."""
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))
import redraw as RD  # noqa: E402

W, H = 1152, 640


def scene(g: Path):
    """A far wall, a near post, and one person with a nose's worth of relief in the head."""
    d = Image.new("L", (W, H), 40)
    dr = ImageDraw.Draw(d)
    dr.rectangle((900, 100, 960, 640), fill=200)                # a post
    dr.rectangle((500, 300, 600, 640), fill=180)                # a body
    dr.ellipse((510, 200, 590, 300), fill=180)                  # a head, 100 px high
    dr.rectangle((545, 240, 555, 260), fill=230)                # ... its nose
    d.save(g / "s01_depth.png")
    m = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(m)
    dm.rectangle((500, 300, 600, 640), fill=255)
    dm.ellipse((510, 200, 590, 300), fill=255)
    m.save(g / "s01_mask_a.png")
    lv = Image.new("L", (W, H), 76)                             # the "heads" picture: a share for the room too
    ImageDraw.Draw(lv).ellipse((510, 200, 590, 300), fill=255)
    lv.save(g / "s01_mask_heads.png")
    return d, {"a": {"joints2d": {"head_top": [0.477, 200 / H, True], "chin": [0.477, 300 / H, True]}}}


def test_only_the_head_changes_and_its_features_go():
    with tempfile.TemporaryDirectory() as t:
        g = Path(t)
        d, people = scene(g)
        out = Image.open(RD.soft_heads(g, "s01", people))
        diff = ImageChops.difference(d, out)
        box = diff.getbbox()
        assert box and box[0] >= 505 and box[2] <= 595 and box[1] >= 195 and box[3] <= 330, box   # the head alone
        assert out.getpixel((930, 300)) == 200 and out.getpixel((100, 100)) == 40                # post and wall as they were
        assert out.getpixel((550, 250)) < 215                                                    # the nose smoothed down
        assert out.getpixel((512, 250)) >= 170 and out.getpixel((505, 250)) == 40                # the outline stands


def test_the_way_before_washed_the_frame():
    with tempfile.TemporaryDirectory() as t:
        g = Path(t)
        d, people = scene(g)
        out = Image.open(RD.soft_heads(g, "s01", people, "frame"))
        assert out.getpixel((930, 300)) < 190                   # (the post, far from any head, lost depth)


def test_no_head_measured_leaves_the_guide_alone():
    with tempfile.TemporaryDirectory() as t:
        g = Path(t)
        scene(g)
        assert RD.soft_heads(g, "s01", {"a": {}}) is None
        assert RD.soft_heads(g, "s01", {"a": {"joints2d": {"head_top": [0.5, 0.5, True], "chin": [0.5, 0.52, True]}}}) is None


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
    print("all passed")
