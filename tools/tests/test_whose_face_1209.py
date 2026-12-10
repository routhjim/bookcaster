"""A drawn face with a moustache its person has not is another person's face (the user, 12-09)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "redraw"))


class J:
    def __init__(self, sheet, head):
        self.a, self.n = [sheet, head], 0

    def ask(self, im, q, n, side):
        self.n += 1
        return self.a[min(self.n - 1, 1)] if self.n == 1 or len(self.a) > 1 else self.a[0]


def test_clean_shaven_against_a_moustache_blocks_and_agreement_passes():
    import facegate as FG
    from PIL import Image
    import tempfile
    def sheet():
        f = tempfile.mktemp(suffix=".png")
        Image.new("RGB", (64, 64)).save(f)
        return f
    head = Image.new("RGB", (64, 64))
    assert FG.whiskers(J("None.", "moustache"), head, sheet()) == {"whiskers": ["none", "moustache"], "whiskers_ok": False}
    assert FG.whiskers(J("moustache", "Beard"), head, sheet())["whiskers_ok"] is True     # (not told apart)
    assert FG.whiskers(J("none", "none"), head, sheet())["whiskers_ok"] is True
    r = FG.whiskers(J("beard", "none"), head, sheet())             # (a sheet's shaded jaw read as a beard: not blocking)
    assert r["whiskers_ok"] is True and r["whiskers_lost"] is True
    assert "stubble" in FG.WHISKERS_Q
    assert FG.whiskers(J("unclear", "none"), head, sheet()) == {}
    assert "whose face" in FG.BLOCKING


def test_the_sheet_is_asked_once_and_the_failure_is_named():
    import facegate as FG
    import accept as AC
    from PIL import Image
    import tempfile
    f = tempfile.mktemp(suffix=".png")
    Image.new("RGB", (64, 64)).save(f)
    j = J("none", "none")
    FG.whiskers(j, Image.new("RGB", (8, 8)), f)
    FG.whiskers(j, Image.new("RGB", (8, 8)), f)
    assert j.n == 3                                  # (the sheet once, each head once)
    assert "whose face" in AC.failures({"redraw": {}, "whiskers_ok": False}) and "whose face" in AC.FIX
    assert "whose face" not in AC.failures({"redraw": {}, "whiskers_ok": True})


def test_a_try_that_lost_arms_the_engine_shows_loses_to_one_that_kept_them():
    import facegate as FG
    import accept as AC
    lost = AC.failures({"redraw": {"arms_ok": False}, "engine": {"arms_ok": True}})
    assert lost == ["arms", "arms lost"] and "arms lost" in AC.FIX
    assert AC.failures({"redraw": {"arms_ok": False}, "engine": {"arms_ok": False}}) == ["arms"]   # (none to lose)
    no_arms = {"a": ["arms", "arms lost"]}
    arms_but_more = {"a": ["hands", "neck", "outfit"]}
    assert FG.rank(arms_but_more) < FG.rank(no_arms)          # (fewer misses besides no longer wins)
    assert FG.rank({"a": ["human face"]}) > FG.rank(no_arms)  # (a blocking failure still ranks last)
    assert not FG.blocked(no_arms)                            # (never leaves a shot without a key)
