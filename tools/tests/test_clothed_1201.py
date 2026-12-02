"""12-01: no unclothed figure is shaped or staged; a figure whose look changed is made again. Made-up records only."""
import json
import sys
import types
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
for sub in ("img3d", ""):
    sys.path.insert(0, str(A / sub))
import clothed as CL  # noqa: E402
import story_keys as SK  # noqa: E402


def test_the_judges_answers_are_read_and_an_unanswered_drawing_is_not_clothed():
    log = ('noise\n{"id": "/a.png", "answers": {"clothed": "Yes"}}\n'
           '[x] {"id": "/b.png", "answers": {"clothed": "no"}}\n')
    got = CL.answers(log)
    assert got == {"/a.png": True, "/b.png": False}
    assert CL.clothed(["/a.png", "/b.png", "/c.png"], got) == ["/a.png"]


def test_every_drawing_is_asked():
    rows = [json.loads(x) for x in CL.questions(["/a.png", "/b.png"]).splitlines()]
    assert [r["images"] for r in rows] == [["/a.png"], ["/b.png"]] and all("clothed" in r["ask"] for r in rows)


def keys(tmp_path, monkeypatch, rec, look):
    lib = tmp_path / "lib"
    (lib / "character" / "man_x").mkdir(parents=True, exist_ok=True)
    (lib / "character" / "man_x" / "character.json").write_text(json.dumps(rec))
    monkeypatch.setattr(SK.C, "LIBRARY", lib)
    s = types.SimpleNamespace(cast={"Eli": "man_x"}, person=lambda n: {"look": look})
    for f in ("_built", "_figure_rec", "_look_changed"):
        setattr(s, f, types.MethodType(getattr(owner(), f), s))
    return s


def owner():
    return next(v for v in vars(SK).values() if isinstance(v, type) and hasattr(v, "_look_changed"))


def test_a_figure_seen_unclothed_is_never_staged(tmp_path, monkeypatch):
    s = keys(tmp_path, monkeypatch, {"note": "Made by cast_char.py from the sheet: a man",
                                     "clothed": CL.record("d.png", False)}, "a man")
    assert not s._built("Eli")
    s = keys(tmp_path, monkeypatch, {"note": "Made by cast_char.py from the sheet: a man",
                                     "clothed": CL.record("d.png", True)}, "a man")
    assert s._built("Eli")


def test_a_look_changed_after_the_figure_was_made_is_seen(tmp_path, monkeypatch):
    rec = {"note": "Made by cast_char.py from the sheet: a man, wearing a tunic."}
    assert not keys(tmp_path, monkeypatch, rec, "a man,  wearing a tunic")._look_changed("Eli")
    assert keys(tmp_path, monkeypatch, rec, "a man, wearing a tunic with long sleeves")._look_changed("Eli")


def test_a_key_with_someone_unclothed_is_never_kept(tmp_path):
    sys.path.insert(0, str(A / "redraw"))
    import accept as AC
    f0 = AC.item_fails({"people": {}, "unclothed": True})
    assert f0 == {"picture": ["unclothed"]}
    row = AC.pick_one("k1", f0, None, tmp_path, {})
    assert row["path"] is None and "unclothed" in row["no_key"]
    assert AC.pick_one("k1", AC.item_fails({"people": {}, "unclothed": False}), None, tmp_path, {})["path"]


def test_a_key_with_words_painted_into_it_is_never_kept(tmp_path):
    # (12-02: a LoRA's trigger word was drawn as a sign over the stable's back wall)
    sys.path.insert(0, str(A / "redraw"))
    import accept as AC
    f0 = AC.item_fails({"people": {}, "lettered": True})
    assert f0 == {"picture": ["lettered"]}
    row = AC.pick_one("k1", f0, None, tmp_path, {})
    assert row["path"] is None and "words painted" in row["no_key"]
    assert AC.pick_one("k1", AC.item_fails({"people": {}, "lettered": False}), None, tmp_path, {})["path"]
