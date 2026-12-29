"""A character's look is one person's (tools/flow3d.py audit_looks). The look audit read that the story speaks of
"devout men from every nation" and wrote a speaking part's look as "a diverse group of men ... standing in a crowd":
each training picture of him showed six to nine people, none passed, and the chapter had no video (12-28). A corrected
look that describes no one person is not taken, and one already saved that way is asked again as one person."""
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import flow3d as F  # noqa: E402

ONE = "a man of about 40, short dark beard, dark hair, lean build, a plain wool tunic and a striped mantle"
MANY = "a diverse group of men of varying ages, some with beards, wearing varied garments, standing in a crowd"


class Reg:
    def key_in(self, n, names):
        return None

    def person(self, w, narrator=False):
        return None

    def same(self, a, b):
        return a == b


def run(tmp_path, monkeypatch, look, answers, audited=False):
    from tts_reader import bookcaster as BC, score, video
    book = tmp_path / "b"
    (book / "work" / "video" / "refs").mkdir(parents=True)
    if audited:                                  # (audited before with this very look)
        import hashlib
        (book / "work" / "video" / "refs" / "look_audit_checked.json").write_text(
            json.dumps({"Devout Jew": hashlib.sha1(look.encode()).hexdigest()[:12]}))
    asked, saved = [], {}
    monkeypatch.setattr(F, "vdir", lambda b: Path(b) / "work" / "video")
    monkeypatch.setattr(F, "_reg", lambda b: Reg())
    monkeypatch.setattr(F, "voice_cast", lambda b, RG, n: {"sex": "man", "role": "one of the crowd"})
    monkeypatch.setattr(video, "looks", lambda plan, RG: ({"Devout Jew": look}, {}))
    monkeypatch.setattr(video, "wardrobe_key", lambda plan, n, RG: None)
    monkeypatch.setattr(BC, "set_look", lambda b, n, d: saved.__setitem__(n, d) or n)

    def chat(url, model, q, max_tokens=600):
        asked.append(q)
        return answers[min(len(asked), len(answers)) - 1]
    monkeypatch.setattr(score, "_chat", chat)
    plan = {"look": {"characters": {"Devout Jew": look}}}
    fixed = F.audit_looks(book, "There were devout Jew men from every nation.\n\nThe devout Jew spoke.", plan, lambda *a: None)
    return fixed, plan["look"]["characters"]["Devout Jew"], asked, saved


def test_a_correction_that_is_a_crowd_is_not_taken(tmp_path, monkeypatch):
    fixed, now, asked, saved = run(tmp_path, monkeypatch, ONE,
                                   [json.dumps({"ok": False, "why": "the passage describes a group", "look": MANY})])
    assert now == ONE and not fixed and not saved
    assert "ONE person" in asked[0]


def test_a_crowd_saved_as_a_look_is_asked_again_as_one_person(tmp_path, monkeypatch):
    fixed, now, asked, saved = run(tmp_path, monkeypatch, MANY,
                                   [json.dumps({"ok": False, "why": "one of them", "look": ONE})])
    assert now == ONE and saved == {"Devout Jew": ONE}
    assert "describes no one person" in asked[0]


def test_it_is_asked_again_though_audited_before_and_a_second_time_when_unanswered(tmp_path, monkeypatch):
    fixed, now, asked, saved = run(tmp_path, monkeypatch, MANY, [json.dumps({"ok": True}),
                                                                 json.dumps({"ok": False, "why": "x", "look": ONE})],
                                   audited=True)
    assert len(asked) == 2 and now == ONE


def test_a_fair_correction_is_taken_as_before(tmp_path, monkeypatch):
    other = ONE.replace("lean build", "heavy build")
    fixed, now, asked, saved = run(tmp_path, monkeypatch, ONE, [json.dumps({"ok": False, "why": "heavy", "look": other})])
    assert now == other and "Devout Jew" in fixed


def test_a_plan_with_a_crowd_for_a_look_is_named(monkeypatch):
    from tts_reader import video
    monkeypatch.setattr(F, "_reg", lambda b: Reg())
    monkeypatch.setattr(video, "looks", lambda plan, RG: ({"Devout Jew": MANY, "Peter": ONE, "Wolf": "a grey wolf",
                                                           "Tom": "a tall, slim young man, wearing a coat"}, {}))
    assert F.looks_of_many("b", {}) == ["Devout Jew"]
