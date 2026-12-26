"""12-22: a song's actions are read against their opening pictures before anything is drawn (_song_held). Under the
rule alone 8 of a song's 26 actions still took a parcel, a candle or a teacup from a table, or sent the crew to a
feast; the set held none of it and the video model made the thing up, with a laid table and guests around it."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))
import shot_flow as SF

SHOTS = [{"kind": "quiet", "action": "x", "people": [{"name": "The Cook", "holds": ""}]},
         {"kind": "quiet", "action": "y", "people": [{"name": "Old Tom", "holds": "fiddle"}]},
         {"kind": "talk", "action": "", "people": []}]
SAID = ["The Cook picks up a candle from the table.", "Old Tom plays his fiddle.", ""]


def test_asks_once_with_hands_and_room():
    seen = []
    f = SF._song_held(SHOTS, SAID, "a table in the foreground", lambda q: seen.append(q) or
                      '```json\n{"1": ["the candle picked up from the table"], "2": []}\n```')
    assert len(seen) == 1
    q = seen[0]
    assert "The Cook (empty hands)" in q and "Old Tom (holds fiddle)" in q and "a table in the foreground" in q
    assert "Shot 1." in q and "Shot 2." in q and "Shot 3." not in q         # (a shot with no action asks nothing)
    assert len(f) == 1 and f[0].startswith(f"shot 1's action {SF.HELD_FAULT}") and "candle" in f[0]


def test_no_answer_is_no_fault():
    for r in ("", None, "I cannot say", '{"1": "yes"}', "[1, 2]", '{"1": [""]}'):
        assert SF._song_held(SHOTS, SAID, "", lambda q, r=r: r) == [], r
    assert SF._song_held([{"kind": "talk", "action": ""}], [""], "", lambda q: 1 / 0) == []   # nothing to ask


def test_rule_and_wiring():
    src = Path(SF.__file__).read_text()
    assert "bare" in SF.SONG_RULES and "comes back to be written again" in SF.SONG_RULES
    assert SF.SONG_ASK_REV == "9"
    # 12-26: "stands slowly holding <the baby> upright against her chest", the baby not listed: the clip's words
    # became "holding someone out of the picture" and the film drew a second woman into her arms
    assert "has something done to them" in SF.HELD_ASK and "must be listed" in SF.HELD_ASK
    assert "if song and a.get(\"shots\"):\n                    held_ = _song_held(" in src      # fresh answers only
    assert "if HELD_FAULT in f and song" in src         # a kept answer keeps what the check found, unasked
    assert 'x.update(action="", kind="quiet")' in src   # still faulted: the shot holds as its picture
    assert "{room}" in SF.HELD_ASK and "{shots}" in SF.HELD_ASK
    SF.HELD_ASK.format(room="r", shots="s", before="b")             # (its braces are sound)
    # (the first plan read with it lost "lifts the fiddle under his chin": the check wanted a bow in "holds" too)
    assert "comes whole, with what belongs to it" in SF.HELD_ASK
    # 12-25: "as the tide rolls in below" drew the sea surging over the deck, and "tinsel-wrapped dock posts passing
    # on either side" drew tinsel: what an action sets moving that is no listed person and in no listed hand is
    # listed too, and the sea and the weather pass only where they are said to be there and do nothing
    assert "the action has moving, passing, rising" in SF.HELD_ASK and "the tide rolling in" in SF.HELD_ASK
    assert "has them do nothing" in SF.HELD_ASK and "the light, the weather, the sea." not in SF.HELD_ASK
    assert "Nor does an action set the place itself moving" in SF.SONG_RULES
    # 12-24: the director decides where each held thing is; a thing put down earlier may be taken up again
    assert "WHERE EACH THING IS, YOUR DECISION" in SF.SHOT_RULES and "WHERE EACH THING IS (above)" in SF.SONG_RULES
    assert "{before}" in SF.HELD_ASK and "before=state or hs.get(\"now\")" in src
    seen2 = []
    SF._song_held([{"action": "x", "setting": "The lantern stands on the bench.", "people": []}], ["takes it up"], "",
                  lambda q: seen2.append(q) or "{}", before="the lantern is put down on the bench")
    assert "Put down in the picture: The lantern stands on the bench." in seen2[0]
    assert "How things stood before the first of these shots: the lantern is put down on the bench" in seen2[0]


if __name__ == "__main__":
    for n, t in list(globals().items()):
        if n.startswith("test_"):
            t(); print("PASS", n)
