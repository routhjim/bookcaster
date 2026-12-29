"""12-29: an unpeopled told-place picture is shown once; its repeats go back to the teller while they speak."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shot_flow as SF

WHO = lambda v: v if v in ("Peter",) else None
SCN = {"kind": "quiet", "place": "Empty Tomb", "action": "The empty tomb stands open.", "people": []}


def run(shots, st, tellers, spans, sec=20.0, pa=100.0):
    return SF.told_scenery(shots, st, sec, pa, tellers, spans, WHO)


def test_repeat_goes_back_to_the_teller():
    shots = [dict(SCN), dict(SCN), dict(SCN), dict(SCN)]
    out, st, n = run(shots, [0.0, 5.0, 10.0, 15.0], ["Peter"] * 4, {"Peter": [(100.0, 120.0, {})]})
    assert n == 3 and [x["kind"] for x in out] == ["quiet", "talk", "talk", "talk"]
    assert all(x.get("speaker") == "Peter" for x in out[1:]) and st == [0.0, 5.0, 10.0, 15.0]


def test_new_picture_is_kept():
    shots = [dict(SCN), dict(SCN, action="The stone lies rolled aside in the grass.")]
    out, _, n = run(shots, [0.0, 5.0], ["Peter"] * 2, {"Peter": [(100.0, 120.0, {})]}, sec=10.0)
    assert n == 0 and [x["kind"] for x in out] == ["quiet", "quiet"]


def test_people_in_the_telling_are_kept():
    shots = [dict(SCN, people=[{"name": "Mary"}]), dict(SCN, people=[{"name": "Mary"}])]
    out, _, n = run(shots, [0.0, 5.0], ["Peter"] * 2, {"Peter": [(100.0, 120.0, {})]}, sec=10.0)
    assert n == 0 and out == shots


def test_narration_and_silence_are_kept():
    shots = [dict(SCN), dict(SCN)]
    assert run(shots, [0.0, 5.0], ["the narration"] * 2, {"Peter": [(100.0, 120.0, {})]}, sec=10.0)[2] == 0
    assert run(shots, [0.0, 5.0], ["Peter"] * 2, {"Peter": [(100.0, 104.0, {})]}, sec=10.0)[2] == 0   # he has stopped


def test_long_scenery_is_cut_to_one_clip():
    out, st, n = run([dict(SCN)], [0.0], ["Peter"], {"Peter": [(100.0, 118.0, {})]}, sec=18.0)
    assert n == 1 and [x["kind"] for x in out] == ["quiet", "talk"] and st == [0.0, SF.SHOT_MAX]


def test_not_a_told_place_is_untouched():
    shots = [dict(SCN), dict(SCN), {"kind": "talk", "speaker": "Peter"}]
    out, st, n = run(shots, [0.0, 5.0, 10.0], [None, None, None], {"Peter": [(100.0, 120.0, {})]})
    assert n == 0 and out == shots


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
