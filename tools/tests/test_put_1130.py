"""11-30: the film's maker puts someone somewhere by hand, whatever the shot plan says. Made-up story only."""
import json
import subprocess
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "scenes"))
import put as PUT  # noqa: E402

PLAN = {"_sig": "x",
        "quiet-00m05s-000050": [{"place": "Meadow (outside)", "people": [{"name": "Ann", "pose": "standing", "at": "by the pump"}]}],
        "talk-00m20s-000200": [{"place": "Byre (inside)", "who": ["Ann"], "pose_held": {"Ann": "stand"},
                                "picture": "Ann stands near the cot, holding Tam in her arms, on the right."}],
        "action-00m30s-000300": [{"place": "Byre (inside)", "people": [{"name": "Ann", "pose": "standing", "at": "near the cot"},
                                                                         {"name": "Tam", "pose": "standing", "at": "by the door"}],
                                  "pose": {"Ann": "standing", "Tam": "standing"}, "action": "Ann rocks the cot."}],
        "quiet-00m40s-000400": [{"place": "Meadow (outside)", "people": []}],
        "action-00m50s-000500": [{"place": "Byre (inside)", "people": [{"name": "Ann", "pose": "sitting", "at": "on the stool"}]}]}


def test_a_person_put_by_hand_is_there_in_every_visit_and_nobody_holds_them():
    plan = json.loads(json.dumps(PLAN))
    n = PUT.apply(plan, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "byre"}])
    first, named, back = plan["talk-00m20s-000200"][0], plan["action-00m30s-000300"][0], plan["action-00m50s-000500"][0]
    # the first shot of each visit that does not name them has them added; a shot that names them is overridden
    assert {"name": "Tam", "at": "in the cot", "pose": "lying"} in first["people"]
    assert [q for q in named["people"] if q["name"] == "Tam"] == [{"name": "Tam", "pose": "lying", "at": "in the cot"}]
    assert named["pose"]["Tam"] == "lying" and {"name": "Tam", "at": "in the cot", "pose": "lying"} in back["people"]
    assert "holding Tam" not in first["picture"] and first["picture"].startswith("Ann stands near the cot, on the right")
    assert plan["quiet-00m05s-000050"][0] == PLAN["quiet-00m05s-000050"][0] and n >= 3      # (another place is untouched)
    assert [q for q in named["people"] if q["name"] == "Ann"][0]["at"] == "near the cot"


def test_a_put_into_a_shot_that_listed_nobody_keeps_the_shots_own_people():
    """12-02: a talk shot carrying the people of the shot before got a list of the put one alone, so its speaker was
    never staged and the key framed the cot."""
    plan = json.loads(json.dumps(PLAN))
    PUT.apply(plan, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "byre"}])
    assert [q["name"] for q in plan["talk-00m20s-000200"][0]["people"]] == ["Ann", "Tam"]
    # 12-03: "people": [] is the same as no list (three of the Shepherd's lines still lost him)
    plan = json.loads(json.dumps(PLAN))
    plan["talk-00m20s-000200"][0]["people"] = []
    PUT.apply(plan, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "byre"}])
    assert [q["name"] for q in plan["talk-00m20s-000200"][0]["people"]] == ["Ann", "Tam"]


def test_a_put_with_no_place_is_for_where_the_thing_is_and_a_time_bounds_it():
    plan = json.loads(json.dumps(PLAN))
    PUT.apply(plan, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "", "from": 25.0, "to": 45.0}])
    assert not any(q.get("name") == "Tam" for q in plan["talk-00m20s-000200"][0].get("people") or [])     # (before its time)
    assert [q["pose"] for q in plan["action-00m30s-000300"][0]["people"] if q["name"] == "Tam"] == ["lying"]
    assert not any(q.get("name") == "Tam" for q in plan["action-00m50s-000500"][0]["people"])
    assert PUT.seconds("talk-01m03s-000632") == 63.0


def test_the_command_keeps_what_is_put_with_the_book(tmp_path):
    book = tmp_path / "a_made_up_tale"
    book.mkdir()
    (book / "book.txt").write_text("A tale.")
    (book / "book.cast.json").write_text(json.dumps({"characters": [{"name": "Ann"}, {"name": "Little Tam"}]}))
    bc = [sys.executable, "-m", "tts_reader.bookcaster"]
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(bc + ["put", str(book), "tam", "in the cot", "--place", "byre", "--from", "0:25"], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0 and "Little Tam: lying in the cot (in byre) from 0:25" in r.stdout, r.stdout + r.stderr
    assert PUT.read(book) == [{"who": "Little Tam", "at": "in the cot", "pose": "lying", "place": "byre", "from": 25.0, "to": None}]
    r = subprocess.run(bc + ["put", str(book), "nobody", "in the cot"], capture_output=True, text=True, cwd=root)
    assert r.returncode != 0 and "no character" in r.stderr
    r = subprocess.run(bc + ["put", str(book), "--clear"], capture_output=True, text=True, cwd=root)
    assert "nobody is put by hand" in r.stdout and not (book / "put.json").exists()


def test_a_shot_directed_by_hand_is_seen_as_the_maker_says_and_nobody_holds_someone_put_elsewhere():
    plan = json.loads(json.dumps(PLAN))
    plan["action-00m30s-000300"][0]["people"][0].update(holds="Tam", state="holding Tam close")
    plan["action-00m30s-000300"][0].update(framing="medium", picture="Ann stands near the cot.", keyshot="Ann stands near the cot.")
    assert PUT.shot_at(plan, 33) == "action-00m30s-000300" and PUT.shot_at(plan, 2) is None
    done = PUT.apply_shots(plan, [{"t": 31.0, "words": "Ann, close, smiling down into the cot", "framing": "close"}])
    PUT.apply(plan, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "byre"}])
    sh = plan["action-00m30s-000300"][0]
    assert done == ["action-00m30s-000300"] and sh["framing"] == "close" and sh["_directed"]
    assert sh["picture"] == sh["keyshot"] == sh["action"] == "Ann, close, smiling down into the cot"
    ann = next(q for q in sh["people"] if q["name"] == "Ann")
    assert "holds" not in ann and "state" not in ann and ann["at"] == "near the cot"


def test_the_shot_command_keeps_its_directions_beside_what_is_put(tmp_path):
    book = tmp_path / "a_made_up_tale"
    book.mkdir()
    (book / "book.txt").write_text("A tale.")
    bc = [sys.executable, "-m", "tts_reader.bookcaster"]
    root = Path(__file__).resolve().parents[2]
    subprocess.run(bc + ["put", str(book), "Tam", "in the cot"], capture_output=True, text=True, cwd=root)
    r = subprocess.run(bc + ["shot", str(book), "0:31", "Ann, close, smiling", "--framing", "close"], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0 and "0:31 (close): Ann, close, smiling" in r.stdout, r.stdout + r.stderr
    assert PUT.read_shots(book) == [{"t": 31.0, "words": "Ann, close, smiling", "framing": "close"}] and len(PUT.read(book)) == 1
    r = subprocess.run(bc + ["shot", str(book), "0:31", "--clear"], capture_output=True, text=True, cwd=root)
    assert "no shot" in r.stdout and len(PUT.read(book)) == 1          # (what is put stays)


def test_someone_put_elsewhere_is_no_longer_in_anothers_arms_in_any_of_the_shots_words():
    plan = json.loads(json.dumps(PLAN))
    sh = plan["action-00m30s-000300"][0]
    sh.update(picture="Tam lies in Ann's arms on the left, facing upward; Ann stands near the cot.",
              keyshot="Ann stands near the cot, holding Tam close.")
    sh["people"][1]["state"] = "resting in Ann's arms"
    PUT.apply(plan, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "byre"}])
    assert sh["picture"].startswith("Tam is lying in the cot on the left") and "holding Tam" not in sh["keyshot"]
    assert "state" not in next(q for q in sh["people"] if q["name"] == "Tam")


def test_the_keys_are_told_a_baby_is_a_baby_a_room_is_a_room_and_a_directed_shot_first(tmp_path):
    sys.path.insert(0, str(A / "redraw"))
    sys.path.insert(0, str(A))
    import redraw as RD
    import story_keys as SK
    assert SK.person_noun("a boy of about 0, wispy hair, wearing a wrap") == "baby"
    assert SK.person_noun("a boy of about 12, messy hair") == "boy" and SK.person_noun("a tall, slim young man") == "man"
    cast = {"a": {"noun": "baby", "trigger": "chr_tam", "wear": "; a baby of about 0, wrapped in a white wrap"}}
    ppl = [("a", [0.3, 0.5, 0.8, 1.0], 70.0, "lying on the back on top of the made bed, no bedclothes over the body", 70.0, "left")]
    p = RD.image_prompt("medium", ppl, "", "Indoors at night, a byre", "", cast=cast, with_body=True, facts=True,
                        shot={"people": {"a": {"joints2d": {"hand_l": [1, 1, 1], "lowerarm_l": [1, 1, 1]}}}})
    assert "a tiny newborn lying on its back" in p and "made bed" not in p and "wears ;" not in p
    assert "in their sleeves" not in p and "wrapped in a white wrap" in p
    assert "out of doors" not in p and "the room behind them" in p
    sd = tmp_path / "pl_g01"
    sd.mkdir()
    (sd / "spec_round0.json").write_text(json.dumps({"cameras": [
        {"name": "s01", "moment": "Ann, close, smiling down into the cot", "directed": True}, {"name": "s02", "moment": "x"}]}))
    assert RD.directed_words(sd, "s01") == "What this picture shows, before everything else: Ann, close, smiling down into the cot."
    assert RD.directed_words(sd, "s02") == ""
    src = (A / "redraw" / "redraw.py").read_text()
    assert 'not (ssp.get("world") or {}).get("inside")' in src


def test_the_video_is_made_from_the_plan_as_directed_by_hand(tmp_path):
    sys.path.insert(0, str(A.parent))
    import engine_flow as EF
    book = tmp_path / "a_made_up_tale"
    book.mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN))
    assert EF.directed_plan(book, plan, log=lambda m: None) == plan
    PUT.write(book, [{"who": "Tam", "at": "in the cot", "pose": "lying", "place": "byre"}],
              [{"t": 31.0, "words": "Ann, close, smiling down into the cot", "framing": "close"}])
    out = EF.directed_plan(book, plan, log=lambda m: None)
    got = json.loads(out.read_text())
    assert out != plan and got["action-00m30s-000300"][0]["action"] == "Ann, close, smiling down into the cot"
    assert json.loads(plan.read_text()) == PLAN                          # (the director's own plan is untouched)


def test_a_directed_shot_has_the_people_its_words_name():
    import put as PUT
    plan = {"talk-02m40s-001600": [{"place": "Stable", "people": [{"name": "The Shepherd", "side": "left"},
                                                                    {"name": "The Youngest Shepherd"}]}],
            "talk-02m46s-001663": [{"place": "Stable", "people": []}],
            "quiet-01m36s-000961": [{"place": "Stable", "people": [{"name": "Mary", "side": "centre"},
                                                                     {"name": "Baby Jesus"}]}],
            "action-00m24s-000245": [{"place": "Fields", "people": [{"name": "The Shepherd"},
                                                                      {"name": "The Oldest Shepherd"}]}]}
    PUT.apply_shots(plan, [{"t": 166, "words": "Mary, close: she smiles down at Baby Jesus in the manger",
                            "framing": "close"},
                           {"t": 24, "words": "An angel fills the sky; the three shepherds small below"}])
    assert [q["name"] for q in plan["talk-02m46s-001663"][0]["people"]] == ["Mary", "Baby Jesus"]
    # (words that name no one by name keep the plan's people)
    assert [q["name"] for q in plan["action-00m24s-000245"][0]["people"]] == ["The Shepherd", "The Oldest Shepherd"]
    assert PUT.named_in("the shepherd's dog", ["The Shepherd"]) == ["The Shepherd"]
    assert PUT.named_in("Maryland", ["Mary"]) == []



def test_a_timed_put_enters_them_mid_visit():
    # (the Byre visit from 0:20 runs on through 0:30: a put for 0:25-0:35 enters them at 0:30, its first shot)
    plan = json.loads(json.dumps(PLAN))
    PUT.apply(plan, [{"who": "Sky", "at": "high above the cot", "pose": "standing", "place": "byre", "from": 25.0, "to": 35.0}])
    assert {"name": "Sky", "at": "high above the cot", "pose": "standing"} in plan["action-00m30s-000300"][0]["people"]
    assert not any(q.get("name") == "Sky" for q in plan["talk-00m20s-000200"][0].get("people") or [])
    assert not any(q.get("name") == "Sky" for q in plan["action-00m50s-000500"][0].get("people") or [])
