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
