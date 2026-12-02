"""The stretch's LoRAs include who the book's own staging puts into it (shot_flow.put_people, 12-01)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shot_flow  # noqa: E402


def test_put_people_by_time(tmp_path):
    (tmp_path / "put.json").write_text(json.dumps({"put": [
        {"who": "Baby Jesus", "at": "in the manger", "from": None, "to": None},
        {"who": "The Angel", "at": "high above the fields", "from": 24.0, "to": 26.0},
        {"who": "Mary", "at": "near the manger", "from": 166.0, "to": 167.0}]}))
    assert shot_flow.put_people(tmp_path) == {"Baby Jesus", "The Angel", "Mary"}
    assert shot_flow.put_people(tmp_path, 0, 60) == {"Baby Jesus", "The Angel"}
    assert shot_flow.put_people(tmp_path, 100, 200) == {"Baby Jesus", "Mary"}
    assert shot_flow.put_people(tmp_path / "none") == set()
