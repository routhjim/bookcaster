"""A shot keeps the key it had when the restage of its scene gives it none (11-29)."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A))
import story_keys as SK  # noqa: E402


def test_a_key_lost_in_the_restage_is_put_back_with_its_facts(tmp_path):
    keys = tmp_path / "keys"
    keys.mkdir()
    for i in ("s1", "s2"):
        (keys / f"{i}_s0.png").write_bytes(b"old " + i.encode())
        (keys / f"{i}.shot_facts.json").write_text(json.dumps({"visible": [i]}))
    aside = SK.keys_aside(keys, tmp_path / "keep", ["s1", "s2", "s3"])
    # the restage: s1 drawn anew, s2 left without a key, s3 never had one
    (keys / "s1_s0.png").write_bytes(b"new s1")
    (keys / "s2_s0.png").unlink()
    (keys / "s2.shot_facts.json").unlink()
    rows_p = tmp_path / "keys.json"
    rows_p.write_text(json.dumps([{"shot": "s1", "key": True, "why": ""}, {"shot": "s2", "key": False, "why": "face"},
                                  {"shot": "s3", "key": False, "why": "not staged"}]))
    assert SK.keys_back(keys, aside, rows_p) == ["s2"]
    assert (keys / "s2_s0.png").read_bytes() == b"old s2" and (keys / "s2.shot_facts.json").exists()
    assert (keys / "s1_s0.png").read_bytes() == b"new s1"          # a new key is not replaced by the old one
    rows = {r["shot"]: r for r in json.loads(rows_p.read_text())}
    assert rows["s2"]["key"] is True and "before the restage" in rows["s2"]["kept"] and "face" in rows["s2"]["kept"]
    assert rows["s3"]["key"] is False and not (keys / "s3_s0.png").exists()
    assert "keys_back(self.keys, had[p]" in (A / "story_keys.py").read_text()
