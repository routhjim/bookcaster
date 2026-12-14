"""A book's own direction for its film (<book>/direction.txt) reaches the planning prompts (tools/registry.py
Book.direction): a song's direction says only how it sounds, and its film's places were drawn without what the song
is about (12-14: a Christmas shanty's ship and cabin drawn bare)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import registry as RG  # noqa: E402


def test_the_books_own_direction_comes_first_then_the_songs(tmp_path):
    (tmp_path / "direction.txt").write_text("A Christmas shanty:\n the ship is dressed for Christmas.\n")
    (tmp_path / "song.json").write_text(json.dumps({"direction": "fiddle and accordion", "tags": "shanty"}))
    d = RG.Book(tmp_path).direction()
    assert "A Christmas shanty: the ship is dressed for Christmas. fiddle and accordion" in d
    assert "style notes: shanty" in d


def test_a_book_with_only_its_own_direction_and_one_with_none(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "direction.txt").write_text("Bleak midwinter throughout.")
    assert "Bleak midwinter throughout." in RG.Book(tmp_path / "a").direction()
    assert RG.Book(tmp_path / "b").direction() == ""
