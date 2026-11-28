"""11-28: at temperature 0 with a fixed seed a pose question is asked once, whatever the repeats."""
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(A / "scenes"))
import staging_pass as SP  # noqa: E402


def test_repeats_cost_one_call_at_temperature_zero(tmp_path, monkeypatch):
    ask = SP.Asker("http://x", tmp_path / "c", 3)
    calls = []

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"choices": [{"message": {"content": "sit"}}]}'
    monkeypatch.setattr(SP, "urlopen", lambda req, timeout=0: calls.append(1) or R())
    assert ask.choose("Does Orla stand or sit?", ["stand", "sit"]) == "sit"
    assert len(calls) == 1 and ask.calls == 1
    monkeypatch.setattr(SP, "TEMPERATURE", 0.4)
    assert ask.choose("Does Tam stand or sit?", ["stand", "sit"]) == "sit"
    assert len(calls) == 4                                   # (above 0 every repeat is its own call)
