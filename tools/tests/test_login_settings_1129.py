"""11-29: a job started from a shell without the BOOKCASTER_* settings takes them from the user's login settings."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tts_reader import bookcaster as B  # noqa: E402


def test_the_login_settings_fill_what_the_shell_lacks(tmp_path, monkeypatch):
    d = tmp_path / ".config" / "environment.d"
    d.mkdir(parents=True)
    (d / "50-x.conf").write_text('BOOKCASTER_DIRECTOR_URL="http://10.0.0.9:1/v1/chat/completions"\nOTHER=1\n'
                                 "BOOKCASTER_LLM_MODEL=from-file\n")
    monkeypatch.delenv("BOOKCASTER_DIRECTOR_URL", raising=False)
    monkeypatch.setenv("BOOKCASTER_LLM_MODEL", "from-shell")
    monkeypatch.delenv("OTHER", raising=False)
    B._settings_of_the_login(tmp_path)
    assert os.environ["BOOKCASTER_DIRECTOR_URL"] == "http://10.0.0.9:1/v1/chat/completions"
    assert os.environ["BOOKCASTER_LLM_MODEL"] == "from-shell" and "OTHER" not in os.environ
    monkeypatch.delenv("BOOKCASTER_DIRECTOR_URL")
