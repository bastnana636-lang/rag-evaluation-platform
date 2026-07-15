from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.platform import ensure_virtualenv, find_listening_pid, get_python_command


def test_get_python_command_prefers_python3(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/python3" if cmd == "python3" else None)
    assert get_python_command() == "python3"


def test_find_listening_pid_returns_none_when_lsof_missing():
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="")):
        assert find_listening_pid(8000) is None


def test_ensure_virtualenv_creates_missing_environment(tmp_path):
    target = tmp_path / ".venv" / "bin" / "python"

    def fake_run(cmd, check=False, capture_output=False, text=False):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("#!/bin/sh\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with patch("subprocess.run", side_effect=fake_run):
        python_path = ensure_virtualenv(tmp_path, python_cmd="python3")

    assert python_path == str(target)
    assert target.exists()
