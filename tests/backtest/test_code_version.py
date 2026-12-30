"""Uses real git, unlike test_runs.py."""

import subprocess
from pathlib import Path

import pytest

from kasauti.backtest import runs


def git(folder: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *arguments], cwd=folder, check=True)


def test_uncommitted_code_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runs, "PROJECT_ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    code = tmp_path / "src" / "a.py"
    code.write_text("1")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "x")
    commit, changed = runs._code_version()
    assert (len(commit), changed) == (40, False)
    (tmp_path / "samples.csv").write_text("not code")
    assert not runs._code_version()[1]
    (tmp_path / "src" / "new.py").write_text("2")
    assert runs._code_version()[1]
