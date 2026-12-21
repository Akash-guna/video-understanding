import sys

import pytest

from scripts import reproduce_planner as launcher


@pytest.mark.parametrize("name", launcher.SERIES)
def test_preview_only(name, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["preview", name])
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **kw: "abc123")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected submit"))
    launcher.main()
    preview = capsys.readouterr().out
    assert "MAX_VIDEOS=100" in preview and "SEED=42" in preview
    assert "--max-steps 10 --max-images-sent 15" in preview
    assert launcher.SERIES[name][1] in preview


def test_current_controls_are_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **kw: "abc123")
    a, b = [launcher.plan(k, tmp_path, True)[1] for k in ("static", "compression")]
    assert a["OUT_ROOT"] != b["OUT_ROOT"]
    assert "examples" in a["VARIANTS"] and "examples" in b["VARIANTS"]


def test_isolated_checkout_and_resume(tmp_path, monkeypatch):
    # Exercise the real git operations with a temporary repository and a fake scheduler.
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("/data\n/results/\n/logs/\n")
    git("add", ".gitignore")
    git("-c", "user.name=test", "-c", "user.email=test@example.org",
        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    data = tmp_path / "data" / "agqa"
    for folder in ("questions", "videos", "svt"):
        (data / folder).mkdir(parents=True)
    for name in ("test_balanced.txt", "answer_vocabulary.json"):
        (data / "questions" / name).touch()
    binary = tmp_path / "sbatch"
    binary.write_text('#!/bin/sh\necho "$PWD $VARIANTS $*" >> "$OUT_ROOT.log"\n')
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + launcher.os.environ["PATH"])
    monkeypatch.setattr(launcher, "__file__", str(tmp_path / "scripts" / "preview.py"))
    monkeypatch.setattr(sys, "argv", ["preview", "compression", "--current", "--submit"])
    launcher.main()
    launcher.main()
    log, = (tmp_path / "results").glob("planner/*/compression.log")
    assert log.read_text().count("checkout examples compressed guided --parsable") == 2
    assert (log.parent / "checkout/data").samefile(tmp_path / "data")
