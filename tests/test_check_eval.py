import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from hpc import check_eval


@pytest.fixture
def project(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1]
    (tmp_path / "logs").mkdir()
    for file in ("hpc/common.sh", "hpc/eval_agqa.slurm", "hpc/check_eval.py", "svt_agent/examples.py"):
        (tmp_path / file).parent.mkdir(exist_ok=True)
        shutil.copy(source / file, tmp_path / file)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(check_eval, "command", lambda *args: "")
    return tmp_path


def test_pending_job_wins_over_old_log(project, capsys, monkeypatch):
    Path("logs/eval_agqa_123.out").write_text("old error")
    outputs = {"squeue": "125|eval-agqa|PENDING|0:00|(Resources)",
               "sacct": "124|eval-agqa|FAILED|00:00:02|1:0"}
    monkeypatch.setattr(check_eval, "command", lambda *args: outputs.get(args[0], ""))
    check_eval.main([])
    text = capsys.readouterr().out
    assert "Job 125" in text and "PENDING" in text and "(Resources)" in text
    assert "old error" not in text
    check_eval.main(["124"])
    assert "FAILED" in capsys.readouterr().out


def test_unknown_variant_submitted_before_update(project, capsys):
    Path("logs/eval_agqa_42.out").write_text("unknown variant 'compressed' (use base, examples)\n")
    check_eval.main([])
    text = capsys.readouterr().out
    assert "compressed support in checkout: yes" in text
    assert "rejected variant 'compressed'" in text
    assert "copied at submission" in text


def test_server_failure(project, capsys):
    Path("logs/eval_agqa_80.out").write_text("starting vLLM\nvLLM exited; last log lines:")
    Path("logs/vllm_qwen35-4b_80.log").write_text("server could not initialize\n")
    check_eval.main(["80"])
    text = capsys.readouterr().out
    assert "startup failed" in text and "server could not initialize" in text


def test_paired_progress_and_integrity(project, capsys):
    root = Path("results/agqa_question_compression/run")
    folder = root / "guided"
    folder.mkdir(parents=True)
    Path("logs/eval_agqa_100.out").write_text(f"=== guided -> {folder} ===\n")
    (folder / "manifest.json").write_text('{"max_videos":100,"questions_per_video":1}')
    row = {"question_id": "A-1", "svt": {"correct": False, "error": "invalid query"},
           "video_only": {"correct": True}}
    result = folder / "per_question.jsonl"
    valid = json.dumps(row) + "\n"
    result.write_text(valid)
    check_eval.main([])
    text = capsys.readouterr().out
    assert "1 unique paired questions" in text and "maximum 100" in text
    assert "invalid query" in text and "video_only 100.0%" in text
    result.write_text(valid + "{bad\n" + valid)
    (folder / "summary.json").write_text('{"questions_completed":2}')
    check_eval.main(["--run-dir", str(root)])
    text = capsys.readouterr().out
    assert "line numbers [2]" in text and "duplicate IDs" in text
    assert "count mismatch" in text and "Recorded accuracy" not in text
    assert result.read_text() == valid + "{bad\n" + valid


def test_failure_automatically_diagnosed_and_exit_preserved(project):
    data = Path("data/agqa")
    (data / "questions").mkdir(parents=True)
    (data / "svt").mkdir()
    for name in ["test_balanced.txt", "answer_vocabulary.json"]:
        (data / "questions" / name).touch()
    env = dict(os.environ, SLURM_JOB_ID="456", SLURM_SUBMIT_DIR=str(project),
               PROJ_DIR=str(project), VARIANTS="unknown-test", USER="tester")
    log = Path("logs/eval_agqa_456.out")
    with log.open("w") as stream:
        proc = subprocess.run(["bash", "hpc/eval_agqa.slurm"], env=env, stdout=stream,
                              stderr=subprocess.STDOUT)
    assert proc.returncode == 1
    assert "rejected variant 'unknown-test'" in log.read_text()
    assert "script exit code 1" in log.read_text()


def test_previous_exit_status_without_scheduler(project, capsys):
    Path("logs/eval_agqa_90.out").write_text(
        "AGQA launch checkout abcd, variants guided\n=== AGQA diagnostics ===\n"
        "Job 90  script exit code 0  logs/eval_agqa_90.out\n")
    check_eval.main([])
    text = capsys.readouterr().out
    assert "script exit code 0" in text and "launch checkout abcd" in text
