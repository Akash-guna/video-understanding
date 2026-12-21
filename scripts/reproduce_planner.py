"""Prepare a Section 7 run in a separate checkout. Preview only by default."""
import argparse
import os
import shlex
import subprocess
from pathlib import Path

# Reference implementations for the original series, before later prompt/validation changes.
SERIES = {
    "static": ("3ed0f71", "base examples meta", "selection"),
    "rules": ("8a22b9d", "dynamic", "selection"),
    "hybrid": ("ff4ff61", "hybrid", "selection"),
    "compression": ("7672f85", "examples compressed guided", "compression"),
}


def plan(name, root, current=False):
    ref, variants, group = SERIES[name]
    if current:
        ref = "HEAD"
    revision = subprocess.check_output(["git", "rev-parse", "--verify", ref + "^{commit}"],
                                       cwd=root, text=True).strip()
    output = root / "results" / "planner" / revision / group
    env = dict(MODEL_KEY="qwen35-4b", MAX_VIDEOS="100", SEED="42", QUESTIONS_PER_VIDEO="1",
               THINKING="off", VARIANTS=variants, EXAMPLES="svt_agent/examples.json",
               OUT_ROOT=str(output), EXTRA_ARGS="--max-steps 10 --max-images-sent 15")
    return revision, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=SERIES)
    parser.add_argument("--current", action="store_true", help="use the current committed implementation")
    parser.add_argument("--submit", action="store_true", help="create worktree and submit one Slurm job")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    revision, settings = plan(args.series, root, args.current)
    work = root / "results" / "planner" / revision / "checkout"
    cmd = ["sbatch", "--parsable", "--time=06:00:00", "hpc/eval_agqa.slurm"]
    print("Revision", revision)
    print("Working directory", work)
    print(shlex.join(["env", *(f"{k}={v}" for k, v in settings.items()), *cmd]))
    if not args.submit:
        return
    data = root / "data"
    for item in ("questions/test_balanced.txt", "questions/answer_vocabulary.json", "videos", "svt"):
        if not (data / "agqa" / item).exists():
            parser.error(f"missing data/agqa/{item}")
    if not work.exists():
        work.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "worktree", "add", "--detach", str(work), revision],
                       cwd=root, check=True)
    if not (work / ".git").is_file() or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=work, text=True).strip() != revision:
        parser.error(f"unexpected checkout at {work}")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=work):
        parser.error(f"local changes in {work}")
    if not (work / "data").exists():
        (work / "data").symlink_to(data, target_is_directory=True)
    if not (work / "data").samefile(data):
        parser.error(f"unexpected data directory in {work}")
    (work / "logs").mkdir(exist_ok=True)
    subprocess.run(cmd, cwd=work, env=dict(os.environ, **settings, PROJ_DIR=str(work)), check=True)


if __name__ == "__main__":
    main()
