#!/usr/bin/env python3
"""Diagnose the latest paired AGQA job or a specific Slurm job. Standard library only."""
from __future__ import annotations

import argparse
from collections import Counter
import getpass
import json
from pathlib import Path
import re
import subprocess


def command(*args):
    try:
        proc = subprocess.run(args, text=True, capture_output=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def scheduler(job_id):
    """Include queued jobs without logs and finished jobs no longer in squeue."""
    jobs = {}
    user = getpass.getuser()
    args = ["-j", str(job_id)] if job_id else ["--name=eval-agqa", "-S", "now-7days"]
    accounting = command("sacct", "-X", "-n", "-P", "-u", user, *args,
                         "--format=JobIDRaw,JobName,State,Elapsed,ExitCode")
    args = ["-j", str(job_id)] if job_id else ["--name=eval-agqa"]
    queue = command("squeue", "-h", "-u", user, *args, "-o", "%i|%j|%T|%M|%R")
    for data, label in [(accounting, "exit"), (queue, "reason/node")]:
        for line in data.splitlines():
            fields = [s.strip() for s in line.split("|")]
            if len(fields) == 5 and fields[0].isdigit():
                number, name, state, elapsed, detail = fields
                jobs[int(number)] = f"{name} {state}, elapsed {elapsed}, {label} {detail}"
    return jobs


def read_log(path, limit=65536):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - limit))
        return stream.read().decode(errors="replace")


def show_tail(path, text):
    print(f"  Last lines of {path}")
    for line in text.strip().splitlines()[-12:]:
        print("   ", line[:360])


def diagnose(text):
    """Report evidence from the job that ran, independent of today's checkout."""
    unknown = re.search(r"unknown variant '([^']+)'", text)
    if unknown:
        print(f"Submission script rejected variant {unknown[1]!r} before model startup.")
        print("  Slurm runs the script copied at submission. Update the checkout and submit a new job.")
    elif "invalid choice:" in text or "unrecognized arguments:" in text:
        print("The Python evaluator rejected an argument. Check the branch and CLI version.")
    elif "missing data/agqa/" in text:
        print("AGQA input check failed before model startup.")
    elif "different benchmark configuration" in text:
        print("Resume settings conflict with the saved manifest. Use the original settings or a fresh output root.")
    elif "Cannot compare runs" in text:
        print("Report generation failed the question ID check.")
    elif "JSONDecodeError" in text:
        print("JSON parsing failed. Check the malformed line numbers below before resuming.")
    elif "out of memory" in text.lower() or "oom_kill" in text.lower():
        print("The log reports an out-of-memory failure.")
    elif "vLLM exited" in text or "vLLM did not come up" in text:
        print("Model server startup failed.")
    elif "run failed:" in text:
        print("At least one evaluation variant failed. Check its log below.")


def inspect_variant(folder):
    """Stream a potentially still-growing file. Keep only IDs and aggregates."""
    path = folder / "per_question.jsonl"
    log_path = Path(str(folder) + ".log")
    log = read_log(log_path)
    print(f"\n{folder.name}  {folder}")
    manifest = folder / "manifest.json"
    target = None
    if manifest.is_file():
        try:
            cfg = json.loads(manifest.read_text())
            if cfg.get("max_videos"):
                target = cfg["max_videos"] * cfg.get("questions_per_video", 1)
        except (ValueError, TypeError, AttributeError):
            print("  Invalid manifest")
    if not path.is_file():
        print("  No per_question.jsonl yet")
        if log:
            diagnose(log)
            show_tail(log_path, log)
        return None

    counts = Counter()
    bad = []
    errors = Counter()
    routes = Counter()
    accepted, requested, rejections = Counter(), Counter(), Counter()
    correct = Counter()
    modes = ("svt", "video_only")
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                qid = row["question_id"]
                if not isinstance(qid, str) or not qid or not all(
                        isinstance(row.get(mode), dict) and "correct" in row[mode] for mode in modes):
                    raise ValueError("incomplete record")
            except (KeyError, TypeError, ValueError):
                bad.append(index)
                continue
            counts[qid] += 1
            for mode in modes:
                metrics = row[mode]
                correct[mode] += int(bool(metrics["correct"]))
                accepted[mode] += metrics.get("compression_accepted", 0)
                requested[mode] += metrics.get("compression_requested", 0)
                rejections.update(metrics.get("compression_rejections", {}).values())
                if metrics.get("error"):
                    errors[(mode, str(metrics["error"])[:180])] += 1
                if mode == "svt" and metrics.get("selection_route"):
                    routes[metrics["selection_route"]] += 1
    duplicates = [qid for qid, n in counts.items() if n > 1]
    print(f"  {len(counts)} unique paired questions" +
          (f" (configured maximum {target})" if target else "") +
          f", {sum(errors.values())} mode errors")
    if bad:
        print(f"  {len(bad)} malformed or incomplete rows, first line numbers {bad[:10]}")
    if duplicates:
        print(f"  {len(duplicates)} duplicate IDs, first IDs {duplicates[:10]}")
    if bad or duplicates:
        print("  Check for overlapping writers or a partial write. Metrics withheld.")
    elif counts:
        print("  Recorded accuracy " + ", ".join(f"{m} {correct[m]/len(counts):.1%}" for m in modes))
    for (mode, message), n in errors.most_common(3):
        print(f"  {mode} error ({n}x) {message}")
    if routes:
        print("  SVT routes " + ", ".join(f"{k} {v}" for k, v in routes.items()))
    for mode in modes:
        if requested[mode]:
            print(f"  {mode} accepted summaries {accepted[mode]}/{requested[mode]}")
    if rejections:
        print("  Compression rejections " + ", ".join(f"{k} {v}" for k, v in rejections.most_common()))
    summary = folder / "summary.json"
    if not summary.is_file():
        print("  No final summary yet")
    else:
        try:
            n = json.loads(summary.read_text())["questions_completed"]
            print(f"  Summary records {n}" + (" (count mismatch)" if n != len(counts) else ""))
        except (KeyError, TypeError, ValueError):
            print("  Invalid summary")
    if log and (not summary.exists() or bad or duplicates or "Traceback" in log):
        diagnose(log)
        show_tail(log_path, log)
    return set(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("job_id", type=int, nargs="?")
    target.add_argument("--run-dir", type=Path, help="inspect a settings directory directly")
    parser.add_argument("--exit-code", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    print("Checkout", command("git", "branch", "--show-current") or "(detached or unavailable)",
          command("git", "rev-parse", "--short", "HEAD"))
    script = read_log(Path("hpc/eval_agqa.slurm"))
    formats = read_log(Path("svt_agent/examples.py"))
    for name in ("compressed", "guided"):
        supported = re.search(rf"\b{name}\b", script) and f'"{name}"' in formats
        print(f"  {name} support in checkout: {'yes' if supported else 'not detected'}")

    if args.run_dir:
        folders = sorted({p.parent for p in args.run_dir.glob("*/per_question.jsonl")} |
                         {p.with_suffix("") for p in args.run_dir.glob("*.log")})
        if not folders:
            parser.error("no variant logs or results in that settings directory")
    else:
        jobs = scheduler(args.job_id) if args.exit_code is None else {}
        logs = [int(p.stem.split("_")[-1]) for p in Path("logs").glob("eval_agqa_*.out")
                if p.stem.split("_")[-1].isdigit()]
        job = args.job_id or max([*jobs, *logs], default=None)
        if job is None:
            parser.error("no eval-agqa jobs or logs found. Run from the HPC project root or pass --run-dir")
        state = jobs.get(job, "Slurm status unavailable")
        if args.exit_code is not None:
            state = f"script exit code {args.exit_code}"
        path = Path(f"logs/eval_agqa_{job}.out")
        text, _, saved = read_log(path).partition("=== AGQA diagnostics ===")
        previous = re.search(r"script exit code (\d+)", saved)
        if previous and job not in jobs and args.exit_code is None:
            state = previous[0]
        print(f"Job {job}  {state}  {path}")
        launch = re.search(r"^AGQA launch checkout .+$", text, re.M)
        if launch:
            print(launch[0])
        if "TIMEOUT" in state:
            print("Slurm stopped the job at its time limit.")
        elif "OUT_OF_MEMORY" in state:
            print("Slurm reports that the job exceeded its memory allocation.")
        if text:
            diagnose(text)
            if args.exit_code is None or args.exit_code:
                show_tail(path, text)
        else:
            print("No job output yet. Pending jobs may have no log.")
        folders = [Path(p) for p in re.findall(r"^=== \S+ -> (.+?) ===$", text, re.M)]
        if "starting vLLM" in text and not folders:
            for server in Path("logs").glob(f"vllm_*_{job}.log"):
                show_tail(server, read_log(server))
        if not folders:
            return
        print("Current files in the output directories used by this job")
    reference = None
    for folder in dict.fromkeys(folders):
        ids = inspect_variant(folder)
        if ids is not None:
            if reference is not None and ids != reference:
                print("  Question IDs differ from the first variant so far.")
            if reference is None:
                reference = ids


if __name__ == "__main__":
    main()
