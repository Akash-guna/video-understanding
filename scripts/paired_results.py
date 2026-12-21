"""Rebuild the paired AGQA paper tables from saved per_question.jsonl files."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

MODES = ("svt", "video_only")


def load(directory, expected):
    path = directory / "per_question.jsonl"
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = row["question_id"]
                if not isinstance(key, str) or not key:
                    raise ValueError("missing question ID")
                if key in records:
                    raise ValueError(f"duplicate question ID {key}")
                for field in ("question", "video_id", "gold_answer"):
                    if not row[field]:
                        raise ValueError(f"missing {field}")
                for mode in MODES:
                    data = row[mode]
                    if not isinstance(data["correct"], bool):
                        raise ValueError(f"invalid {mode} correctness")
                    for field in ("total_tokens", "images_sent", "image_pixels_sent"):
                        if type(data[field]) is not int or data[field] < 0:
                            raise ValueError(f"invalid {mode} {field}")
                records[key] = row
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not records or len(records) != expected:
        raise ValueError(f"{path}: expected {expected} pairs, found {len(records)}")
    return records


def report(directories, expected):
    lines = [
        "| Run | Mode | N | Accuracy | Mean tokens | Mean images | Forced | Errors | Routes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    pixels = ["", "Mean pixels saved per question (video only minus SVT), including error rows.",
              "", "| Run | SVT correct | SVT incorrect | All pairs |", "|---|---:|---:|---:|"]
    reference = None
    for directory in directories:
        records = load(directory, expected)
        sample = {key: (r["video_id"], r["question"], r["gold_answer"])
                  for key, r in records.items()}
        if reference is not None and sample != reference:
            raise ValueError(f"{directory}: sample differs from {directories[0]}")
        reference = sample
        for mode in MODES:
            group = [r[mode] for r in records.values()]
            routes = Counter(r.get("selection_route") or "unrecorded" for r in group)
            counts = ", ".join(f"{k}={v}" for k, v in sorted(routes.items()))
            forced = sum(r.get("stop") == "forced_answer" for r in group)
            errors = sum(bool(r.get("error")) for r in group)
            lines.append(f"| {directory.name} | {mode} | {len(group)} | "
                         f"{mean(r['correct'] for r in group):.1%} | "
                         f"{mean(r['total_tokens'] for r in group):,.0f} | "
                         f"{mean(r['images_sent'] for r in group):.2f} | "
                         f"{forced} | {errors} | {counts} |")
        cells = []
        for outcome in (True, False, None):
            diffs = [r["video_only"]["image_pixels_sent"] - r["svt"]["image_pixels_sent"]
                     for r in records.values() if outcome is None or r["svt"]["correct"] == outcome]
            cells.append(f"{mean(diffs):+,.2f} (n={len(diffs)})" if diffs else "n/a")
        pixels.append(f"| {directory.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines + pixels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--expected", type=int, required=True, help="paired questions per run")
    args = parser.parse_args()
    try:
        print(report(args.directories, args.expected))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
