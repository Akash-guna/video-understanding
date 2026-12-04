#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def load_records(path):
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", help="Path to per_question.jsonl")
    args = parser.parse_args()

    combinations = {
        (True, True): [],
        (True, False): [],
        (False, True): [],
        (False, False): [],
    }

    for record in load_records(args.jsonl):
        svt_correct = bool(record["svt"]["correct"])
        video_correct = bool(record["video_only"]["correct"])
        combinations[(svt_correct, video_correct)].append(record)

    # Table 1: number of questions
    print("\nTable 1 — Correctness counts\n")
    print("|                     | Video correct | Video wrong |")
    print("|---------------------|--------------:|------------:|")
    print(
        f"| SVT correct         | {len(combinations[(True, True)])} "
        f"| {len(combinations[(True, False)])} |"
    )
    print(
        f"| SVT wrong           | {len(combinations[(False, True)])} "
        f"| {len(combinations[(False, False)])} |"
    )

    def total(records, mode, metric):
        return sum(int(record[mode].get(metric, 0) or 0) for record in records)

    tt = combinations[(True, True)]
    tf = combinations[(True, False)]
    ft = combinations[(False, True)]
    ff = combinations[(False, False)]

    svt_right = tt + tf
    svt_wrong = ft + ff
    video_right = tt + ft
    total_records = len(tt) + len(tf) + len(ft) + len(ff)

    def accuracy(correct_count):
        return correct_count / total_records if total_records else 0.0

    print("\nTable 2 — Overall accuracy\n")
    print("| Mode | Correct | Total | Accuracy |")
    print("|---|---:|---:|---:|")
    print(
        f"| SVT | {len(svt_right)} | {total_records} "
        f"| {accuracy(len(svt_right)):.2%} |"
    )
    print(
        f"| Video-only | {len(video_right)} | {total_records} "
        f"| {accuracy(len(video_right)):.2%} |"
    )

    groups = [tt, tf, ft, ff, svt_right, svt_wrong]

    def savings(records, metric):
        """Positive means SVT used less than video-only; negative means it used more."""

        return total(records, "video_only", metric) - total(records, "svt", metric)

    def print_savings_table(number, title, metric, row_label):
        print(f"\nTable {number} — {title}\n")
        print(
            "| Metric | SVT right / Video right | SVT right / Video wrong "
            "| SVT wrong / Video right | SVT wrong / Video wrong "
            "| SVT right overall | SVT wrong overall |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|")
        values = " | ".join(f"{savings(group, metric):,}" for group in groups)
        print(f"| {row_label} | {values} |")

    print_savings_table(
        3,
        "Images saved by SVT",
        "images_sent",
        "Images saved by SVT",
    )
    print_savings_table(
        4,
        "Pixels saved by SVT",
        "image_pixels_sent",
        "Pixels saved by SVT",
    )

    print("\nPositive savings mean SVT used fewer resources; negative savings mean SVT used more.")


if __name__ == "__main__":
    main()
