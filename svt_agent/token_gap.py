"""Account for the paired SVT minus video-only token gap from saved AGQA traces."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

if __package__:
    from .analyze_agqa import MODES, load_run
else:
    from analyze_agqa import MODES, load_run


PARTS = {
    "initial": "Initial planner prompt",
    "repeated": "Initial size repeated on matched follow-ups",
    "growth": "Net prompt growth on matched follow-ups",
    "output": "Matched planner completions",
    "extra_input": "Unmatched planner prompts",
    "extra_output": "Unmatched planner completions",
    "selector_input": "Example selector prompts",
    "selector_output": "Example selector completions",
    "compressor_input": "Example compressor prompts",
    "compressor_output": "Example compressor completions",
    "other_input": "Remaining prompts (may include images)",
    "other_output": "Remaining completions",
}


def split_calls(trace, metrics):
    calls = trace["cost"]["calls"]
    planner = [c for c in calls if c["role"] == "planner"]
    other = [c for c in calls if c["role"] != "planner"]
    if not planner:
        raise ValueError("missing planner calls")
    for call in calls:
        if call["prompt_tokens"] <= 0 or call["completion_tokens"] < 0:
            raise ValueError("invalid or unavailable usage")
        count = call.get("reasoning_tokens")
        if count is not None and not 0 <= count <= call["completion_tokens"]:
            raise ValueError("invalid reasoning usage")
    total = sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls)
    if total != metrics["total_tokens"] or len(calls) != metrics.get("llm_calls", len(calls)):
        raise ValueError("trace disagrees with recorded usage")
    return planner, other


def components(planner, other, matched):
    initial = planner[0]["prompt_tokens"]
    selector = [c for c in other if c["role"] == "selector"]
    compressor = [c for c in other if c["role"] == "compressor"]
    other = [c for c in other if c["role"] not in ("selector", "compressor")]
    return {
        "initial": initial,
        "repeated": initial * (matched - 1),
        "growth": sum(c["prompt_tokens"] - initial for c in planner[1:matched]),
        "output": sum(c["completion_tokens"] for c in planner[:matched]),
        "extra_input": sum(c["prompt_tokens"] for c in planner[matched:]),
        "extra_output": sum(c["completion_tokens"] for c in planner[matched:]),
        "selector_input": sum(c["prompt_tokens"] for c in selector),
        "selector_output": sum(c["completion_tokens"] for c in selector),
        "compressor_input": sum(c["prompt_tokens"] for c in compressor),
        "compressor_output": sum(c["completion_tokens"] for c in compressor),
        "other_input": sum(c["prompt_tokens"] for c in other),
        "other_output": sum(c["completion_tokens"] for c in other),
    }


def growth_by_action(trace, planner, matched):
    # The last N assistant messages are live planner calls, after any chat examples.
    replies = [m for m in trace.get("messages", []) if m["role"] == "assistant"]
    replies = replies[-len(planner):] if len(replies) >= len(planner) else []
    result = Counter()
    for i in range(1, matched):
        label = "unknown"
        if replies:
            tools = replies[i - 1].get("tool_calls") or []
            names = {t["function"]["name"] for t in tools}
            label = " + ".join(sorted(names)) or "no tool"
        # A change at turn i enters each remaining prompt in the telescoping sum.
        delta = planner[i]["prompt_tokens"] - planner[i - 1]["prompt_tokens"]
        result[label] += delta * (matched - i)
    return result


def paired(run):
    rows, skipped, seen = [], Counter(), set()
    for record in run["records"]:
        qid = record["question_id"]
        if qid in seen:
            raise ValueError(f"duplicate question ID {qid}")
        seen.add(qid)
        traces = [run["traces"].get((qid, key)) for key, _, _ in MODES]
        if any(record[key].get("error") for key, _, _ in MODES):
            skipped["evaluation error"] += 1
            continue
        if not all(traces):
            skipped["missing trace"] += 1
            continue
        try:
            sides = [split_calls(trace, record[key])
                     for trace, (key, _, _) in zip(traces, MODES)]
        except (KeyError, TypeError, ValueError) as exc:
            skipped[str(exc)] += 1
            continue
        matched = min(len(p) for p, _ in sides)
        svt, video = [components(p, o, matched) for p, o in sides]
        row = {"question_id": qid, "matched_calls": matched,
               "extra_calls": len(sides[0][0]) - len(sides[1][0])}
        row.update({key: svt[key] - video[key] for key in PARTS})
        row["gap"] = sum(row[k] for k in PARTS)
        row["completion_gap"] = (row["output"] + row["extra_output"] + row["selector_output"]
                                 + row["compressor_output"] + row["other_output"])
        row["prompt_gap"] = row["gap"] - row["completion_gap"]
        counts = [[c.get("reasoning_tokens") for c in p] for p, _ in sides]
        row["planner_reasoning_gap"] = (
            None if any(None in values for values in counts)
            else sum(counts[0]) - sum(counts[1]))
        changes, baseline = [growth_by_action(t, p, matched)
                             for t, (p, _) in zip(traces, sides)]
        changes.subtract(baseline)  # keep negative contributions
        row.update({"after_" + name: amount for name, amount in changes.items()})
        rows.append(row)
    return rows, skipped


def report(rows, skipped):
    print(f"{len(rows)} complete pairs, {sum(skipped.values())} excluded {dict(skipped)}")
    if not rows:
        return
    print("Mean tokens per question, SVT minus video-only")
    for key, label in PARTS.items():
        print(f"  {label:48} {mean(r[key] for r in rows):+12,.2f}")
    gaps = [r["gap"] for r in rows]
    print(f"Total mean {mean(gaps):+,.2f}   median {median(gaps):+,.2f}")
    print(f"  Mean input gap {mean(r['prompt_gap'] for r in rows):+,.2f}"
          f"   mean generated output gap {mean(r['completion_gap'] for r in rows):+,.2f}")
    print("Matched growth by preceding action (included above, descriptive only)")
    actions = {k for r in rows for k in r if k.startswith("after_")}
    for key in sorted(actions):
        print(f"  {key[6:]:48} {mean(r.get(key, 0) for r in rows):+12,.2f}")
    known = [r["planner_reasoning_gap"] for r in rows if r["planner_reasoning_gap"] is not None]
    value = f"{mean(known):+,.2f}" if known else "unavailable"
    print(f"Planner reasoning subset of completions ({len(known)}/{len(rows)} pairs) {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--csv", type=Path, help="write per-question differences")
    args = parser.parse_args()
    run = load_run(args.run)
    if run is None:
        parser.error(f"missing {args.run / 'per_question.jsonl'}")
    rows, skipped = paired(run)
    report(rows, skipped)
    if not rows:
        parser.error("no usable pairs")
    if args.csv:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with args.csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=keys, restval=0)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
