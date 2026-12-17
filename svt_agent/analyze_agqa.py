#!/usr/bin/env python3
"""Diagnose paired AGQA runs written by svt_agent.eval_agqa.

Standard library only, so it runs with any python3, e.g. on a cluster login node:

  python3 svt_agent/analyze_agqa.py results/agqa_v3/*/*/
  python3 svt_agent/analyze_agqa.py results/agqa_v3/*/*/ --questions   # + every question
  python3 svt_agent/analyze_agqa.py results/agqa_v3/*/*/ --show ZAN58-1936  # one question's calls

For each run it reports:
  - accuracy of both modes, paired (which questions only one mode got right) with an exact
    sign test, and accuracy by AGQA question type;
  - how runs ended (answered, forced final answer, unanswered) and where tokens go:
    planner versus image inspector, the fixed prompt overhead of the first planner call,
    and how much the prompt grows by the last one;
  - SVT tool use and failures, with the most common query errors;
  - how many visual inspections were guided by an SVT result, i.e. looked at a time the
    SVT had returned before. This is the method's premise: geometry narrows where to look;
  - repeated identical tool calls.
With --questions it also prints each question's tool sequence in both modes. With --show QID
it prints instead that question's tool calls in both modes, each with its arguments and result.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

MODES = (("svt", "svt", "SVT"), ("video_only", "video", "video"))  # record key, trace suffix, label
CODES = {
    "list_entities": "L", "query_svt": "Q", "relate": "R", "get_video_info": "G",
    "inspect_frames": "F", "inspect_interval": "I", "verify": "V", "submit_answer": "S",
}
SVT_TOOLS = ("list_entities", "query_svt", "relate")
VISUAL_TOOLS = ("inspect_frames", "inspect_interval", "verify")
STOPS = {"answered": "answered", "forced_answer": "forced", "max_steps": "unanswered",
         "missing_submit_answer": "no label", "unparsed_tool_call": "unparsed", None: "error"}
SHOW_CHARS = 220  # --show cuts each argument and result to this many characters
LEGEND = ("L list_entities  Q query_svt  R relate  G get_video_info  F inspect_frames  "
          "I inspect_interval  V verify  S submit_answer  T plain text  "
          "| out of steps (forced turn follows); lowercase = the call failed; "
          "o = an SVT query or relate that ran but found nothing")


# ---------------------------------------------------------------- loading
def load_run(run_dir: Path) -> dict | None:
    results = run_dir / "per_question.jsonl"
    if not results.is_file():
        return None
    records = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    manifest = run_dir / "manifest.json"
    config = json.loads(manifest.read_text()) if manifest.is_file() else {}
    traces = {}
    for record in records:
        for key, suffix, _ in MODES:
            path = run_dir / "traces" / f"{record['question_id']}.{suffix}.json"
            if path.is_file():
                traces[(record["question_id"], key)] = json.loads(path.read_text())
    return {"dir": run_dir, "records": records, "config": config, "traces": traces}


def tool_events(trace: dict) -> list[dict]:
    """The run's tool calls in order, each with parsed arguments, result and success."""

    messages = trace.get("messages") or []
    question = trace.get("question")
    # In-context examples sent as chat turns come before the real question; skip them.
    start = next((i for i, m in enumerate(messages)
                  if m.get("role") == "user" and m.get("content") == question), 0)
    events: list[dict] = []
    by_id: dict = {}
    for message in messages[start + 1:]:
        role = message.get("role")
        if role == "assistant":
            calls = message.get("tool_calls") or []
            for call in calls:
                function = call.get("function") or {}
                event = {"name": function.get("name", "?"),
                         "args": _json(function.get("arguments") or "{}"),
                         "raw_args": function.get("arguments") or "",
                         "ok": None, "result": None}
                by_id[call.get("id")] = event
                events.append(event)
            if not calls and (message.get("content") or "").strip():
                events.append({"name": "<text>", "args": None, "raw_args": "", "ok": True,
                               "result": None, "text": message["content"].strip()})
        elif role == "tool":
            event = by_id.get(message.get("tool_call_id"))
            if event is not None:
                result = _json(message.get("content") or "")
                event["result"] = result
                event["ok"] = not (isinstance(result, dict) and "error" in result)
        elif role == "user" and "no steps left" in str(message.get("content", "")):
            events.append({"name": "<forced>", "args": None, "raw_args": "", "ok": True,
                           "result": None})
    return events


def _json(text: str):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- per-run measures
def is_empty(event: dict) -> bool:
    """An SVT call that ran but found nothing (same rule as svt_agent.tools)."""

    result = event["result"]
    if event["name"] not in ("query_svt", "relate") or not event["ok"] or not isinstance(
            result, dict):
        return False
    if "matches" in result:
        return not result["matches"]
    return result.get("at") in (None, []) or result.get("count") == 0


def sequence(events: list[dict]) -> str:
    out = []
    for event in events:
        if event["name"] == "<text>":
            out.append("T")
        elif event["name"] == "<forced>":
            out.append("|")
        elif is_empty(event):
            out.append("o")
        else:
            code = CODES.get(event["name"], "?")
            out.append(code.lower() if event["ok"] is False else code)
    return "".join(out)


def svt_times(result) -> list[tuple[float, float]]:
    """Times an SVT result pointed at, as [start, end] spans (a point has start == end)."""

    if not isinstance(result, dict):
        return []
    spans = []
    at = result.get("at")
    if isinstance(at, (int, float)):
        spans.append((float(at), float(at)))
    elif isinstance(at, list):
        for item in at:
            if isinstance(item, list) and len(item) == 2:
                spans.append((float(item[0]), float(item[1])))
    for match in result.get("matches") or []:
        for item in match.get("at") or []:
            if isinstance(item, list) and item:
                spans.append((float(item[0]), float(item[0])))
    return spans


def guided_inspections(events: list[dict], tolerance: float) -> tuple[int, int, int]:
    """(guided, total, before any SVT result) over visual inspection calls."""

    seen: list[tuple[float, float]] = []
    guided = total = blind = 0
    for event in events:
        name = event["name"]
        if name in ("query_svt", "relate") and event["ok"]:
            seen.extend(svt_times(event["result"]))
            continue
        if name not in VISUAL_TOOLS or event["ok"] is False:
            continue
        total += 1
        if not seen:
            blind += 1
            continue
        args = event["args"] if isinstance(event["args"], dict) else {}
        if name == "verify":  # verify inspects an earlier SVT result by construction
            guided += 1
            continue
        if name == "inspect_frames":
            wanted = [(float(t), float(t)) for t in args.get("at") or []
                      if isinstance(t, (int, float))]
        else:
            span = args.get("range") or []
            wanted = [(float(span[0]), float(span[1]))] if len(span) == 2 else []
        if any(a - tolerance <= y and x <= b + tolerance for x, y in wanted for a, b in seen):
            guided += 1
    return guided, total, blind


def repeated_calls(events: list[dict]) -> int:
    seen, repeats = set(), 0
    for event in events:
        if event["name"].startswith("<"):
            continue
        key = (event["name"], json.dumps(event["args"], sort_keys=True)
               if event["args"] is not None else event["raw_args"])
        repeats += key in seen
        seen.add(key)
    return repeats


def token_profile(trace: dict) -> dict:
    calls = (trace.get("cost") or {}).get("calls") or []
    planner = [c for c in calls if c.get("role") == "planner"]
    visual = [c for c in calls if c.get("role") != "planner"]
    tokens = lambda cs: sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0)  # noqa: E731
                            for c in cs)
    return {
        "planner_calls": len(planner),
        "planner_tokens": tokens(planner),
        "visual_tokens": tokens(visual),
        "first_prompt": planner[0].get("prompt_tokens", 0) if planner else 0,
        "last_prompt": planner[-1].get("prompt_tokens", 0) if planner else 0,
    }


def sign_test(only_a: int, only_b: int) -> float:
    """Exact two-sided sign test on the questions exactly one mode got right."""

    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def analyze(run: dict, tolerance: float) -> dict:
    records = run["records"]
    out: dict = {"n": len(records), "modes": {}}
    for key, _, _ in MODES:
        stops, tools, failed, errors, empty = (Counter(), Counter(), Counter(), Counter(),
                                               Counter())
        guided = total = blind = repeats = 0
        tokens: dict = defaultdict(float)
        sequences = {}
        for record in records:
            metrics = record.get(key) or {}
            stops[STOPS.get(metrics.get("stop"), metrics.get("stop"))] += 1
            trace = run["traces"].get((record["question_id"], key))
            if trace is None:
                sequences[record["question_id"]] = "(no trace)"
                continue
            events = tool_events(trace)
            sequences[record["question_id"]] = sequence(events)
            for event in events:
                if event["name"].startswith("<"):
                    continue
                tools[event["name"]] += 1
                empty[event["name"]] += is_empty(event)
                if event["ok"] is False:
                    failed[event["name"]] += 1
                    result = event["result"] if isinstance(event["result"], dict) else {}
                    message = str(result.get("error", ""))
                    errors[f"{event['name']}: {message.split(';')[0][:100]}"] += 1
            g, t, b = guided_inspections(events, tolerance)
            guided, total, blind = guided + g, total + t, blind + b
            repeats += repeated_calls(events)
            for name, value in token_profile(trace).items():
                tokens[name] += value
        n = max(len(records), 1)
        out["modes"][key] = {
            "accuracy": sum(bool((r.get(key) or {}).get("correct")) for r in records) / n,
            "stops": stops, "tools": tools, "failed": failed, "errors": errors, "empty": empty,
            "guided": guided, "inspections": total, "blind": blind, "repeats": repeats,
            "tokens": {name: value / n for name, value in tokens.items()},
            "images": sum((r.get(key) or {}).get("images_sent", 0) for r in records) / n,
            "steps": sum((r.get(key) or {}).get("steps", 0) or 0 for r in records) / n,
            "sequences": sequences,
        }
    right = [(bool((r.get("svt") or {}).get("correct")),
              bool((r.get("video_only") or {}).get("correct"))) for r in records]
    out["paired"] = {"both": sum(a and b for a, b in right),
                     "only_svt": sum(a and not b for a, b in right),
                     "only_video": sum(b and not a for a, b in right),
                     "neither": sum(not a and not b for a, b in right)}
    out["by_type"] = {}
    for field in ("semantic", "structural"):
        groups: dict = defaultdict(lambda: [0, 0, 0])
        for record in records:
            label = (record.get("metadata") or {}).get(field) or "?"
            groups[label][0] += 1
            groups[label][1] += bool((record.get("svt") or {}).get("correct"))
            groups[label][2] += bool((record.get("video_only") or {}).get("correct"))
        out["by_type"][field] = dict(groups)
    return out


# ---------------------------------------------------------------- report
def _label(run: dict) -> str:
    """The run folder with its results folder, e.g. agqa_v4/<setting>/base."""

    return str(Path(*run["dir"].parts[-3:]))


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "0/0"


def _counts(counter: Counter) -> str:
    return ", ".join(f"{name} {count}" for name, count in counter.most_common()) or "-"


def report(run: dict, result: dict, show_questions: bool) -> str:
    config, n = run["config"], result["n"]
    svt, video = result["modes"]["svt"], result["modes"]["video_only"]
    examples = Path(config["examples"]).name if config.get("examples") else "none"
    lines = [
        f"== {_label(run)}   {n} questions, examples: {examples}, "
        f"max_steps {config.get('max_steps', '?')}, {config.get('answer_protocol', '?')}",
        f"accuracy        SVT {svt['accuracy']:.2f}   video {video['accuracy']:.2f}",
    ]
    p = result["paired"]
    lines.append(
        f"  paired         both right {p['both']}, only SVT {p['only_svt']}, only video "
        f"{p['only_video']}, both wrong {p['neither']};  sign test p = "
        f"{sign_test(p['only_svt'], p['only_video']):.2f}")
    for field, groups in result["by_type"].items():
        parts = [f"{label} {s}/{total} vs {v}/{total}"
                 for label, (total, s, v) in sorted(groups.items(), key=lambda kv: -kv[1][0])]
        lines.append(f"  by {field:<11} " + "; ".join(parts) + "   (SVT vs video)")
    rows = [
        ("ended", lambda m: _counts(m["stops"])),
        ("steps / planner calls", lambda m: f"{m['steps']:.1f} / {m['tokens'].get('planner_calls', 0):.1f}"),
        ("planner tokens", lambda m: f"{m['tokens'].get('planner_tokens', 0):,.0f}"),
        ("  first-call prompt", lambda m: f"{m['tokens'].get('first_prompt', 0):,.0f}"),
        ("  last-call prompt", lambda m: f"{m['tokens'].get('last_prompt', 0):,.0f}"),
        ("inspector tokens", lambda m: f"{m['tokens'].get('visual_tokens', 0):,.0f}"),
        ("images", lambda m: f"{m['images']:.1f}"),
        ("repeated identical calls", lambda m: str(m["repeats"])),
    ]
    width = max([34] + [len(value(svt)) + 3 for _, value in rows])
    lines.append(f"{'per question (mean)':<29}{'SVT':<{width}}video")
    for label, value in rows:
        lines.append(f"  {label:<27}{value(svt):<{width}}{value(video)}")
    for label, mode in (("SVT agent", svt), ("video", video)):
        lines.append(f"{label + ' tools':<16}" + ", ".join(
            f"{name} {count}" + "".join(
                f" ({mode[kind][name]} {kind})" for kind in ("failed", "empty")
                if mode[kind][name])
            for name, count in mode["tools"].most_common()))
        for message, count in mode["errors"].most_common(5):
            lines.append(f"  {count:3d}x {message}")
    lines.append(
        f"guided looks    {_pct(svt['guided'], svt['inspections'])} of the SVT agent's visual "
        f"inspections looked at a time an earlier SVT result returned; "
        f"{svt['blind']} came before any SVT result")
    if show_questions:
        lines.append(f"questions       {LEGEND}")
        for record in run["records"]:
            qid = record["question_id"]
            meta = record.get("metadata") or {}
            lines.append(f"  {qid}  [{meta.get('semantic', '?')}/{meta.get('structural', '?')}] "
                         f"{record.get('question', '')}  gold: {record.get('gold_answer')}")
            for key, _, label in MODES:
                metrics = record.get(key) or {}
                mark = "right" if metrics.get("correct") else "wrong"
                lines.append(f"      {label:<6}{result['modes'][key]['sequences'].get(qid, ''):<22}"
                             f"-> {metrics.get('predicted_answer')}  ({mark})")
    return "\n".join(lines)


def summary_table(runs: list[tuple[dict, dict]]) -> str:
    header = ("run", "n", "SVT acc", "video acc", "p", "SVT forced+unans.",
              "query fails/empty", "guided", "SVT tokens", "video tokens", "SVT img",
              "video img")
    rows = [header]
    for run, result in runs:
        svt, video, p = result["modes"]["svt"], result["modes"]["video_only"], result["paired"]
        rows.append((
            _label(run), str(result["n"]),
            f"{svt['accuracy']:.2f}", f"{video['accuracy']:.2f}",
            f"{sign_test(p['only_svt'], p['only_video']):.2f}",
            str(svt["stops"]["forced"] + svt["stops"]["unanswered"]),
            f"{svt['failed']['query_svt']}/{svt['empty']['query_svt']} of "
            f"{svt['tools']['query_svt']}",
            _pct(svt["guided"], svt["inspections"]).split(" ")[-1].strip("()"),
            f"{svt['tokens'].get('planner_tokens', 0) + svt['tokens'].get('visual_tokens', 0):,.0f}",
            f"{video['tokens'].get('planner_tokens', 0) + video['tokens'].get('visual_tokens', 0):,.0f}",
            f"{svt['images']:.1f}", f"{video['images']:.1f}",
        ))
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows)


def _brief(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
    return text if len(text) <= SHOW_CHARS else text[:SHOW_CHARS - 3] + "..."


def show_question(run: dict, qid: str) -> str | None:
    """One question's tool calls in both modes, with arguments and results; None if absent."""

    record = next((r for r in run["records"] if r["question_id"] == qid), None)
    if record is None:
        return None
    lines = [f"== {_label(run)}  {qid}  {record.get('question', '')}  "
             f"gold: {record.get('gold_answer')}"]
    for key, _, label in MODES:
        metrics = record.get(key) or {}
        mark = "right" if metrics.get("correct") else "wrong"
        lines.append(f"  {label}  -> {metrics.get('predicted_answer')}  ({mark}), "
                     f"ended {STOPS.get(metrics.get('stop'), metrics.get('stop'))}")
        trace = run["traces"].get((qid, key))
        if trace is None:
            lines.append("    (no trace)")
            continue
        step = 0
        for event in tool_events(trace):
            if event["name"] == "<forced>":
                lines.append("    -- out of steps: only submit_answer offered --")
                continue
            step += 1
            if event["name"] == "<text>":
                lines.append(f"  {step:4d} T  {_brief(event.get('text', ''))}")
                continue
            lines.append(f"  {step:4d} {sequence([event])}  {event['name']} "
                         f"{_brief(event['raw_args'])}")
            lines.append(f"         -> {_brief(event['result'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders (with per_question.jsonl)")
    parser.add_argument("--questions", action="store_true",
                        help="also print every question's tool sequence in both modes")
    parser.add_argument("--show", action="append", default=[], metavar="QID",
                        help="print this question's tool calls with arguments and results, "
                             "instead of the report (repeatable)")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="seconds around an SVT time that still count as guided (default 1)")
    args = parser.parse_args(argv)
    analyzed = []
    for run_dir in args.runs:
        run = load_run(run_dir)
        if run is None:
            print(f"skip {run_dir}: no per_question.jsonl")
            continue
        if args.show:
            shown = [text for text in (show_question(run, qid) for qid in args.show) if text]
            analyzed.append((run, None))
            print("\n\n".join(shown) + "\n" if shown else f"{_label(run)}: none of {args.show}")
            continue
        result = analyze(run, args.tolerance)
        analyzed.append((run, result))
        print(report(run, result, args.questions) + "\n")
    if len(analyzed) > 1 and not args.show:
        print(summary_table(analyzed))
    return 0 if analyzed else 1


if __name__ == "__main__":
    raise SystemExit(main())
