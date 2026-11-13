"""Requirement 2 study: can a prompted model turn questions into correct SVT queries?

Runs the planner with verification OFF on a dev set and scores the last valid
query it ran against the gold query's result.

Dev set: JSONL, one row per question:
  {"id": "...", "svt": "path/to/video.svt.jsonl", "question": "...", "gold": {<query>}}

Metrics per question (averaged in summary.json):
  parse_ok     some query_svt call passed the schema
  exec_ok      some query_svt call executed
  score        1/0 for count and argmin/argmax, temporal IoU for when/first
  count_ok     count queries only: exact count match
  tool_errors, planner calls, tokens, latency

Example:
  python -m svt_agent.eval_queries --devset data/demo_devset.jsonl \
      --base-url http://localhost:8000/v1 --model qwen38-27b --prompt fewshot \
      --thinking off --svt-mode tracked
  python -m svt_agent.eval_queries --devset data/demo_devset.jsonl \
      --model oracle --svt-mode tracked   # pipeline check
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .agent import run_agent
from .executor import Executor, Result
from .llm import OpenAIChat, Reply, ScriptedChat, ToolCall
from .svt import SVT
from .dsl import compact_from_internal

ARGMIN_TOL_S = 0.5


def frames_of(res: Result, n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for a, b in res.candidate_intervals():
        m[a:b + 1] = True
    return m


def score(pred: Result | None, gold: Result, n_frames: int) -> dict:
    out = {"score": 0.0}
    if pred is None:
        return out
    if gold.kind in ("argmin", "argmax"):
        if pred.frame is not None:
            out["abs_err_s"] = round(abs(pred.frame - gold.frame) / gold.fps, 2)
            out["score"] = float(out["abs_err_s"] <= ARGMIN_TOL_S)
        elif gold.frame is not None:  # model returned intervals; credit if one contains the moment
            out["score"] = float(frames_of(pred, n_frames)[gold.frame])
        return out
    if gold.kind == "count":
        out["count_ok"] = pred.kind == "count" and pred.count == gold.count
        out["score"] = float(out["count_ok"])
        return out
    p, g = frames_of(pred, n_frames), frames_of(gold, n_frames)
    union = (p | g).sum()
    out["score"] = 1.0 if union == 0 else round(float((p & g).sum() / union), 3)
    return out


def oracle_planner(gold: dict) -> ScriptedChat:
    """Calls the gold query. Scores should be 1.0: tests the harness, not a model."""
    return ScriptedChat([
        Reply(None, [ToolCall("c1", "list_entities", "{}")]),
        Reply(None, [ToolCall("c2", "query_svt", json.dumps(compact_from_internal(gold)))]),
        Reply("Answered from the query result."),
    ], model="oracle")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devset", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True, help="served model name, or 'oracle'")
    ap.add_argument("--prompt", default="fewshot", choices=["zero", "fewshot"])
    ap.add_argument("--svt-mode", default="class", choices=["class", "tracked"])
    ap.add_argument("--thinking", default="off", choices=["off", "low", "medium", "xhigh"])
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="", help="free-text label for this run (e.g. 'int4')")
    a = ap.parse_args(argv)

    rows = [json.loads(l) for l in Path(a.devset).read_text().splitlines() if l.strip()]
    rows = rows[: a.limit] if a.limit else rows
    base = Path(a.devset).parent
    run_name = f"{a.model.replace('/', '_')}__{a.prompt}__think-{a.thinking}{'__' + a.tag if a.tag else ''}"
    out_dir = Path(a.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    svts: dict[str, SVT] = {}
    per_q = []
    t_start = time.time()
    for r in rows:
        svt_path = str((base / r["svt"]).resolve()) if not Path(r["svt"]).is_absolute() else r["svt"]
        svt = svts.setdefault(svt_path, SVT.load(svt_path, mode=a.svt_mode))
        gold = Executor(svt).run(r["gold"])
        if a.model == "oracle":
            planner = oracle_planner(r["gold"])
        else:
            planner = OpenAIChat(a.base_url, a.model, thinking=a.thinking != "off",
                                 reasoning_effort=None if a.thinking == "off" else a.thinking)
        try:
            res = run_agent(r["question"], svt, planner, verify=False,
                            prompt_variant=a.prompt, max_steps=a.max_steps)
        except Exception as e:  # server down, context overflow, ... -> record and continue
            per_q.append({"id": r["id"], "error": repr(e)[:300], "score": 0.0,
                          "parse_ok": False, "exec_ok": False})
            print(f"[{r['id']}] ERROR {e!r}")
            continue
        ok = [q for q in res.queries if q["ok"]]
        pred = None
        if ok:
            pred = Executor(svt).run(ok[-1]["parsed"])
        s = score(pred, gold, svt.n_frames)
        summ = res.cost["summary"]
        rec = {"id": r["id"], "question": r["question"],
               "parse_ok": any("parsed" in q or q.get("error") == "execution" for q in res.queries),
               "exec_ok": bool(ok), **s,
               "n_queries": len(res.queries), "tool_errors": summ["tool_errors"],
               "stop": res.stop_reason, "steps": res.steps,
               "planner_prompt_tokens": summ.get("planner", {}).get("prompt_tokens", 0),
               "planner_completion_tokens": summ.get("planner", {}).get("completion_tokens", 0),
               "latency_s": summ.get("planner", {}).get("latency_s", 0),
               "pred_query": ok[-1]["parsed"] if ok else None, "gold_query": r["gold"],
               "pred": pred.to_model_json() if pred else None, "gold": gold.to_model_json(),
               "answer": res.answer}
        per_q.append(rec)
        (out_dir / f"{r['id']}.trace.json").write_text(json.dumps(res.to_json(with_messages=True), indent=1))
        print(f"[{r['id']}] score={rec['score']:.2f} exec_ok={rec['exec_ok']} "
              f"errors={rec['tool_errors']} steps={rec['steps']}")

    n = len(per_q)
    mean = lambda k: round(sum(float(q.get(k, 0) or 0) for q in per_q) / max(n, 1), 3)  # noqa: E731
    summary = {"run": run_name, "model": a.model, "prompt": a.prompt, "thinking": a.thinking,
               "tag": a.tag, "n": n, "score": mean("score"), "parse_rate": mean("parse_ok"),
               "exec_rate": mean("exec_ok"), "tool_errors_per_q": mean("tool_errors"),
               "steps_per_q": mean("steps"),
               "prompt_tokens_per_q": mean("planner_prompt_tokens"),
               "completion_tokens_per_q": mean("planner_completion_tokens"),
               "latency_s_per_q": mean("latency_s"), "wall_s": round(time.time() - t_start, 1)}
    with (out_dir / "per_question.jsonl").open("w") as f:
        for q in per_q:
            f.write(json.dumps(q) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    grid = Path(a.out) / "grid.csv"
    new = not grid.exists()
    with grid.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
