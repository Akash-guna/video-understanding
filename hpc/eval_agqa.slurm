#!/bin/bash
# Paired AGQA evaluation on one GPU: start vLLM once, then run svt_agent.eval_agqa for each
# variant on the same seeded questions, so the variants compare question for question.
# Each run also scores the video-only baseline, so the model is served with image input on.
#
#   sbatch hpc/eval_agqa.slurm                               # 4B, 20 videos, base vs examples
#   MAX_VIDEOS=100 sbatch hpc/eval_agqa.slurm
#   MODEL_KEY=qwen35-9b VARIANTS="examples" sbatch hpc/eval_agqa.slurm
#   tail -f logs/eval_agqa_<jobid>.out
#
# Settings (environment variables):
#   MODEL_KEY            preset from hpc/common.sh (default qwen35-4b)
#   MAX_VIDEOS, SEED     seeded video sample (default 20, 42)
#   QUESTIONS_PER_VIDEO  default 1
#   THINKING             off | low | medium | xhigh (default off)
#   VARIANTS             any of: base examples dynamic hybrid llm compressed guided meta examples-chat (default "base examples")
#   EXAMPLES             example file (default svt_agent/examples.json)
#   OUT_ROOT             default results/agqa; one subfolder per setting, so a rerun resumes
#   EXTRA_ARGS           passed through to eval_agqa, e.g. "--max-steps 12 --verbose"
#
#SBATCH --job-name=eval-agqa
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=c12m85-a100-1    # A100 40GB, gres gpu:a100:1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_agqa_%j.out

set -euo pipefail
# sbatch runs a copy of this script, so locate the repo via the submit dir.
source "${SLURM_SUBMIT_DIR:-.}/hpc/common.sh"
cd "$PROJ_DIR"

# Keep diagnostics best-effort and preserve the evaluator's exit status.
VLLM_PID=""
finish_agqa_evaluation() {
  local status=$?
  trap - EXIT
  if [ -n "$VLLM_PID" ]; then kill "$VLLM_PID" 2>/dev/null || true; fi
  if [ -f hpc/check_eval.py ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "=== AGQA diagnostics ==="
    python3 hpc/check_eval.py "$SLURM_JOB_ID" --exit-code "$status" || true
  fi
  exit "$status"
}
trap finish_agqa_evaluation EXIT

MODEL_KEY="${MODEL_KEY:-qwen35-4b}"
MAX_VIDEOS="${MAX_VIDEOS:-20}"
SEED="${SEED:-42}"
QUESTIONS_PER_VIDEO="${QUESTIONS_PER_VIDEO:-1}"
THINKING="${THINKING:-off}"
VARIANTS="${VARIANTS:-base examples}"
EXAMPLES="${EXAMPLES:-svt_agent/examples.json}"
OUT_ROOT="${OUT_ROOT:-results/agqa}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
export TEXT_ONLY=0   # the video-only baseline sends frames

echo "AGQA launch checkout $(git rev-parse --short HEAD 2>/dev/null || echo unknown), variants $VARIANTS"
for need in data/agqa/questions/test_balanced.txt data/agqa/questions/answer_vocabulary.json \
            data/agqa/svt; do
  [ -e "$need" ] || { echo "missing $need: run hpc/prepare_agqa.sh first" >&2; exit 1; }
done
for variant in $VARIANTS; do
  case "$variant" in
    base|examples|dynamic|hybrid|llm|compressed|guided|meta|examples-chat) ;;
    *) echo "unknown variant '$variant' (use base, examples, dynamic, hybrid, llm, compressed, guided, meta, examples-chat)" >&2; exit 1 ;;
  esac
done

PORT=$((8000 + SLURM_JOB_ID % 1000))
start_vllm "$MODEL_KEY" "$PORT"

setting="${MODEL_KEY}_v${MAX_VIDEOS}x${QUESTIONS_PER_VIDEO}_s${SEED}_think-${THINKING}"
dirs=()
mkdir -p "$OUT_ROOT/$setting"
for variant in $VARIANTS; do
  out="$OUT_ROOT/$setting/$variant"
  args=()
  case "$variant" in
    meta|compressed|guided) args=(--examples "$EXAMPLES" --examples-format "$variant") ;;
    examples)      args=(--examples "$EXAMPLES" --examples-format system) ;;
    hybrid|llm)    args=(--examples "$EXAMPLES" --examples-format system --example-selector "$variant") ;;
    dynamic)       args=(--examples "$EXAMPLES" --examples-format system --dynamic-examples) ;;
    examples-chat) args=(--examples "$EXAMPLES" --examples-format chat) ;;
  esac
  echo "=== $variant -> $out ==="
  # shellcheck disable=SC2086
  if $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m svt_agent.eval_agqa \
      --base-url "http://localhost:$PORT/v1" --model svt-llm \
      --max-videos "$MAX_VIDEOS" --questions-per-video "$QUESTIONS_PER_VIDEO" \
      --seed "$SEED" --thinking "$THINKING" --out-dir "$out" ${args[@]+"${args[@]}"} $EXTRA_ARGS \
      > "$out.log" 2>&1; then
    dirs+=("$out")
  else
    echo "run failed: $variant (log: $out.log)"; tail -20 "$out.log"
  fi
done

# Side-by-side summary of the finished runs.
[ ${#dirs[@]} -gt 0 ] || exit 1
python3 - "${dirs[@]}" <<'EOF'
import json, sys
from pathlib import Path
rows = [("run", "n", "SVT acc", "video acc", "SVT tokens", "video tokens", "SVT images",
         "video images", "SVT forced", "video forced")]
table = ["| Variant | Mode | Questions | Accuracy | Mean tokens | Mean images | Forced answers |",
         "|---|---|---:|---:|---:|---:|---:|"]
ids = None
runs = {}
for d in sys.argv[1:]:
    s = json.loads((Path(d) / "summary.json").read_text())
    v, o = s["svt"], s["video_only"]
    records = [json.loads(line) for line in (Path(d) / "per_question.jsonl").open()]
    # forced = answered only in the final turn after running out of steps
    forced = {mode: sum(r[mode].get("stop") == "forced_answer" for r in records)
              for mode in ("svt", "video_only")}
    current = {r["question_id"] for r in records}
    if not current or len(current) != len(records) or (ids is not None and current != ids):
        sys.exit("Cannot compare runs with empty, duplicate or different question IDs")
    ids = current
    runs[Path(d).name] = records
    for mode in ("svt", "video_only"):
        m = s[mode]
        table.append(f"| {Path(d).name} | {mode} | {len(records)} | {m['accuracy']:.1%} | "
                     f"{m['total_tokens']:,.0f} | {m['images_sent']:.2f} | {forced[mode]} |")
    rows.append((Path(d).name, s["questions_completed"], v["accuracy"], o["accuracy"],
                 v["total_tokens"], o["total_tokens"], v["images_sent"], o["images_sent"],
                 forced["svt"], forced["video_only"]))
report = Path(sys.argv[1]).parent / ("-".join(row[0] for row in rows[1:]) + ".md")
if {"hybrid", "llm", "compressed", "guided"} & runs.keys():
    # Same successful questions across both modes of every requested variant.
    valid = ids - {r["question_id"] for records in runs.values() for r in records
                   if r["svt"].get("error") or r["video_only"].get("error")}
    table.extend(["", f"### Shared error-free questions ({len(valid)} of {len(ids)})", "",
                  "| Variant | Mode | Accuracy | Mean tokens | Selector replies | Compressor replies | Accepted summaries | Fallbacks | Mean selector tokens | Mean compressor tokens |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for variant, records in runs.items():
        for mode in ("svt", "video_only"):
            group = [r[mode] for r in records if r["question_id"] in valid]
            if not group:
                continue
            costs = [m.get("by_role", {}).get("selector", {}) for m in group]
            replies = sum(c.get("calls", 0) for c in costs)
            tokens = sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in costs)
            compression = [m.get("by_role", {}).get("compressor", {}) for m in group]
            compressed = sum(c.get("calls", 0) for c in compression)
            overhead = sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in compression)
            requested = sum(m.get("compression_requested", 0) for m in group)
            accepted = sum(m.get("compression_accepted", 0) for m in group)
            coverage = f"{accepted}/{requested}" if requested else "n/a"
            fallbacks = sum(m.get("selection_route", "").startswith("fallback") for m in group)
            accuracy = sum(m["correct"] for m in group) / len(group)
            total = sum(m["total_tokens"] for m in group) / len(group)
            table.append(f"| {variant} | {mode} | {accuracy:.1%} | {total:,.0f} | "
                         f"{replies} | {compressed} | {coverage} | {fallbacks} | {tokens / len(group):,.1f} | "
                         f"{overhead / len(group):,.1f} |")
report.write_text("\n".join(table) + "\n")
print("Comparison written to", report)
widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
for r in rows:
    print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
EOF

read -ra requested <<< "$VARIANTS"
[ "${#dirs[@]}" -eq "${#requested[@]}" ]
