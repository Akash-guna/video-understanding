#!/bin/bash
# Check the agent setup without spending GPU time (unless --gpu is given).
#
#   bash hpc/validate.sh             # CPU checks: scripts, presets, vLLM flags, HF repos, agent with fake/oracle models
#   bash hpc/validate.sh --offline   # same, skip the Hugging Face repo lookups
#   bash hpc/validate.sh --container # run the Python checks inside the vLLM container (use this on the cluster)
#   bash hpc/validate.sh --gpu       # also a live smoke test: 4B server + 3 demo questions (run on a GPU node;
#                                    # implies --container)
#
# Without --container, Python is `python` from PATH, or whatever PY is set to.
set -uo pipefail
cd "$(dirname "$0")/.."

OFFLINE=0; GPU=0; CONTAINER=0
for a in "$@"; do
  case "$a" in
    --offline)   OFFLINE=1 ;;
    --container) CONTAINER=1 ;;
    --gpu)       GPU=1; CONTAINER=1 ;;
    *) echo "unknown option '$a'" >&2; exit 2 ;;
  esac
done
if [ "$CONTAINER" = 1 ]; then
  # same container command and image the HPC scripts use
  eval "$(source hpc/common.sh && echo "CT=$CT SIF=$SIF SCRATCH_DIR=$SCRATCH_DIR" \
    && export -p | grep -E 'ENV_PYTHONUSERBASE=')"
  if ! command -v "$CT" >/dev/null 2>&1; then
    echo "neither apptainer nor singularity is on PATH; try 'module load apptainer' or run on a compute node" >&2
    exit 2
  fi
  if [ ! -f "$SIF" ]; then echo "container image $SIF not found; run bash hpc/setup.sh first" >&2; exit 2; fi
  PY="$CT exec -B $SCRATCH_DIR $SIF python3"
fi
PY="${PY:-python}"
echo "python: $PY"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
N_PASS=0; N_FAIL=0; N_WARN=0
pass() { echo "  ok    $*"; N_PASS=$((N_PASS + 1)); }
fail() { echo "  FAIL  $*"; N_FAIL=$((N_FAIL + 1)); }
warn() { echo "  warn  $*"; N_WARN=$((N_WARN + 1)); }

# ---- 1. shell scripts -----------------------------------------------------
echo "== shell scripts"
for f in hpc/*.sh hpc/*.slurm; do
  if bash -n "$f" 2>"$TMP/err"; then pass "syntax $f"; else fail "syntax $f: $(head -1 "$TMP/err")"; fi
done
for f in hpc/*.slurm; do
  if grep -q "REPLACE_ME" "$f"; then warn "$f still has --partition=REPLACE_ME"; fi
done

# ---- 2. model presets -----------------------------------------------------
echo "== model presets"
# key -> expected tool-call parser (from each model card)
PRESETS="qwen35-4b:qwen3_coder qwen35-9b:qwen3_coder qwen38-27b-int4:qwen3_xml qwen36-35b-a3b-int4:qwen3_coder"
REPOS=""
for p in $PRESETS; do
  key="${p%%:*}" parser="${p##*:}"
  out="$(source hpc/common.sh && model_preset "$key" && echo "$HF_REPO|$EXTRA")" \
    || { fail "$key does not resolve"; continue; }
  repo="${out%%|*}" extra="${out#*|}"
  if [[ "$repo" == REPLACE_WITH* || -z "$repo" ]]; then fail "$key has no repo set"; continue; fi
  if [[ "$extra" == *"--tool-call-parser $parser"* ]]; then pass "$key -> $repo ($parser)"
  else fail "$key should use --tool-call-parser $parser, got: $extra"; fi
  REPOS="$REPOS $repo"
done

# ---- 3. vLLM flags --------------------------------------------------------
# Run start_vllm with `echo` in place of the container: it records the command it would
# launch in its log, then exits, which start_vllm reports as a failed start (expected here).
echo "== vLLM serve flags (dry run)"
serve_cmd() {  # <TEXT_ONLY> -> prints the vllm command line start_vllm would run
  ( unset SLURM_JOB_ID; export TEXT_ONLY="$1" PROJ_DIR="$TMP/serve$1"
    source hpc/common.sh; CT=echo
    start_vllm qwen35-4b 59999 >/dev/null 2>&1 || true
    cat "$PROJ_DIR/logs/vllm_qwen35-4b_local.log" 2>/dev/null )
}
cmd="$(serve_cmd 1)"
if [[ "$cmd" == *"--language-model-only"* && "$cmd" != *"--limit-mm-per-prompt"* ]]; then
  pass "TEXT_ONLY=1 serves text-only (--language-model-only)"
else fail "TEXT_ONLY=1 command is wrong: $cmd"; fi
cmd="$(serve_cmd 0)"
if [[ "$cmd" == *'--limit-mm-per-prompt {"image":8}'* && "$cmd" != *"--language-model-only"* ]]; then
  pass "TEXT_ONLY=0 keeps image input (--limit-mm-per-prompt)"
else fail "TEXT_ONLY=0 command is wrong: $cmd"; fi
for flag in "--served-model-name svt-llm" "--enable-auto-tool-choice" "--reasoning-parser qwen3"; do
  if [[ "$cmd" == *"$flag"* ]]; then pass "has $flag"; else fail "missing $flag"; fi
done

# ---- 4. Hugging Face repos --------------------------------------------------
echo "== Hugging Face repos"
if [ "$OFFLINE" = 1 ]; then
  warn "skipped (--offline)"
else
  for repo in $REPOS; do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "https://huggingface.co/api/models/$repo")"
    if [ "$code" = 200 ]; then pass "$repo exists"; else fail "$repo returned HTTP $code"; fi
  done
fi

# ---- 5. agent on CPU (fake and oracle models) --------------------------------
echo "== agent (CPU, no model server)"
if ! $PY -c "import pydantic, numpy, openai, PIL, av" 2>"$TMP/err"; then
  fail "python deps missing ($(tail -1 "$TMP/err")); run: $PY -m pip install -r requirements.txt"
else
  if $PY -m svt_agent.make_demo "$TMP/data" >"$TMP/log" 2>&1; then pass "demo data written"
  else fail "make_demo: $(tail -1 "$TMP/log")"; fi

  $PY -m svt_agent.run --svt "$TMP/data/demo.svt.jsonl" --svt-mode tracked --model fake \
      --question "How many times does the person touch the door?" >"$TMP/log" 2>&1
  if grep -q "STOP: answered" "$TMP/log"; then pass "planner + verifier loop (fake models)"
  else fail "fake run did not answer: $(tail -3 "$TMP/log" | tr '\n' ' ')"; fi

  # Same path eval_grid uses: verification off, text-only planner.
  $PY -m svt_agent.eval_queries --devset "$TMP/data/demo_devset.jsonl" \
      --svt-mode tracked --model oracle \
      --out "$TMP/results" >"$TMP/log" 2>&1
  score="$($PY -c "import json,glob; print(json.load(open(glob.glob('$TMP/results/*/summary.json')[0]))['score'])" 2>/dev/null)"
  if [ "$score" = "1.0" ]; then pass "eval harness, oracle scores 1.0"
  else fail "oracle score is '${score:-none}' (expected 1.0): $(tail -3 "$TMP/log" | tr '\n' ' ')"; fi

  if $PY -c "import pytest" 2>/dev/null; then
    if $PY -m pytest -q tests >"$TMP/log" 2>&1; then pass "pytest: $(tail -1 "$TMP/log")"
    else fail "pytest: $(tail -1 "$TMP/log")"; fi
  else warn "pytest not installed, tests skipped"; fi
fi

# ---- 6. live smoke test (opt-in) ------------------------------------------
if [ "$GPU" = 1 ]; then
  echo "== live smoke test (GPU)"
  KEY="${MODEL_KEY:-qwen35-4b}"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    fail "no GPU here; run --gpu inside a GPU job (srun/sbatch)"
  else
    source hpc/common.sh
    PORT=$((8000 + ${SLURM_JOB_ID:-$$} % 1000))
    if start_vllm "$KEY" "$PORT"; then
      pass "vLLM serves $KEY (TEXT_ONLY=$TEXT_ONLY)"
      $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m svt_agent.eval_queries \
          --devset "$TMP/data/demo_devset.jsonl" --base-url "http://localhost:$PORT/v1" \
          --svt-mode tracked --model svt-llm --prompt fewshot --thinking off \
          --limit 3 --out "$TMP/gpu" >"$TMP/log" 2>&1
      sum="$(ls "$TMP"/gpu/*/summary.json 2>/dev/null | head -1)"
      if [ -z "$sum" ]; then
        fail "eval did not finish: $(tail -3 "$TMP/log" | tr '\n' ' ')"
      else
        # unparsed_tool_call means the server's tool parser doesn't match the model's output
        if grep -q '"stop": "unparsed_tool_call"' "$(dirname "$sum")/per_question.jsonl"; then
          fail "tool calls not parsed for $KEY; check --tool-call-parser in hpc/common.sh"
        else pass "tool calls parsed"; fi
        exec_rate="$($PY -c "import json; print(json.load(open('$sum'))['exec_rate'])" 2>/dev/null)"
        if [ "${exec_rate:-0}" != "0" ] && [ "${exec_rate:-0}" != "0.0" ]; then
          pass "model ran valid queries (exec_rate=$exec_rate, 3 questions)"
        else warn "no valid query on 3 demo questions (exec_rate=${exec_rate:-?}); see logs/validate_gpu_${SLURM_JOB_ID:-local}"; fi
        cp -r "$TMP/gpu" "logs/validate_gpu_${SLURM_JOB_ID:-local}" 2>/dev/null \
          && echo "  traces copied to logs/validate_gpu_${SLURM_JOB_ID:-local}"
      fi
      kill "$VLLM_PID" 2>/dev/null || true
    else
      fail "vLLM did not start for $KEY (see logs/vllm_${KEY}_*.log); if it rejects --language-model-only, retry with TEXT_ONLY=0"
    fi
  fi
fi

echo
echo "passed $N_PASS, failed $N_FAIL, warnings $N_WARN"
[ "$N_FAIL" = 0 ]
