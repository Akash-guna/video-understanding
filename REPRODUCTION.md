# Reproducing the planner experiments

The report's Section 7 uses one balanced AGQA question per video, 100 videos,
seed 42, Qwen3.5-4B, thinking off, 10 planning steps and at most 15 images.
The 488-question study uses different prompts, seed and step budget. Keep those
outputs separate. The question seed does not fix stochastic model decoding.

## Local verification

Use a full Git clone with the experiment history and Python 3.10+.
From the project root in a virtual environment, run

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q tests/test_examples.py tests/test_analyze_agqa.py tests/test_token_gap.py tests/test_reproduce_planner.py
for series in static rules hybrid compression; do
  python3 scripts/reproduce_planner.py "$series"
done
```

The default preview resolves each revision locally and prints the settings.
It makes no scheduler calls and writes no files. If the clone lacks these
commits, fetch the original feature history with
`git fetch origin feature/compressed-examples`. Use a merge commit to retain
the reference revisions on main.

| Series | Reference implementation | Variants | Output group |
|---|---|---|---|
| static | 3ed0f71 | base, examples, meta | selection |
| rules | 8a22b9d | dynamic | selection |
| hybrid | ff4ff61 | hybrid | selection |
| compression | 7672f85 | examples, compressed, guided | compression |

These revisions identify the implementations for each experiment. Exact historical
environment images and decoding states are unavailable. The model-only selector
is excluded because its saved JSONL contained malformed records. The compression
study used an independent full-example control. Only 5 of 100 SVT rewrites were
accepted in that study. Later validation changes in 17ee13d are outside that result.

## Running the evaluation

Prepare the container, model cache, AGQA questions, answer vocabulary, videos and
SVTs following the [setup guide](hpc/README.md). Use the same eligible video set
for every series. The launcher targets the Slurm account and A100 partition in
each revision's `hpc/eval_agqa.slurm`. Check those settings before submission.
From a prepared clone on shared scratch storage, the explicit submission command
for one series is

```bash
python3 scripts/reproduce_planner.py static --submit
```

Repeat with rules, hybrid and compression. The launcher uses detached worktrees
under `results/planner/<full-revision>/checkout`, symlinks the original data
directory and writes scheduler logs under each checkout's logs directory.
Repeated submissions reuse the same outputs. Let an active job finish before
resuming it. For the updated implementation, add `--current` to use the committed
HEAD for all four series. The output path contains the full revision and group.
Keep the checkout in place until the job has finished.

## Analyzing saved runs

Use the latest analysis scripts from the original clone. No model is needed.
For example, the following Bash commands analyze the historical meta and rules runs.

```bash
setting=qwen35-4b_v100x1_s42_think-off
for pair in 3ed0f71/meta 8a22b9d/dynamic; do
  rev=$(git rev-parse "${pair%/*}")
  run="results/planner/$rev/selection/$setting/${pair#*/}"
  python3 svt_agent/analyze_agqa.py "$run"
  python3 svt_agent/token_gap.py "$run" --csv "$run/token_gap.csv"
done
```

Each run requires `per_question.jsonl` and the corresponding `traces/`.
Use the evaluator summary for all-question scores. For token decomposition,
report the number of complete pairs and exclusions. The original meta and
rules analyses had 99 and 94 complete pairs respectively. Inspect selection
routes and fallback counts before interpreting compression accuracy.
