# Running the video agent and paired AGQA evaluation

See the [setup guide](../hpc/README.md) for data preparation and the [reproduction guide](../REPRODUCTION.md) for the paper’s planner experiments. The 25-video example below is a smoke test.

## NYU HPC: Run the Video-Only Agent

Run this smoke test from an interactive GPU session after completing
`hpc/setup.sh`. The vLLM server must be started with multimodal support because
the video-only agent sends extracted frames to the model.

```bash
cd /scratch/$USER/video-understanding

source hpc/common.sh
export TEXT_ONLY=0
start_vllm qwen35-4b 8000
```

Wait until the server reports:

```text
vLLM up after ... s
```

Then, from the same GPU session and repository directory, run:

```bash
mkdir -p results

$CT exec \
  --nv \
  -B "$SCRATCH_DIR" \
  "$SIF" \
  python3 -m svt_agent.run \
  --video data/agqa/videos/001YG.mp4 \
  --question "What objects does the person interact with in the video?" \
  --base-url http://localhost:8000/v1 \
  --model svt-llm \
  --thinking off \
  --prompt fewshot \
  --max-steps 10 \
  --trace results/001YG_video_only.json
```

This command runs without an SVT. The planner inspects sampled frames from the
source video, while the complete interaction trace is written to
`results/001YG_video_only.json`.

To run the same model in hybrid mode with a generated trackerless SVT, add the
SVT path. Class mode is the default, so no tracking flag is required:

```bash
$CT exec \
  --nv \
  -B "$SCRATCH_DIR" \
  "$SIF" \
  python3 -m svt_agent.run \
  --svt data/agqa/svt/001YG.svt.jsonl \
  --video data/agqa/videos/001YG.mp4 \
  --question "Which object did the person take while sitting at a table?" \
  --base-url http://localhost:8000/v1 \
  --model svt-llm \
  --thinking off \
  --prompt fewshot \
  --max-steps 10 \
  --trace results/001YG_hybrid.json
```

Use `--svt-mode tracked` only for legacy SVTs that contain persistent
`track_id` values. Trackerless class mode evaluates every detection of a class
in each frame and does not infer identity across frames; consequently, speed
queries are unavailable in this mode.

## Paired AGQA Evaluation

Run the same deterministically sampled AGQA questions with and without SVT:

```bash
$CT exec \
  --nv \
  -B "$SCRATCH_DIR" \
  "$SIF" \
  python3 -m svt_agent.eval_agqa \
  --question-file data/agqa/questions/test_balanced.txt \
  --video-dir data/agqa/videos \
  --svt-dir data/agqa/svt \
  --model svt-llm \
  --base-url http://localhost:8000/v1 \
  --seed 42 \
  --max-videos 25 \
  --questions-per-video 1 \
  --svt-system-prompt svt_agent/system_prompt2.txt \
  --video-system-prompt svt_agent/video_only_system_prompt.txt \
  --out-dir results/agqa_paired_seed42_n25 \
  --verbose
```

Omit `--max-videos` to evaluate every video that has a source video, generated
SVT, and question in the selected AGQA split. The result directory contains
`per_question.jsonl`, a flat `per_question.csv`, `summary.json`, the immutable
run configuration in `manifest.json`, and full traces under `traces/`. Rerunning
the same command resumes by skipping completed questions.

The paired evaluator builds `data/agqa/questions/answer_vocabulary.json` once
from `train_balanced.txt`. For every benchmark question, both agents must finish
by calling `submit_answer` with one canonical label from the matching AGQA
answer-type/semantic vocabulary. `correct` and the reported `accuracy` use
strict equality with the gold label. The older substring-based score is retained
only as `legacy_relaxed_match` for diagnostics. Because this answer protocol is
part of the run manifest, use a new output directory when switching an older run
to constrained answers.

Add `--no-crops` to run a full-frame ablation. This removes crop controls from
the visual tool schemas and also makes SVT verification send full frames. Use a
separate output directory because crop policy is part of the run manifest.

Visual inspection has a hard per-mode budget of 15 images by default. Override
it with `--max-images-sent N`. Every visual result reports the used and remaining
budget; when it reaches zero, visual tools are removed while SVT query tools stay
available. Evaluation outputs also report `svt_calls`, counting `list_entities`,
`query_svt`, and `relate` calls. The image budget is part of the run manifest, so
use a new output directory when changing it.

To also publish separate `svt_results` and `video_only_results` tables to
Weights & Biases, create an ignored `.env` file in the repository root:

```bash
WANDB_API_KEY=your_api_key
# Optional:
WANDB_ENTITY=your_username_or_team
```

Then add these arguments to the evaluation command:

```bash
  --wandb-project svt-rag \
  --wandb-run-name agqa-seed42-n25
```

After each video's selected questions finish, the run updates both W&B tables
with all results completed so far and refreshes the partial summary metrics. At
the end, it uploads the local evaluation directory, including its manifest and
traces, as a W&B artifact. Omit `--wandb-project` to keep the evaluation entirely
local. A stable W&B run ID is stored inside the result directory, so rerunning a
resumable evaluation updates the same W&B run.
