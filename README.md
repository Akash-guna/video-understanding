# SVT-RAG: Structured Video Trace Retrieval-Augmented Generation

SVT-RAG is a research project for building a cost-efficient, long-video
question-answering system. A video is preprocessed once into a structured,
queryable representation. For each question, an LLM agent retrieves only small
temporal clips and spatial crops, which are then examined by a VideoLLM.

The project optimizes recurring question-time inference cost rather than
one-time video-indexing cost.

[Reproduce the planner experiments and token analysis](REPRODUCTION.md)

## Motivation

VideoLLMs cannot economically process every video frame at high resolution.
Uniform sampling may miss short but important events, while embedding-based
retrieval may return excessive or irrelevant frames—especially when the queried
people and objects appear throughout the video.

## Core Proposal

Create a **Structured Video Trace (SVT)** containing primitive, measurable
information for every processed frame:

- frame number and timestamp
- detected people and objects
- object categories and detection confidence
- persistent track identities
- bounding boxes
- human pose keypoints, particularly hands
- tracked point coordinates
- motion, velocity, and visibility
- confidence and uncertainty information

The representation primarily stores observations rather than a fixed list of
semantic events. New, question-specific events can therefore be constructed at
query time.

## System Architecture

### Offline Indexing

```text
Video
  -> frame extraction
  -> person and object detection
  -> human pose estimation
  -> point/object tracking
  -> identity association
  -> Structured Video Trace database
```

Possible components include:

- an open-vocabulary detector for objects
- a human pose estimator
- CoTracker, SAM 2, or another tracker
- detection-box voting for assigning tracked points to objects
- jump rejection and visibility checks
- track termination when objects disappear
- SQLite, Parquet, or another indexed data store

### Question-Time Inference

```text
Question
  -> LLM agent generates a restricted SQL-like program
  -> execute program over the SVT
  -> obtain candidate frames
  -> group consecutive frames into event intervals
  -> add temporal padding
  -> create spatial crops around relevant entities
  -> VideoLLM verifies the evidence
  -> produce the final answer
```

For the question, "When did any person touch the door?", a possible retrieval
program is:

```sql
SELECT TEMPORAL_INTERVALS
FROM structured_video_trace
WHERE DISTANCE(
    PERSON.ANY.HAND,
    OBJECT('door').BOUNDING_BOX
) < threshold
GROUP BY CONSECUTIVE_FRAMES
EXPAND INTERVAL BY 1 SECOND;
```

The query returns possible interactions, not confirmed touching. The system
then requests spatial clips:

```sql
SELECT SPATIAL_CLIPS
FROM video
WHERE TIME IN candidate_intervals
CROP AROUND (PERSON.ANY.HAND, OBJECT('door'))
WITH PADDING 20 PERCENT;
```

The VideoLLM examines these clips and determines whether physical contact
actually occurred.

> **Design principle:** Geometry provides high-recall candidate generation;
> the VideoLLM provides semantic verification. Proximity must not automatically
> be interpreted as touching, holding, or another semantic action.

## Query Operations

Possible query operations include:

- distance and proximity
- bounding-box overlap
- hand-to-object distance
- relative spatial position
- motion and velocity
- trajectory similarity
- entry and exit
- approaching and separating
- before, after, and during
- duration
- event repetition and counting
- interactions between tracked entities

For a counting question such as, "How many times did the person touch the
door?", the system should:

1. Locate periods of hand-door proximity.
2. Group consecutive matching frames into episodes.
3. Separate episodes using a temporal gap.
4. Retrieve a short spatial clip for each episode.
5. Ask the VideoLLM to accept or reject every candidate.
6. Count only verified interactions.

## On-Demand Detection

It is impossible to permanently detect every possible object category. The
index should contain common or salient entities while allowing the agent to
request an open-vocabulary detector for a missing category.

For example:

```text
Question mentions "cup"
  -> search existing SVT for cup
  -> if absent, run cup detection over inexpensive candidate frames
  -> initialize tracks from detections
  -> add temporary cup traces
  -> execute the structured query
```

## Identity Tracking

Detections provide category labels, while the tracker provides local
continuity. Persistent object identities are constructed by combining:

- detector boxes
- tracked points inside each box
- majority voting
- appearance features
- motion consistency
- re-identification confidence

Identity should be represented probabilistically because occlusions and scene
cuts may make association uncertain.

## Related Work and Positioning

### RAVU (WACV 2026)

RAVU builds a spatiotemporal entity-event graph using detections, tracking,
LMM-generated descriptions, and semantic events. An LLM decomposes questions
into predefined graph operations, retrieves approximately 5–10 frames, and
gives those frames to Gemini 1.5 Flash for answering.

RAVU is the closest competitor. If SVT-RAG is only "object graph + LLM
retrieval + final VLM," its novelty is weak.

**Proposed distinction:** RAVU mainly retrieves from semantic descriptions and
events generated during preprocessing. SVT-RAG stores lower-level coordinates,
poses, and trajectories, allowing the agent to construct previously unspecified
events dynamically at question time.

### Other Competitors

- **VideoAgent (ECCV 2024):** Uses an LLM agent and vision-language tools to
  iteratively retrieve relevant frames, using approximately eight frames per
  question.
- **T\* (CVPR 2025):** Progressively searches and zooms into the timeline, then
  provides selected frames to GPT-4o or LLaVA-OneVision.
- **FALCONEye (WACV 2026):** Searches hour-long videos using short clips and VLM
  answer-confidence estimates.
- **FRAG (2025 preprint):** Scores frames independently, selects the top-k
  frames, and gives them to an LMM.

### Potential Novelty Claim

Natural-language questions are compiled at query time into geometric and
trajectory operations over primitive structured video traces. These operations
retrieve precise temporal intervals and spatial regions for subsequent
VideoLLM verification.

This is stronger than claiming structured video graphs themselves are novel.

## Evaluation Plan

### Datasets

- **CaST-Bench:** Causal and spatiotemporal questions with annotated temporal
  and spatial evidence chains.
- **AGQA 2.0:** Human-centric compositional questions involving actions,
  objects, relationships, temporal order, and counting.
- **V-STaR-Bench:** Useful for diagnostic tracking experiments such as
  funnel-ball questions.
- **NExT-QA and EgoSchema:** Useful for comparison with RAVU and VideoAgent.

### Baselines

1. Uniform top-k frame sampling.
2. CLIP or embedding-based top-k retrieval.
3. Text-caption retrieval.
4. RAVU-style semantic graph retrieval.
5. Dense full-video VideoLLM input.
6. Ground-truth evidence supplied to the VideoLLM as an accuracy upper bound.
7. SVT-RAG retrieval followed by the same final VideoLLM.

For the dense baseline:

```text
Entire video sampled at a fixed rate
  -> VideoLLM
  -> answer
```

Possible final models include Gemini, Qwen2.5-VL, and LLaVA-OneVision. "Dense
full-video" is more accurate terminology than "all frames" unless every native
video frame is genuinely provided.

For a fair comparison, every retrieval method should use the same final
VideoLLM, prompt, answer format, and output-token limit.

### Metrics

- final QA accuracy
- candidate-event recall
- temporal precision, recall, and IoU
- spatial bounding-box or crop IoU
- faithful answer rate
- number of retrieved frames
- total duration of retrieved clips
- total visual tokens
- end-to-end latency
- GPU or API cost per question
- accuracy-versus-cost curve
- indexing cost reported separately
- failure rate caused by missed detections or identity switches

### Qwen2.5-VL Cost Measurement

Qwen2.5-VL can be used as an open final VideoLLM. Its exact input-token count
can be measured after preprocessing without running model inference.

Approximately:

```text
visual_tokens =
    ceil(sampled_frames / 2)
    * ceil(resized_height / 28)
    * ceil(resized_width / 28)
```

The precise count should be obtained from the processor's generated video-token
sequence. Because Qwen is locally hosted, financial cost should be computed from
GPU runtime:

```text
GPU cost = runtime_seconds * GPU_hourly_price / 3600
```

## Recommended MVP

1. Select a small subset of videos and questions.
2. Support people and a limited set of important objects.
3. Run object detection and pose estimation.
4. Initialize multiple tracking points inside every detection box.
5. Track the points across frames.
6. Apply detection-box voting, jump rejection, and disappearance handling.
7. Store frame-level traces in SQLite or Parquet.
8. Implement deterministic operators for distance, overlap, motion, and
   counting.
9. Export candidate clips with boxes, identities, and timestamps displayed.
10. Add LLM translation from questions into a restricted query language.
11. Validate every generated query before execution.
12. Send retrieved clips to Qwen2.5-VL or another VideoLLM.
13. Compare SVT-RAG against uniform and embedding retrieval.

## Initial Experimental Focus

Begin with questions where structured traces should provide a clear advantage:

- repeated human-object interactions
- short contact events
- object movement
- entry and exit
- ordering between multiple interactions
- counting repeated events
- tracking visually similar objects

## Critical Risks

- identity switches after occlusion or scene cuts
- missing small or unusual objects
- incorrect pose keypoints
- geometric conditions generating false positives
- tracks incorrectly merging when objects disappear
- LLM-generated queries being invalid
- indexing being expensive
- semantic questions that cannot be reduced to geometry
- competing semantic-graph systems already covering broad structured retrieval

## Research Success Condition

SVT-RAG must demonstrate that it maintains or improves answer and evidence
accuracy while sending substantially fewer visual tokens to the final VideoLLM
than uniform, embedding-based, and dense-video baselines.

The strongest defensible contribution is not simply a new graph
representation. It is **query-time construction of arbitrary candidate events
from primitive spatial and temporal traces, combined with precise temporal
retrieval, spatial cropping, visual verification, and explicit cost
measurement**.

## NYU HPC: Run the Video-Only Agent

Run this smoke test from an interactive GPU session after completing
`hpc/setup.sh`. The vLLM server must be started with multimodal support because
the video-only agent sends extracted frames to the model.

```bash
cd /scratch/$USER/video-understanding
git switch codex/svt-generation
git pull --ff-only origin codex/svt-generation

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

## Rebuild the paired evaluation tables offline

Use Python 3.10+ from the repository root. Each directory must contain the original
`per_question.jsonl` from the paired evaluator. The script uses only the standard
library. No video files, model server, or scheduler are needed.

```bash
python3 scripts/paired_results.py --expected 488 results/agqa_paired_seed1_prompt3
setting=qwen35-4b_v100x1_s42_think-off
python3 scripts/paired_results.py --expected 100 results/agqa_meta/"$setting"/{base,examples,meta,dynamic,hybrid}
python3 scripts/paired_results.py --expected 100 results/agqa_question_compression/"$setting"/{examples,compressed,guided}
```

These Bash examples use the original run directories. Substitute your local paths for
new runs. Keep the two full-example controls separate. The script rejects malformed
lines, duplicate IDs, incorrect sample sizes and mismatched questions or references.
It includes failed modes with their recorded metrics and reports errors separately.
Route counts include missing routes as unrecorded. The pooled pixel difference is
the mean of individual paired differences, weighted equally per question.
Raw evaluation logs are not bundled with the repository.
