# SVT-RAG

**Structured Video Trace Retrieval-Augmented Generation** for multi-frame video question answering.

How many times did the person touch the door? An agent can search a reusable index of body poses and object boxes for likely moments, then inspect the video to check what happened.

![Synthetic demo showing three wrist approaches to the door, with matching intervals on a timeline](docs/media/touch_count.gif)

The query finds **three intervals** in the synthetic scene. The wrist comes within five pixels of the door box at 9–10 s, 12–13 s, and 15–16.5 s. Counting consecutive matches as one event turns 35 matching frames into three candidates. In real video, proximity alone cannot confirm contact.

[Run the demo](#run-the-demo) · [Visual examples](#visual-examples) · [Results](#results) · [Reproduce the experiments](REPRODUCTION.md)

## Run the demo

Use Python 3.10+ from the repository root. The demo runs on CPU without model weights, video downloads, or an API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m svt_agent.make_demo data/demo
python -m svt_agent.eval_queries --devset data/demo/demo_devset.jsonl \
  --model oracle --svt-mode tracked --out results/demo
```

Look for `"n": 7`, `"score": 1.0`, and `"tool_errors_per_q": 0.0`. The oracle replays reference queries to check the pipeline. It does not measure model accuracy. The demo includes persistent IDs, so it uses tracked mode. The AGQA experiments use the default trackerless mode.

## How it works

```mermaid
flowchart LR
    V[Video] --> D[Detect objects and estimate poses]
    D --> S[(Structured Video Trace)]
    Q[Question] --> P[Planner]
    P -->|Search| S
    S -->|Candidate times and boxes| P
    V --> I[Inspect frames or crops]
    P -->|Choose moments| I
    I -->|Visual observations| P
    P --> A[Answer]
```

1. **Index once.** The [generation pipeline](experiments/svt_generation) records timestamps, object boxes, and pose keypoints as JSON Lines. Detections are local to each frame.
2. **Search per question.** The planner checks available labels with `list_entities`, filters moments with `query_svt`, or ranks nearby objects with `relate`.
3. **Check the evidence.** The agent can inspect frames, crop an object, or sample a wider interval if the trace misses something. The video-only baseline uses the same visual tools without the index.

## Visual examples

### When is the ankle closest to the ball?

The first demo counts separate intervals. This query asks for the frame with the smallest distance between the right ankle and the ball box. The first minimum occurs at **frame 195 (19.5 s)**. The animation pauses there. The ball starts rolling at 20 s in the [synthetic scene](svt_agent/demo_scene.py).

![Ankle reaches the ball box at frame 195 before the ball rolls away](docs/media/kick.gif)

Both GIFs use the [query executor](svt_agent/executor.py) and the same scene as the CPU demo. Run `python -m scripts.render_walkthrough` to regenerate them.

### What happens when the detector misses an object?

| Video frame with the pillow circled | SVT overlay for the same scene |
|:---:|:---:|
| ![A pillow circled beside the person's head](docs/media/6UU5T.png) | ![The overlay labels the bed and person but has no pillow detection](docs/media/6UU5T_svt_overlay.png) |

In [Charades](https://prior.allenai.org/projects/charades) video `6UU5T` (AGQA question `6UU5T-851`), the trace contained no pillow label. The agent located the person on the bed and inspected a crop. That inspection recovered the pillow. A search limited to the detector's labels would have missed it.

## Results

On **488 paired AGQA questions**, the SVT agent answered 44 more questions correctly. Both agents used Qwen3.5-4B, a 40-step planning limit and a budget of 15 images per question.

| Agent | Correct | Accuracy |
|---|---:|---:|
| Video only | 177 / 488 | 36.27% |
| SVT-guided | 221 / 488 | **45.29%** |

The **9.02 percentage point** gain came with higher model token usage. In a separate 100-question experiment with a 10-step limit, the meta prompt produced the following trade-off.

| Agent with meta prompt | Accuracy | Mean images | Mean tokens |
|---|---:|---:|---:|
| Video only | 42% | 9.89 | 11,658 |
| SVT-guided | 43% | 8.19 | 54,784 |

These means include all 100 questions, including one SVT error. Across the 99 complete pairs, input tokens accounted for **98.1%** of the token gap. Extra planning turns repeatedly processed earlier context. Fewer images did not guarantee lower total cost.

## Guides

| Task | Where to start |
|---|---|
| Run the agent with your own video | [Agent guide](descriptions/Svt_agent_description.md) |
| Prepare AGQA data and model dependencies | [Environment setup](hpc/README.md) |
| Compare SVT with video only | [Paired evaluation and output formats](docs/evaluation.md) |
| Reproduce selection, compression, and token analysis | [Planner experiments](REPRODUCTION.md) |
| Explore the original design ideas | [Research proposal](docs/proposal.md) |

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
