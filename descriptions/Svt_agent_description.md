# svt-agent: video agent with optional spatio-visual retrieval

An LLM agent answers questions by inspecting video frames directly, optionally using an SVT
(tracked boxes and pose keypoints) for efficient candidate retrieval. Everything talks to
vLLM's OpenAI-compatible API, sized for **one A100 40 GB**.

```
question ─► planner LLM ──► video inspection tools ──► source video
                 │
                 ├────────► list_entities / query_svt / relate ──► optional SVT (NumPy)
                 │                         │ intervals + boxes
                 │◄──────── verify ◄───────┘
                 ▼
          answer + trace (tokens, images, calls, timestamps, latency, errors)
```

## What is here

| Path | What it does |
| --- | --- |
| `svt_agent/svt.py` | SVT data model and JSONL loader. **The format is a placeholder** for your real schema. |
| `svt_agent/dsl.py` | Typed query language (Pydantic): signals → conditions → queries. |
| `svt_agent/executor.py` | Runs compact DSL queries and wildcard relation ranking with NumPy. |
| `svt_agent/tools.py` | Compact video tools and optional SVT tools (`list_entities`, `query_svt`, `relate`, `verify`). |
| `svt_agent/frames.py` | Video metadata, timestamp/frame access (OpenCV/PyAV), synthetic frames and entity-centred cropping. |
| `svt_agent/llm.py` | vLLM client (thinking on/off, `reasoning_effort`), scripted fake model, cost log. |
| `svt_agent/agent.py` | The planner loop. |
| `svt_agent/prompts.py` | Planner prompt variants (`zero`, `fewshot`) and the verifier prompt. |
| `svt_agent/system_prompt.txt` | Editable default hybrid prompt; pass with `--system-prompt`. |
| `svt_agent/examples.py`, `examples.json` | Optional in-context examples: worked tool-call trajectories on made-up videos. Pass `--examples svt_agent/examples.json` to `run` or `eval_agqa`; `--examples-format system` (transcripts in the system prompt, default) or `chat` (earlier tool-call turns); `--max-examples N`. Each run shows only examples whose tools it has. |
| `svt_agent/eval_queries.py` | Requirement-2 study: scores the planner's queries against gold queries. |
| `svt_agent/demo_scene.py` | Synthetic 30 s scene with known answers (door touches, a kick, a distractor cup). |
| `hpc/` | Apptainer + SLURM scripts: setup, interactive server, per-model eval grid. |
| `tests/` | 13 tests, including an end-to-end run with fake models. |

## Try it without a GPU

```bash
pip install -r requirements.txt
python -m svt_agent.make_demo data            # demo SVT, 7-question dev set, sample frames
python -m svt_agent.run --svt data/demo.svt.jsonl \
    --question "How many times does the person touch the door?" --model fake
python -m svt_agent.eval_queries --devset data/demo_devset.jsonl --model oracle   # should score 1.0
python -m pytest -q tests
```

## Input modes

The same agent supports three modes. At least one of `--video` or `--svt` is required.

```bash
# Video only: general coarse-to-fine frame inspection. Requires a vision-capable server.
python -m svt_agent.run --video data/example.mp4 --question "What does the person pick up?" \
    --base-url http://localhost:8000/v1 --model svt-llm

# SVT only: geometry retrieval, including synthetic demo frames when no real video is linked.
python -m svt_agent.run --svt data/demo.svt.jsonl --question "When does the ball move?" \
    --base-url http://localhost:8000/v1 --model svt-llm

# Hybrid: SVT candidate retrieval plus arbitrary video fallback/inspection.
python -m svt_agent.run --video data/example.mp4 --svt data/example.svt.jsonl \
    --question "What happens after the person reaches the door?" \
    --base-url http://localhost:8000/v1 --model svt-llm
```

Video tools are `get_video_info`, `inspect_frames`, and `inspect_interval`. In hybrid mode the
planner also receives `list_entities`, `query_svt`, `relate`, and `verify`. `--no-verify` disables all
visual tools and therefore cannot be used in video-only mode.

## Run on the HPC (A100 40 GB)

1. Clone the repo anywhere under `/scratch/$USER` (the scripts find it from their own location)
   and check the paths at the top of `hpc/common.sh`. Then `bash hpc/validate.sh` checks the setup on CPU.
2. On a node with internet: `bash hpc/setup.sh`. This pulls the vLLM container, downloads
   Qwen3.5-4B and 9B, and writes the demo data. Compute jobs run with `HF_HUB_OFFLINE=1`.
3. In `hpc/serve.slurm` and `hpc/eval_grid.slurm`, set the two lines marked `EDIT`
   (partition and A100 gres name).
4. **Smoke test on the 4B model first.** It checks that this vLLM build runs the Qwen3.5
   architecture on Ampere and that `qwen3_coder` parses its tool calls. Servers start
   text-only by default (`TEXT_ONLY=1`), so pass `--no-verify`; serve with `TEXT_ONLY=0`
   to test the image verifier:
   ```bash
   cd /scratch/$USER/<repo> && mkdir -p logs
   MODEL_KEY=qwen35-4b sbatch hpc/serve.slurm
   # then, from another shell on that node (srun --jobid=<id> --pty bash):
   source hpc/common.sh
   apptainer exec -B /scratch/$USER $SIF python3 -m svt_agent.run --svt data/demo.svt.jsonl \
       --question "When does the ball start rolling?" --base-url http://localhost:<port>/v1 --model svt-llm \
       --no-verify
   ```
5. Run the grid, one job per model; results accumulate in `results/grid.csv`:
   ```bash
   for m in qwen35-4b qwen35-9b; do MODEL_KEY=$m sbatch hpc/eval_grid.slurm; done
   ```
6. For Qwen3.8-27B, run `bash hpc/setup.sh qwen38-27b-int4` (defaults to
   `RedHatAI/Qwen3.8-27B-INT4`; override with `QWEN38_INT4_REPO`), then submit it like the others.

## Plugging in your real SVT

Write your tracker output as the JSONL described at the top of `svt_agent/svt.py`
(header line with `fps`, frame size and an optional `video` path, then one row per entity
per frame with `box` and optional `kp`). If `video` is set, the verifier crops real frames;
otherwise it renders the synthetic stand-in. Keypoint names follow COCO (`right_wrist`, ...).

## Reading the eval

`results/<run>/per_question.jsonl` has, per question: whether any query parsed and ran, the
score (exact match for counts and moments within 0.5 s, temporal IoU for intervals), tool
errors, steps, tokens, the predicted vs. gold query, and the model's answer. Full message
traces are next to it. `summary.json` averages these; `grid.csv` collects one row per run.

The 7 demo questions only test the plumbing. The real study needs the ~200-question dev set
over your own videos described in the planning doc.

## Known gaps

- **SQL baseline arm** isn't built yet. It needs the SVT loaded into DuckDB/SQLite and a
  `sql_query` tool.
- **`smolagents` CodeAgent arm** isn't built yet.
- **LoRA training** isn't included; the vLLM side is just `--enable-lora --lora-modules svt=<dir>`.
- **Gemma 4 preset** leaves the tool-parser flags blank; take them from the vLLM recipe.
- **Tool-call parsers**: `qwen3_coder` for Qwen3.5/3.6 (from their cards), `qwen3_xml` for
  Qwen3.8 (from the RedHatAI INT4 card). Check `tool_errors` in the smoke test either way.
- **Distance thresholds** are in pixels by default, so they depend on resolution.
  `normalize: "person_height"` makes them scale-free and is the better default for real video.
