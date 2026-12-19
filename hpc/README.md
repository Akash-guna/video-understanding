# HPC setup and test runbook

Every step to go from nothing to a tested planner server on the NYU cluster, in order.
The steps that need a GPU come last. Everything before them runs on CPU.

| Setting | Value |
|---|---|
| Partition | `c12m85-a100-1` (1× A100 40 GB, 12 CPUs, 85 GB RAM per node) |
| GPU (gres) | `gpu:a100:1` |
| Account | `csci_ga_2271-2026fa` |
| Container tool | `singularity` (SingularityCE 4.5; `apptainer` is not installed) |
| Scratch layout | repo, image, model weights and build temp all under `/scratch/$USER` |

These are already set in `serve.slurm`, `eval_grid.slurm` and `smoke.slurm`. If your values
differ, edit the `#SBATCH` lines, then check them with `sbatch --test-only` (step 6).

## 1. Find your Slurm account (once)

```bash
sacctmgr show assoc user=$USER format=account%30,partition%20
sacctmgr show user $USER format=user,defaultaccount%30
```

## 2. GitHub access from the cluster (once)

The repo is private. Use an SSH key over port 443, because cluster nodes may block port 22.

```bash
ssh-keygen -t ed25519 -C "$USER@nyu-hpc" -f ~/.ssh/id_ed25519_github
cat >> ~/.ssh/config <<'EOF'
Host github.com
  HostName ssh.github.com
  Port 443
  User git
  IdentityFile ~/.ssh/id_ed25519_github
EOF
chmod 600 ~/.ssh/config
cat ~/.ssh/id_ed25519_github.pub      # add at GitHub → Settings → SSH and GPG keys
ssh -T git@github.com                 # expect "Hi <user>! You've successfully authenticated"
```

## 3. Clone

```bash
cd /scratch/$USER
git clone -b agent git@github.com:Akash-guna/video-understanding.git
cd video-understanding
mkdir -p logs
```

The folder name doesn't matter. The scripts find the repo from their own location.

## 4. Setup: container, model weights, demo data

Run this on a node with internet access. It takes about **1–1.5 hours** the first time, almost
all of it building the container image. If you're inside a job, make sure it has at least
2 hours left (`squeue -u $USER -o "%.10i %.10L"`).

```bash
curl -sI https://huggingface.co | head -1      # expect HTTP/2 200
bash hpc/setup.sh                              # ends with "setup done"
```

What it does:
1. **Pulls `vllm/vllm-openai` into `/scratch/$USER/containers/vllm-openai.sif`** (about 9 GB of
   layers). The image is unpacked in `/scratch/$USER/.apptainer_tmp`, not `/tmp`, which is too
   small. The output goes quiet for long stretches. The `xattr` / `EPERM` warnings are harmless.
2. **Prints `vllm X.Y.Z`.** Pin that version in `hpc/common.sh` (`VLLM_IMAGE=...:vX.Y.Z`) so
   later pulls give the same result.
3. **Downloads Qwen3.5-4B and 9B** (about 30 GB) into `/scratch/$USER/hf`. GPU jobs run with
   `HF_HUB_OFFLINE=1`, so they need the weights already downloaded.
4. **Installs PyAV** in the persistent user environment when the container lacks a video decoder.
5. **Writes the demo data** to `data/`.

For the larger models: `bash hpc/setup.sh qwen38-27b-int4 qwen36-35b-a3b-int4`.

### Checking that the image build is still running

Run these in a second shell on the same node (`ssh <node>`):

```bash
ps -u $USER -o pid,etime,%cpu,args | grep -v grep | grep -iE "singularity|squash"
grep wchar /proc/<pid>/io; sleep 30; grep wchar /proc/<pid>/io   # must increase
```

If `wchar` increases, it's progressing. On scratch, 3 MB/s is normal. If it stays exactly the
same for about 10 minutes, the build is stuck. The packing step (`mksquashfs`) shows high CPU
and little output.

### Downloading the weights while the image builds (optional)

Any Python with `huggingface_hub` can fill the same cache. `setup.sh` then skips those models.

```bash
python3 -m venv ~/venvs/svt && source ~/venvs/svt/bin/activate
pip install -q huggingface_hub
export HF_HOME=/scratch/$USER/hf
for r in Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B; do
  python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], ignore_patterns=['*.gguf'])" "$r"
done
```

Don't start a second `setup.sh` while one is pulling. It would start a second build.

## 5. CPU checks (no GPU)

```bash
bash hpc/validate.sh --container               # expect: passed 22, failed 0, warnings 0
```

This checks script syntax, model presets and their tool-call parsers, and the vLLM flags (dry
run: text-only vs. image input). It also checks the Hugging Face repos exist, and runs the agent
with fake and oracle models plus pytest, all inside the container.

## 6. Check Slurm accepts the jobs (free, nothing runs)

```bash
sbatch --test-only hpc/smoke.slurm
sbatch --test-only hpc/serve.slurm
sbatch --test-only hpc/eval_grid.slurm
```

Each prints `Job <id> to start at ...`. An error here means the partition, account or gres is wrong.

## 7. GPU smoke test (4B model, 3 questions, 45-minute cap)

As a batch job:

```bash
sbatch hpc/smoke.slurm
squeue -u $USER                                 # PD = waiting, R = running
tail -f logs/smoke_<id>.out
```

Or interactively:

```bash
srun --account=csci_ga_2271-2026fa --partition=c12m85-a100-1 --gres=gpu:a100:1 \
     --cpus-per-task=12 --mem=64G --time=00:45:00 --pty bash
bash hpc/validate.sh --gpu
exit
```

It passes if you see `vLLM serves qwen35-4b`, `tool calls parsed` and `model ran valid queries`.
The server log is in `logs/vllm_qwen35-4b_<id>.log` and the traces in `logs/validate_gpu_<id>/`.

## 8. Next runs

Keep these small. A full grid runs 6 configurations per model.

```bash
MODEL_KEY=qwen35-4b PROMPTS=fewshot THINKING=off sbatch --time=00:45:00 hpc/eval_grid.slurm
MODEL_KEY=qwen35-9b sbatch hpc/serve.slurm      # interactive server; node and port in logs/serve_<id>.out
```

For direct video inspection, serve the multimodal model instead of the default text-only planner:

```bash
export TEXT_ONLY=0
source hpc/common.sh
start_vllm qwen35-4b 8000

$CT exec --nv -B "$SCRATCH_DIR" "$SIF" python3 -m svt_agent.run \
  --video data/example.mp4 \
  --question "What does the person pick up?" \
  --base-url http://localhost:8000/v1 --model svt-llm \
  --trace results/video_only_trace.json
```

## 9. Prepare AGQA data (videos, questions, SVTs)

One command submits the whole pipeline as dependent jobs. The three downloads run in
parallel on CPU nodes, and the 16 GB video zip itself is fetched over 8 parallel
connections. GPU array tasks then generate SVTs in parallel.

```text
download videos (CPU, 16.3 GB) ───┐
                                  ├─> select videos + answer vocabulary (CPU)
download questions (CPU, 142 MB) ─┘        └─> SVT generation, NUM_SHARDS GPU tasks
download Action Genome (CPU, 312 MB)                ├─> completeness check (CPU)
                                                    └─> back up SVTs (CPU)
```

The repository can live anywhere, including your home folder, but `data/` must be on
scratch (about 35 GB; home quotas are small). The scripts refuse to run otherwise. If your
clone is not on scratch, point `data/` there once, from the repository root:

```bash
mkdir -p /scratch/$USER/video-understanding-data
[ -d data ] && mv data/* /scratch/$USER/video-understanding-data/ && rmdir data
ln -s /scratch/$USER/video-understanding-data data
```

Once, on a login node (needs internet), after `hpc/setup.sh`:

```bash
bash hpc/setup_svt_env.sh     # YOLO-World + RTMPose + gdown on scratch, weights cached
```

Then:

```bash
MAX_VIDEOS=50 NUM_SHARDS=2 bash hpc/prepare_agqa.sh   # small first run; check timings
bash hpc/prepare_agqa.sh                              # every test-split video, 8 GPU shards
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `NUM_SHARDS` | 8 | GPU array tasks; each loads the models once and takes every Nth video |
| `MAX_PARALLEL` | 4 | GPU tasks allowed to run at the same time |
| `PARTS` | 8 | parallel connections for the video download |
| `SCOPE` | `test` | `test`: videos with test-split questions; `all`: all 9,848 videos |
| `MAX_VIDEOS`, `SEED` | all, 42 | seeded sample; the same values in `eval_agqa` select the same videos |
| `CPU_PARTITION` | `n2c48m24` | partition for the CPU jobs; the cluster requires one (`sinfo -s` lists them) |
| `SKIP_DOWNLOAD=1` | off | skip the download jobs |
| `SKIP_ACTION_GENOME=1` | off | skip the Action Genome annotations |
| `ARCHIVE_DIR` | `/archive/$USER/video-understanding` if it exists, else `~/video-understanding-backups` | where SVT backups go |
| `SKIP_ARCHIVE=1` | off | skip the backup job |
| `FORCE=1` | off | submit even if the free-space check fails |

What lands where (all ignored by Git, and matching the `eval_agqa` defaults):

| Path | Contents | Size |
| --- | --- | --- |
| `data/agqa/videos/` | Charades 480p videos | 16 GB (plus the 16 GB zip while unpacking) |
| `data/agqa/questions/` | `train_balanced.txt`, `test_balanced.txt`, `answer_vocabulary.json` | 2.3 GB |
| `data/agqa/action_genome/` | Action Genome frame annotations (`frame_list.txt`, `*.pkl`, class lists) | 312 MB |
| `data/agqa/svt/` | one `VIDEO.svt.jsonl` per selected video, plus `failures.jsonl` | measured by the first run |
| `data/agqa/svt_videos.txt`, `svt_missing.txt` | selected videos; those still without an SVT | small |

The script checks free disk space before submitting (about 42 GB for a fresh run) and
prints `myquota`. If compute nodes have no internet, download on a login node first:

```bash
for what in questions action_genome videos; do bash hpc/agqa_download.sbatch $what; done
SKIP_DOWNLOAD=1 bash hpc/prepare_agqa.sh
```

**Checking the setup.** `python3 hpc/doctor.py` checks everything above: the repository
and `data/` location, cluster tools, the vLLM container and its packages, LLM weights, the
SVT environment, cached detector weights, every download (exact file sizes), SVT progress
and queued jobs. It prints a fix for each problem; `--quick` skips the slower package imports.

`--gpu` also runs a little of every workload that must use the GPU and checks that it stays
there: PyTorch in the SVT environment, YOLO-World on one frame, both ONNX pose models
(person detector and RTMPose), and PyTorch inside the vLLM container started with `--nv`.
Each can silently fall back to the CPU, so run it on a GPU node after any environment
change:

```bash
sbatch --account=csci_ga_2271-2026fa --partition=c12m85-a100-1 --gres=gpu:a100:1 \
       --time=00:15:00 --output=logs/doctor_gpu_%j.out --wrap "python3 hpc/doctor.py --gpu"
```

**Resuming.** Every step can be rerun: each download connection resumes its own byte
range, the reassembled zip is CRC-checked before unpacking, and finished inputs and SVTs
are skipped. Rerunning the script after a failure or timeout only does the remaining work.
`data/agqa/svt/failures.jsonl` records per-video errors.

**Backups.** Scratch deletes files that go unused for a while, and SVTs cost GPU time, so
the last job copies the SVTs, the video list and the answer vocabulary into a dated
archive under `ARCHIVE_DIR`. Restore from the repository root with
`tar -xzf <ARCHIVE_DIR>/agqa_svt_<timestamp>.tar.gz`. Videos and questions are not backed
up; the download job fetches them again.

**Licences.** Charades videos are for non-commercial research use only; keep them off
public storage. Cite AGQA and Action Genome when publishing results.

### Evaluating on AGQA

`hpc/eval_agqa.slurm` starts vLLM once and runs `svt_agent.eval_agqa` for each variant on
the same seeded questions. Every run also scores the video-only baseline, so the model is
served with image input on. Results go to
`results/agqa/<model>_v<videos>x<questions>_s<seed>_think-<mode>/<variant>/`, and the log
ends with a side-by-side accuracy, token and image table. Rerunning the same settings
resumes from the questions already answered.

```bash
sbatch hpc/eval_agqa.slurm                                  # 4B, 20 videos: base vs examples
MAX_VIDEOS=100 VARIANTS="base examples examples-chat" sbatch hpc/eval_agqa.slurm
MODEL_KEY=qwen35-9b THINKING=low sbatch hpc/eval_agqa.slurm
```

To see why a run scored as it did, analyze its folders. This needs only `python3`, so it
runs on the login node:

```bash
python3 svt_agent/analyze_agqa.py results/agqa/*/*/              # one report per run + summary
python3 svt_agent/analyze_agqa.py results/agqa/*/*/ --questions  # + each question's tool calls
```

The report covers paired accuracy with a sign test, accuracy by question type, how runs
ended, planner versus inspector tokens, SVT query failures, repeated calls, and how many
visual inspections looked at a time an SVT result had pointed to.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `no space left on device` while pulling | Image unpacked in `/tmp` | Fixed in `setup.sh` (temp on scratch). Remove `/tmp/build-temp-*`, rerun |
| `apptainer: command not found` | Only `singularity` installed | Scripts fall back to `singularity`. Use `validate.sh --container` rather than a hand-written `PY=` |
| `"python": executable file not found` | The image has `python3` only | Fixed. Scripts call `python3` inside the container |
| `huggingface-cli: command not found` | Removed in huggingface_hub 2.x | Fixed. `setup.sh` uses `snapshot_download` |
| `setup.sh` skips the pull but the image is broken | Half-written `.sif` from a killed pull | `rm -f /scratch/$USER/containers/vllm-openai.sif`, rerun |
| Scratch filling up | `build-temp-*` left by killed pulls | When no pull is running: `rm -rf /scratch/$USER/.apptainer_tmp/*` |
| vLLM rejects `--language-model-only` | vLLM version too old | `TEXT_ONLY=0 sbatch hpc/smoke.slurm` (serves with image input, more memory) |
| `tool calls not parsed` | Wrong `--tool-call-parser` for the model | Check the preset in `hpc/common.sh` against the model card |
| `Invalid account or account/partition combination` | Wrong `--account` | Step 1, then edit the `#SBATCH --account` lines |

### Compare planner examples on AGQA

Run from the repository root after preparing AGQA and the Qwen3.5-4B weights.

```bash
mkdir -p logs
MODEL_KEY=qwen35-4b MAX_VIDEOS=100 QUESTIONS_PER_VIDEO=1 SEED=42 THINKING=off \
  VARIANTS="base examples meta" OUT_ROOT=results/agqa_meta \
  EXTRA_ARGS="--max-steps 10 --max-images-sent 15" \
  sbatch --time=06:00:00 hpc/eval_agqa.slurm
```

| Variant | Bundled planner prompt | Additional worked examples | Strategy guidance |
|---|---|---|---|
| base | fewshot | None | Default |
| examples | fewshot | Tool-compatible system transcripts | Default |
| meta | fewshot | Same transcripts as examples | Strategy notes and three examples of adapting a plan |

Compare meta with examples to measure the effect of the added guidance.
All three variants run in both SVT-assisted and video-only modes. The scripts
use question IDs to check that the runs cover the same questions. Read the
six-row table with the following command.

```bash
cat results/agqa_meta/qwen35-4b_v100x1_s42_think-off/base-examples-meta.md
```

### Explain the paired token gap

Run this on the login node with Python 3 and an existing evaluation directory.
It reads `per_question.jsonl` and the two saved traces for each question.
No model or GPU is needed.

```bash
run=results/agqa_meta/qwen35-4b_v100x1_s42_think-off/meta
python3 svt_agent/token_gap.py "$run" --csv "$run/token_gap.csv"
```

Positive values mean more tokens for SVT. This reverses the savings convention
in Table 3. Check the number of excluded pairs before comparing averages.
The input and generated output gaps sum to the total. Visual model input may
include image tokens. The counts measure reported token volume, which may
include cached prompts, so they cannot establish compute time or dollar cost.

For each question, match planner calls by ordinal position up to the shorter
run length, including any forced answer calls. This controls for the number of
turns in the matched portion. The actions at the same position can differ.
The components partition the gap exactly before rounding.

- The first prompt size is a reference level. For M matched calls, count
  it once initially and M-1 times on follow-ups. It includes tool schemas,
  instructions, any examples and the question.
- Net growth sums each matched follow-up prompt's deviation from that
  reference. A schema removal can make this negative.
- Count generated output separately. All input and output beyond M enter
  the unmatched rows, including any accumulated history in those prompts.
- Example selector and compressor inputs and outputs have their own rows. The final two rows
  cover the remaining calls outside the planner.

The action breakdown partitions matched growth. If the prompt grows by 100
tokens between calls one and two of four matched calls, that change contributes
300 tokens. A later decrease offsets it from that point onward. Each change is
grouped by the previous assistant action, including a combined label for
multiple tools. Changes can also reflect assistant messages, tool schemas
or forced-answer instructions. The labels describe associations and cannot
isolate the size or causal effect of a particular tool result.

The CSV has one row per complete pair. The `after_*` columns sum to `growth`.
The optional `planner_reasoning_gap` is already included in completions.
It is blank unless both sides report reasoning usage for every planner call.
Old traces still support the rest of the analysis. A thinking setting alone
does not establish a reasoning-token count.

### Compare dynamic demonstration selection with all examples

From the project root on HPC, run the paired evaluation on the same seeded
questions used for the meta comparison. Completed runs with matching manifests
under this output root resume automatically.

```bash
mkdir -p logs
MODEL_KEY=qwen35-4b MAX_VIDEOS=100 QUESTIONS_PER_VIDEO=1 SEED=42 THINKING=off \
  VARIANTS="examples dynamic" OUT_ROOT=results/agqa_meta \
  EXTRA_ARGS="--max-steps 10 --max-images-sent 15" \
  sbatch --time=06:00:00 hpc/eval_agqa.slurm
```

Read the results after the job finishes.

```bash
run=results/agqa_meta/qwen35-4b_v100x1_s42_think-off
cat "$run/examples-dynamic.md"
python3 svt_agent/token_gap.py "$run/dynamic" --csv "$run/dynamic/token_gap.csv"
```

Both variants use system transcripts. The dynamic variant first filters by
available tools, then matches the question to demonstration questions using
keywords for counting, appearance, temporal order, time boundaries, object
interaction and general activity. A compound question can select two examples.
If no category matches, the selector uses word overlap or a general activity
example. Ties preserve file order. Selection requires no model call or label.
Only one bundled demonstration supports video-only mode, so that prompt stays
the same across both variants.

For a single run, pass `--examples svt_agent/examples.json --dynamic-examples`
to either `svt_agent.run` or `svt_agent.eval_agqa`. Use `--max-examples 1` to
limit selection to one. The default dynamic cap is two. Without the dynamic
flag the original file-order behavior applies. Inspect `example_questions`
and `examples_used` in each trace to audit what the agent saw. The built-in
few-shot instructions and tool definitions are unchanged.

### Compare rules, hybrid selection and LLM selection

The `hybrid` and `llm` variants reuse the served planner model for a separate
text-only request before planning. Both first discard examples using unavailable
tools. If fewer than two candidates remain, the selector skips inference.
This includes the bundled video-only case.

- `dynamic` uses the existing keyword rules.
- `hybrid` uses rules when the question has one specific intent and exactly
  one example has that same intent alone. Missing, generic activity, ambiguous
  and compound matches go to the model.
- `llm` asks the model whenever there is a choice.

The selector sees the incoming question and candidate IDs, questions and
tool names. It receives no video, answer labels or example results. It returns
one or two IDs by default. Thinking is off, temperature is zero and the
output limit is 32 tokens. Invalid IDs, malformed responses and request errors
fall back to the dynamic rules. The selection request does not consume a
planner step. Completed calls count toward total tokens and model latency,
including replies that triggered fallback. Request timeouts contribute to
wall time but have no reported token usage.

Run from the HPC project directory. Existing compatible runs resume under
the same root. To repeat all variants from scratch use a fresh output root.

```bash
mkdir -p logs
MODEL_KEY=qwen35-4b MAX_VIDEOS=100 QUESTIONS_PER_VIDEO=1 SEED=42 THINKING=off \
  VARIANTS="examples dynamic hybrid llm" OUT_ROOT=results/agqa_meta \
  EXTRA_ARGS="--max-steps 10 --max-images-sent 15" \
  sbatch --time=06:00:00 hpc/eval_agqa.slurm
```

After the job finishes, inspect the all-question and common error-free tables.

```bash
run=results/agqa_meta/qwen35-4b_v100x1_s42_think-off
cat "$run/examples-dynamic-hybrid-llm.md"
python3 svt_agent/token_gap.py "$run/hybrid" --csv "$run/hybrid/token_gap.csv"
```

The second table excludes a question across all variants if either mode in any
variant recorded an evaluation error. It includes rule fallbacks. Mean selector
tokens average over all included questions, including zero-call cases. Check
`selection_route`, `example_questions` and `cost.summary.selector` in the trace
for individual decisions. For either Python CLI, pass
`--examples svt_agent/examples.json --example-selector hybrid` or use
`--example-selector llm` in place of `--example-selector hybrid`.

### Compress demonstrations for each question

The `compressed` variant sends the current question and every compatible
demonstration in one request to the served planner model before the first
planning turn. Each mode runs independently. The model sees no target answer,
answer vocabulary, video frames or evaluation metadata. It is asked to keep
more detail for relevant examples and condense the others to short clauses.
The renderer keeps each original question, ordered tool names and final answer.
It replaces detailed arguments and results with the generated evidence summary.
Each question gets fresh summaries, reused only within that planner conversation.

```bash
mkdir -p logs
MODEL_KEY=qwen35-4b MAX_VIDEOS=100 QUESTIONS_PER_VIDEO=1 SEED=42 THINKING=off \
  VARIANTS="examples compressed" OUT_ROOT=results/agqa_compression_v2 \
  EXTRA_ARGS="--max-steps 10 --max-images-sent 15" \
  sbatch --time=06:00:00 hpc/eval_agqa.slurm
```

Use one writer per variant directory. Existing compatible runs resume.
If this directory already contains a static compression run, set a fresh
`OUT_ROOT` for both variants. The manifest distinguishes question-conditioned
compression from the earlier cached version.

```bash
run=results/agqa_compression_v2/qwen35-4b_v100x1_s42_think-off
cat "$run/examples-compressed.md"
python3 svt_agent/token_gap.py "$run/compressed"
python3 svt_agent/analyze_agqa.py "$run/examples" "$run/compressed"
```

Compression uses temperature zero, thinking off and a 512-token output limit.
Its input and output tokens and model latency count toward each question's
totals. The extra call does not use a planner step. The model receives a JSON schema for the compatible example IDs.
Each rejected summary keeps its original transcript while other valid
summaries remain compressed. If the full response cannot be parsed or the
request fails, the planner gets the original demonstrations. The comparison
table reports accepted summaries, fallback questions and compressor tokens.
A timeout contributes to wall time but has no reported token usage. The
system prompt in each trace shows the actual summaries. Review these for
factual consistency, since the validation checks structure and length only.
The same mode is available in both CLIs with
`--examples svt_agent/examples.json --examples-format compressed`.

### Keep the two closest demonstrations in full

The `guided` variant ranks compatible examples by the reasoning task, evidence
needed and tool sequence for each question. One request returns two ranked
IDs and summaries of the remaining examples. The agent copies both full
transcripts from the library, including arguments, tool results and answers.
It instructs the planner to follow the first template, use the second for
complementary steps or recovery, and adapt both to the current evidence.
The prompt guides the planner without enforcing a fixed sequence.

With the bundled library, SVT receives two complete demonstrations and four
brief references. Video-only receives its single eligible transcript and skips
the ranking call. Invalid rankings fall back to two rule-based choices.
An invalid summary falls back to the stored strategy note when available.
The traces record the full demonstration questions in rank order under
`guided_templates`, along with the actual prompt and `selection_route`.
The ranking and summarization call is charged to the compressor role.

For a fresh comparison of all three variants, run the following from the
project root. The default output directory is separate from job 85064.

```bash
bash hpc/submit_compression.sh
```

The equivalent explicit submission follows.

```bash
mkdir -p logs
MODEL_KEY=qwen35-4b MAX_VIDEOS=100 QUESTIONS_PER_VIDEO=1 SEED=42 THINKING=off \
  VARIANTS="examples compressed guided" OUT_ROOT=results/agqa_compression_v2 \
  EXTRA_ARGS="--max-steps 10 --max-images-sent 15" \
  sbatch --time=06:00:00 hpc/eval_agqa.slurm
```

Run `python3 hpc/check_eval.py` during or after evaluation for rejection counts.
Each saved trace has a `compression_info` field with the compressor response,
original example IDs, finish reason and any validation issues. The per-question
metrics omit the raw text. The summary reports accepted and requested counts
and rejection reasons under `compression_stats`. The two full guided templates
are excluded from the summary denominator. A response-level failure counts
once even when it prevents several summaries. An unknown crop label now
returns a tool error so the agent may retry with an exact label or full frame.

After completion, read the comparison and paired token breakdown.

```bash
run=results/agqa_compression_v2/qwen35-4b_v100x1_s42_think-off
cat "$run/examples-compressed-guided.md"
python3 svt_agent/token_gap.py "$run/guided"
```

To run just this variant set `VARIANTS="guided"`. For either Python CLI, use
`--examples svt_agent/examples.json --examples-format guided`.

### Diagnose an AGQA evaluation

From the HPC project root, run the following on the login node. The checker
uses standard-library Python and reads job metadata, logs and results.

```bash
python3 hpc/check_eval.py
```

It selects the highest job ID among recent `eval-agqa` jobs and local logs.
Pass a job ID for a particular submission, or inspect an output directory
without Slurm. The files reflect current progress if a later job resumed there.

```bash
python3 hpc/check_eval.py 123456
python3 hpc/check_eval.py --run-dir results/agqa_question_compression/qwen35-4b_v100x1_s42_think-off
```

The checker reports scheduler status, the current checkout, startup errors,
per-variant progress, malformed records, duplicate IDs, mode errors and
summary mismatches. An incomplete line during a running job may be a write
in progress. Recheck after completion. The script never resubmits jobs or
changes result files.

New submissions append diagnostics to `logs/eval_agqa_<jobid>.out` on normal
shell exit, including failures, while preserving the job's original exit code.
Hard kills may skip this hook. Use the standalone checker for older jobs or
timeouts. If the existing checkout predates the checker, run it directly from
the fetched branch without switching the working tree.

```bash
git fetch origin feature/compressed-examples &&
  git show FETCH_HEAD:hpc/check_eval.py | python3 -
```
