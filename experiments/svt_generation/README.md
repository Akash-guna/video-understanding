# Trackerless SVT generation

This pipeline runs the existing YOLO-World object detector and RTMPose-L
Body26 pose detector over one video or a directory. It writes one
`svt.frame_detections.v1` JSONL file per video. Detections are frame-local;
`detection_id` is not identity and the pipeline does not perform tracking.

## Install

Use Python 3.10 or 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r experiments/svt_generation/requirements.txt
```

The default RTMLib installation uses CPU pose inference. On a CUDA machine,
install a CUDA-enabled PyTorch build for YOLO-World. To accelerate RTMLib pose
inference too, replace `onnxruntime` with the CUDA-compatible
`onnxruntime-gpu` build for that machine. The CLI reports the independently
selected object and pose devices before loading the models.

## Small test

```bash
python -m experiments.svt_generation.run \
  data/agqa/videos/TJZ0P.mp4 \
  --output-dir data/agqa/svt \
  --max-frames 100
```

## Full AGQA directory

```bash
python -m experiments.svt_generation.run \
  data/agqa/videos \
  --output-dir data/agqa/svt
```

Useful controls:

- `--device auto` selects CUDA, then Apple MPS, then CPU.
- `--max-videos N` and `--max-frames N` provide bounded test runs.
- `--no-pose` or `--no-objects` runs only one detector.
- `--force` regenerates completed files.
- `--fail-fast` stops on the first failed video; the default logs failures and continues.

Each output is written to a temporary sibling and atomically renamed only after
completion. On rerun, finalized outputs are skipped. If a run stops during one
video, only that video is repeated; all earlier videos resume by being skipped.

The outer `tqdm` bar tracks videos and the inner bars track object and pose
frames. Models are loaded once and reused across all videos in the process.
