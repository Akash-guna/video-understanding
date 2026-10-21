# Object Detection Experiment

This experiment converts a video into frame-indexed JSONL object detections.
The default model is
[YOLOv8-S WorldV2](https://docs.ultralytics.com/models/yolo-world/), configured
with all 35 Action Genome interactable categories plus `person`. Text aliases
such as `cup`, `glass`, and `bottle` are normalized to the canonical AGQA label
`cup/glass/bottle`.

This experiment performs detection only. `detection_index` is local to a frame;
no `track_id` is emitted until a tracker actually establishes identity.

## Environment

Use the repository Python 3.11 environment:

```bash
source .venv/bin/activate
python -m pip install -r experiments/object_detection/requirements.txt
```

Ultralytics downloads the registered checkpoint into
`data/model_cache/ultralytics/` on the first run.
The reusable model name, official links, checkpoint identifier, and AGQA prompt
vocabulary live in `models.py`.

## Run

```bash
python -m experiments.object_detection.run \
  data/agqa/videos/YSKX3.mp4 \
  --max-frames 100 \
  --render
```

The default output is `outputs/VIDEO.objects.jsonl`. Its first record contains
run metadata; each remaining record contains one frame and its detections.

A custom Ultralytics-compatible checkpoint can be supplied without editing the
driver:

```bash
python -m experiments.object_detection.run VIDEO.mp4 \
  --model-name my-yolo-world \
  --model-link https://example.org/model.pt
```

## Combined visualization

Pass any number of JSON or JSONL files before the output video:

```bash
python -m utils.video_visualizer \
  VIDEO.mp4 \
  SKELETONS.json \
  OBJECTS.jsonl \
  combined.mp4
```

This overlays the object boxes and skeletons on the same frames.
