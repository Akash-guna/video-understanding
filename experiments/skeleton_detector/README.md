# Skeleton Detector Experiment

This experiment converts a video into frame-indexed JSON containing person
boxes and labeled 2D skeleton points. It uses
[RTMPose-L Body26 384x288](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-384x288.py)
with MMPose's default RTMDet human detector.

This first version performs detection only. `detection_index` is local to one
frame and is not a persistent `track_id`.

## Environment

The lightweight ONNX runtime is the recommended local setup, particularly on
macOS. Use Python 3.10 or 3.11 rather than the system's Python 3.14:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install opencv-python rtmlib onnxruntime
```

The exact official RTMPose-L Body26 384x288 ONNX archive and the human detector
are downloaded into the normal model cache on the first run. Their reusable
model keys, official links, keypoint names, and skeleton edges are defined once
in `models.py`.

For a Linux/CUDA environment, the full MMPose runtime remains available via
`--runtime mmpose`; install PyTorch, MMPose, MMDetection, MMCV, and MMEngine
using the official OpenMMLab installation guide.

## Run

Start with a short diagnostic run:

```bash
python -m experiments.skeleton_detector.run \
  data/cast_bench/videos/sav_000267.mp4 \
  --max-frames 100 \
  --runtime rtmlib \
  --indent 2 \
  --render
```

By default the JSON and optional annotated MP4 are written under
`experiments/skeleton_detector/outputs/`, which is ignored by Git.

Select the device explicitly when necessary:

```bash
python -m experiments.skeleton_detector.run VIDEO.mp4 --device cpu
```

## Python API

```python
from experiments.skeleton_detector import detect_skeletons

frames = detect_skeletons("video.mp4", max_frames=100)
```

Each frame contains its zero-based frame number, timestamp, person bounding
boxes, and all 26 keypoints with pixel coordinates and confidence scores.

## Generic visualization

The renderer accepts skeleton `detections`, object detections, or future tracked
`objects`. Multiple JSON/JSONL sources can be superimposed:

```bash
python -m utils.video_visualizer \
  VIDEO.mp4 \
  SKELETONS.json \
  OBJECTS.jsonl \
  combined.mp4
```

It understands `bbox`, `category`, `track_id`, and keypoints stored directly
on an entity or under `pose.keypoints`.
