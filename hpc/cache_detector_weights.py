"""Point Ultralytics at this project's weight folder and cache every detector weight.

Run with the SVT environment's Python, after `source hpc/common.sh` (which sets
YOLO_CONFIG_DIR so this project gets its own Ultralytics settings file instead of the
shared ~/.config/Ultralytics/settings.json):

  python hpc/cache_detector_weights.py                  # settings + download all weights
  python hpc/cache_detector_weights.py --settings-only  # just the settings (fast, no network)

Weights land in data/model_cache/: YOLO-World and its CLIP text encoder under
ultralytics/, the pose models under rtmlib/ (unless TORCH_HOME points elsewhere).
GPU nodes may have no internet, so run the full form on a login node once.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "data" / "model_cache" / "ultralytics"


def configure_ultralytics() -> Path:
    if not os.environ.get("YOLO_CONFIG_DIR"):
        sys.exit("YOLO_CONFIG_DIR is not set; run `source hpc/common.sh` first")
    from ultralytics.utils import SETTINGS

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if SETTINGS.get("weights_dir") != str(WEIGHTS_DIR):  # write only when it changes
        SETTINGS.update(weights_dir=str(WEIGHTS_DIR))
    return Path(SETTINGS["weights_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    weights_dir = configure_ultralytics()
    print(f"Ultralytics weights_dir: {weights_dir}")
    if args.settings_only:
        return

    from experiments.object_detection.detector import load_object_detector
    from experiments.skeleton_detector.detector import load_pose_engine

    load_object_detector()  # YOLO-World checkpoint + CLIP ViT-B/32 text encoder
    load_pose_engine(runtime="rtmlib", device="cpu")  # person detector + RTMPose
    clip = sorted(p.name for p in (weights_dir / "clip").glob("*.pt"))
    print(f"cached: YOLO-World, CLIP ({', '.join(clip) or 'not found'}), pose models")


if __name__ == "__main__":
    main()
