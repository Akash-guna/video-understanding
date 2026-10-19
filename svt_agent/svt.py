"""Spatio-visual trace (SVT): per-frame tracked entities, boxes and keypoints.

The real SVT schema is not final, so this module fixes a minimal, explicit one
that the DSL and executor depend on. Swap `SVT.load` for your own loader as long
as it fills the same arrays.

On-disk format (JSONL, one row per entity per frame):
    {"frame": 12, "track_id": 1, "cls": "person",
     "box": [x1, y1, x2, y2],
     "kp": {"right_wrist": [x, y, conf], ...}}      # optional
plus a header line first:
    {"_meta": {"fps": 10, "width": 640, "height": 360, "n_frames": 300, "video": "path/or/null"}}

Entity ids exposed to the model are "<cls>_<track_id>", e.g. "person_1".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


@dataclass
class Track:
    entity_id: str
    cls: str
    # (n_frames, 4) boxes in pixels, NaN where the entity is absent
    boxes: np.ndarray
    # keypoint name -> (n_frames, 3) [x, y, conf], NaN where absent
    keypoints: dict[str, np.ndarray] = field(default_factory=dict)

    def present(self) -> np.ndarray:
        return ~np.isnan(self.boxes[:, 0])

    def summary(self, fps: float) -> dict:
        idx = np.flatnonzero(self.present())
        out = {"entity": self.entity_id, "class": self.cls}
        if idx.size:
            out["visible_s"] = [round(idx[0] / fps, 2), round(idx[-1] / fps, 2)]
            out["visible_frames"] = int(idx.size)
        if self.keypoints:
            out["parts"] = sorted(self.keypoints)
        return out


@dataclass
class SVT:
    fps: float
    width: int
    height: int
    n_frames: int
    tracks: dict[str, Track]
    video: str | None = None

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.fps

    def entity(self, entity_id: str) -> Track:
        if entity_id not in self.tracks:
            raise KeyError(
                f"unknown entity '{entity_id}'. Known: {sorted(self.tracks)}"
            )
        return self.tracks[entity_id]

    def list_entities(self) -> list[dict]:
        return [t.summary(self.fps) for t in self.tracks.values()]

    # ---------- IO ----------
    @classmethod
    def load(cls, path: str | Path) -> "SVT":
        path = Path(path)
        with path.open() as f:
            meta = json.loads(f.readline())["_meta"]
            rows = [json.loads(line) for line in f if line.strip()]
        n = int(meta["n_frames"])
        tracks: dict[str, Track] = {}
        for r in rows:
            eid = f"{r['cls']}_{r['track_id']}"
            t = tracks.get(eid)
            if t is None:
                t = Track(eid, r["cls"], np.full((n, 4), np.nan))
                tracks[eid] = t
            fr = int(r["frame"])
            t.boxes[fr] = r["box"]
            for name, xyc in (r.get("kp") or {}).items():
                arr = t.keypoints.get(name)
                if arr is None:
                    arr = np.full((n, 3), np.nan)
                    t.keypoints[name] = arr
                arr[fr] = xyc
        video = meta.get("video")
        if video and not Path(video).is_absolute():
            video = str((path.parent / video).resolve())
        return cls(meta["fps"], meta["width"], meta["height"], n, tracks, video)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        with path.open("w") as f:
            f.write(json.dumps({"_meta": {
                "fps": self.fps, "width": self.width, "height": self.height,
                "n_frames": self.n_frames, "video": self.video}}) + "\n")
            for t in self.tracks.values():
                cls_, tid = t.entity_id.rsplit("_", 1)
                for fr in np.flatnonzero(t.present()):
                    row = {"frame": int(fr), "track_id": int(tid), "cls": cls_,
                           "box": [round(float(v), 1) for v in t.boxes[fr]]}
                    kp = {k: [round(float(v), 1) for v in a[fr]]
                          for k, a in t.keypoints.items() if not np.isnan(a[fr, 0])}
                    if kp:
                        row["kp"] = kp
                    f.write(json.dumps(row) + "\n")
