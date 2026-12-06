"""Spatio-visual traces with trackerless class and tracked-identity modes.

The default loader mode is ``class``. Rows are grouped by ``cls`` independently
in every frame, and no identity is inferred between frames. The legacy
``tracked`` mode remains available for files containing persistent
``track_id`` values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

SVTMode = Literal["class", "tracked"]


@dataclass
class Track:
    entity_id: str
    cls: str
    boxes: np.ndarray  # (n_frames, 4), NaN where absent
    keypoints: dict[str, np.ndarray] = field(default_factory=dict)

    def present(self) -> np.ndarray:
        return ~np.isnan(self.boxes[:, 0])

    def summary(self, fps: float) -> dict:
        idx = np.flatnonzero(self.present())
        out = {"entity": self.entity_id, "class": self.cls, "selector": "track"}
        if idx.size:
            out["visible_s"] = [
                round(float(idx[0] / fps), 2), round(float(idx[-1] / fps), 2)
            ]
            out["visible_frames"] = int(idx.size)
        if self.keypoints:
            out["parts"] = sorted(self.keypoints)
        return out


@dataclass
class ClassDetections:
    """All detections of one class, with frame-local slots rather than tracks."""

    cls: str
    boxes: np.ndarray  # (n_frames, max_instances, 4)
    keypoints: dict[str, np.ndarray] = field(default_factory=dict)

    def present(self) -> np.ndarray:
        return np.any(~np.isnan(self.boxes[:, :, 0]), axis=1)

    def summary(self, fps: float) -> dict:
        present = self.present()
        idx = np.flatnonzero(present)
        per_frame = np.sum(~np.isnan(self.boxes[:, :, 0]), axis=1)
        out = {
            "entity": self.cls,
            "class": self.cls,
            "selector": "any",
            "max_instances_per_frame": int(per_frame.max(initial=0)),
        }
        if idx.size:
            out["visible_s"] = [
                round(float(idx[0] / fps), 2), round(float(idx[-1] / fps), 2)
            ]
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
    tracks: dict[str, Track] = field(default_factory=dict)
    video: str | None = None
    mode: SVTMode = "tracked"
    classes: dict[str, ClassDetections] = field(default_factory=dict)

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.fps

    def entity(self, entity: str) -> Track | ClassDetections:
        collection = self.classes if self.mode == "class" else self.tracks
        if entity not in collection:
            if self.mode == "class":
                raise KeyError(
                    f"unknown class '{entity}': the detector found no '{entity}' in this "
                    f"video. Classes it found: {sorted(collection)}. Use one of these, or "
                    "look for the object with the video tools.")
            raise KeyError(f"unknown tracked entity '{entity}'. Known: {sorted(collection)}")
        return collection[entity]

    def boxes_for(self, entity: str) -> np.ndarray:
        """Return boxes as (frame, instance, xyxy) in either mode."""

        selected = self.entity(entity)
        if isinstance(selected, ClassDetections):
            return selected.boxes
        return selected.boxes[:, None, :]

    def keypoints_for(self, entity: str) -> dict[str, np.ndarray]:
        """Return keypoints as (frame, instance, xyc) in either mode."""

        selected = self.entity(entity)
        if isinstance(selected, ClassDetections):
            return selected.keypoints
        return {name: values[:, None, :] for name, values in selected.keypoints.items()}

    def class_for(self, entity: str) -> str:
        return self.entity(entity).cls

    def list_entities(self) -> list[dict]:
        selected = self.classes.values() if self.mode == "class" else self.tracks.values()
        return [item.summary(self.fps) for item in selected]

    @classmethod
    def load(cls, path: str | Path, *, mode: SVTMode = "class") -> "SVT":
        path = Path(path)
        with path.open() as stream:
            meta = json.loads(stream.readline())["_meta"]
            rows = [json.loads(line) for line in stream if line.strip()]
        n_frames = int(meta["n_frames"])
        video = meta.get("video")
        if video and not Path(video).is_absolute():
            video = str((path.parent / video).resolve())

        if mode == "tracked":
            return cls(
                meta["fps"], meta["width"], meta["height"], n_frames,
                tracks=_load_tracks(rows, n_frames), video=video, mode=mode,
            )
        if mode == "class":
            return cls(
                meta["fps"], meta["width"], meta["height"], n_frames,
                video=video, mode=mode, classes=_load_classes(rows, n_frames),
            )
        raise ValueError("mode must be 'class' or 'tracked'")

    def save(self, path: str | Path) -> None:
        """Save a tracked in-memory SVT in the legacy tracked JSONL format."""

        if self.mode != "tracked":
            raise ValueError("saving class-mode SVTs is not supported; preserve the source JSONL")
        path = Path(path)
        with path.open("w") as stream:
            stream.write(json.dumps({"_meta": {
                "fps": self.fps, "width": self.width, "height": self.height,
                "n_frames": self.n_frames, "video": self.video, "tracked": True,
            }}) + "\n")
            for track in self.tracks.values():
                cls_name, track_id = track.entity_id.rsplit("_", 1)
                for frame in np.flatnonzero(track.present()):
                    row = {
                        "frame": int(frame), "track_id": int(track_id), "cls": cls_name,
                        "box": [round(float(value), 1) for value in track.boxes[frame]],
                    }
                    kp = {
                        name: [round(float(value), 1) for value in values[frame]]
                        for name, values in track.keypoints.items()
                        if not np.isnan(values[frame, 0])
                    }
                    if kp:
                        row["kp"] = kp
                    stream.write(json.dumps(row) + "\n")


def _valid_frame(row: dict, n_frames: int) -> int:
    frame = int(row["frame"])
    if not 0 <= frame < n_frames:
        raise ValueError(f"frame {frame} outside 0..{n_frames - 1}")
    return frame


def _load_tracks(rows: list[dict], n_frames: int) -> dict[str, Track]:
    tracks: dict[str, Track] = {}
    for row in rows:
        if "track_id" not in row:
            raise ValueError(
                "tracked mode requires track_id on every row; use --svt-mode class "
                "for trackerless SVTs"
            )
        frame = _valid_frame(row, n_frames)
        entity_id = f"{row['cls']}_{row['track_id']}"
        track = tracks.get(entity_id)
        if track is None:
            track = Track(entity_id, row["cls"], np.full((n_frames, 4), np.nan))
            tracks[entity_id] = track
        track.boxes[frame] = row["box"]
        for name, coordinates in (row.get("kp") or {}).items():
            values = track.keypoints.setdefault(name, np.full((n_frames, 3), np.nan))
            values[frame] = coordinates
    return tracks


def _load_classes(rows: list[dict], n_frames: int) -> dict[str, ClassDetections]:
    grouped: dict[str, dict[int, list[dict]]] = {}
    for row in rows:
        frame = _valid_frame(row, n_frames)
        cls_name = row.get("cls")
        if not isinstance(cls_name, str) or not cls_name:
            raise ValueError("every SVT row needs a non-empty cls")
        grouped.setdefault(cls_name, {}).setdefault(frame, []).append(row)

    classes: dict[str, ClassDetections] = {}
    for cls_name, by_frame in grouped.items():
        max_instances = max(len(items) for items in by_frame.values())
        boxes = np.full((n_frames, max_instances, 4), np.nan)
        part_names = {
            name
            for items in by_frame.values()
            for row in items
            for name in (row.get("kp") or {})
        }
        keypoints = {
            name: np.full((n_frames, max_instances, 3), np.nan)
            for name in part_names
        }
        for frame, items in by_frame.items():
            for slot, row in enumerate(items):
                boxes[frame, slot] = row["box"]
                for name, coordinates in (row.get("kp") or {}).items():
                    keypoints[name][frame, slot] = coordinates
        classes[cls_name] = ClassDetections(cls_name, boxes, keypoints)
    return classes
