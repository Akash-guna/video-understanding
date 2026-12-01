"""Execute validated geometry queries against tracked or trackerless SVTs."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import numpy as np

from . import dsl
from .svt import SVT

KP_MIN_CONF = 0.3


@dataclass
class Result:
    kind: str
    intervals: list[tuple[int, int]] = field(default_factory=list)
    frame: int | None = None
    value: float | None = None
    entities: set[str] = field(default_factory=set)
    fps: float = 1.0
    note: str | None = None
    matches: list[dict] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.intervals)

    def to_model_json(self, max_items: int = 20) -> dict:
        seconds = lambda frame: round(frame / self.fps, 2)  # noqa: E731
        out: dict = {"kind": self.kind}
        if self.kind in ("when", "count", "first"):
            if self.kind == "count":
                out["count"] = self.count
            intervals = [
                {"start_s": seconds(start), "end_s": seconds(end + 1)}
                for start, end in self.intervals
            ]
            out["intervals"] = intervals[:max_items]
            if len(intervals) > max_items:
                out["truncated"] = f"{len(intervals) - max_items} more not shown"
            if not intervals:
                out["hint"] = (
                    "no frames satisfy the condition; check the threshold, the class/entity "
                    "names, and whether the parts are visible"
                )
        else:
            out["time_s"] = None if self.frame is None else seconds(self.frame)
            out["value"] = None if self.value is None else round(self.value, 3)
        if self.note:
            out["note"] = self.note
        return out

    def to_compact_json(self, max_items: int = 20) -> dict:
        """Small response sent to the planner; traces may retain richer data."""

        seconds = lambda frame: round(frame / self.fps, 2)  # noqa: E731
        if self.kind == "relate":
            return {"more": bool(self.note), "matches": [
                {"class": item["class"], "at": item["at"]} for item in self.matches
            ]}
        if self.kind in ("when", "count", "first"):
            intervals = [[seconds(a), seconds(b + 1)] for a, b in self.intervals]
            out = {"more": len(intervals) > max_items, "at": intervals[:max_items]}
            if self.kind == "count":
                out["count"] = self.count
            return out
        return {
            "at": None if self.frame is None else seconds(self.frame),
            "value": None if self.value is None else round(self.value, 3),
        }

    def candidate_intervals(self, pad_s: float = 0.5) -> list[tuple[int, int]]:
        if self.matches:
            pad = int(round(pad_s * self.fps))
            return [
                (max(0, item["frame"] - pad), item["frame"] + pad)
                for match in self.matches for item in match.get("_points", [])
            ]
        if self.intervals:
            return list(self.intervals)
        if self.frame is not None:
            pad = int(round(pad_s * self.fps))
            return [(max(0, self.frame - pad), self.frame + pad)]
        return []


class Executor:
    def __init__(self, svt: SVT):
        self.svt = svt

    # Arrays include an instance axis. In class mode slots are frame-local and
    # must never be interpreted as identity across time.
    def _points(self, ref: dsl.Ref) -> np.ndarray:
        boxes = self.svt.boxes_for(ref.entity)
        if ref.part:
            keypoints = self.svt.keypoints_for(ref.entity)
            if ref.part not in keypoints:
                available = sorted(keypoints) or "none (no keypoints for this class/entity)"
                raise ValueError(
                    f"'{ref.entity}' has no part '{ref.part}'. Available: {available}"
                )
            values = keypoints[ref.part]
            points = values[:, :, :2].copy()
            points[~(values[:, :, 2] >= KP_MIN_CONF)] = np.nan
            return points
        return np.stack(
            [(boxes[:, :, 0] + boxes[:, :, 2]) / 2,
             (boxes[:, :, 1] + boxes[:, :, 3]) / 2],
            axis=2,
        )

    def _boxes(self, ref: dsl.Ref) -> np.ndarray:
        if ref.part:
            raise ValueError("iou/box operations take a whole class/entity; remove 'part'")
        return self.svt.boxes_for(ref.entity)

    @staticmethod
    def _reduce(values: np.ndarray, operation: str) -> np.ndarray:
        flat = values.reshape(values.shape[0], -1)
        result = np.full(values.shape[0], np.nan)
        valid = np.any(~np.isnan(flat), axis=1)
        if operation == "min":
            result[valid] = np.nanmin(flat[valid], axis=1)
        else:
            result[valid] = np.nanmax(flat[valid], axis=1)
        return result

    def _normalizer(self, a: dsl.Ref, b: dsl.Ref, shape: tuple[int, int, int]) -> np.ndarray:
        if self.svt.class_for(a.entity) == "person":
            boxes = self.svt.boxes_for(a.entity)
            return np.broadcast_to((boxes[:, :, 3] - boxes[:, :, 1])[:, :, None], shape)
        if self.svt.class_for(b.entity) == "person":
            boxes = self.svt.boxes_for(b.entity)
            return np.broadcast_to((boxes[:, :, 3] - boxes[:, :, 1])[:, None, :], shape)
        raise ValueError("normalize='person_height' needs a or b to be a person")

    @staticmethod
    def _point_to_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        px, py = points[:, :, None, 0], points[:, :, None, 1]
        bx1, by1 = boxes[:, None, :, 0], boxes[:, None, :, 1]
        bx2, by2 = boxes[:, None, :, 2], boxes[:, None, :, 3]
        dx = np.maximum.reduce([bx1 - px, np.zeros_like(bx1 + px), px - bx2])
        dy = np.maximum.reduce([by1 - py, np.zeros_like(by1 + py), py - by2])
        return np.hypot(dx, dy)

    @staticmethod
    def _box_gaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ax1, ay1 = a[:, :, None, 0], a[:, :, None, 1]
        ax2, ay2 = a[:, :, None, 2], a[:, :, None, 3]
        bx1, by1 = b[:, None, :, 0], b[:, None, :, 1]
        bx2, by2 = b[:, None, :, 2], b[:, None, :, 3]
        dx = np.maximum.reduce([bx1 - ax2, np.zeros_like(bx1 + ax1), ax1 - bx2])
        dy = np.maximum.reduce([by1 - ay2, np.zeros_like(by1 + ay1), ay1 - by2])
        return np.hypot(dx, dy)

    def signal(self, signal) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            if isinstance(signal, dsl.Distance):
                if signal.to_box_edge and not signal.b.part:
                    pair_values = (
                        self._point_to_boxes(self._points(signal.a), self._boxes(signal.b))
                        if signal.a.part
                        else self._box_gaps(self._boxes(signal.a), self._boxes(signal.b))
                    )
                else:
                    a = self._points(signal.a)
                    b = self._points(signal.b)
                    pair_values = np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=3)
                if signal.normalize == "person_height":
                    pair_values = pair_values / self._normalizer(
                        signal.a, signal.b, pair_values.shape
                    )
                return self._reduce(pair_values, "min")

            if isinstance(signal, dsl.IoU):
                a, b = self._boxes(signal.a), self._boxes(signal.b)
                ix = np.clip(
                    np.minimum(a[:, :, None, 2], b[:, None, :, 2])
                    - np.maximum(a[:, :, None, 0], b[:, None, :, 0]),
                    0, None,
                )
                iy = np.clip(
                    np.minimum(a[:, :, None, 3], b[:, None, :, 3])
                    - np.maximum(a[:, :, None, 1], b[:, None, :, 1]),
                    0, None,
                )
                intersection = ix * iy
                area_a = ((a[:, :, 2] - a[:, :, 0]) * (a[:, :, 3] - a[:, :, 1]))[:, :, None]
                area_b = ((b[:, :, 2] - b[:, :, 0]) * (b[:, :, 3] - b[:, :, 1]))[:, None, :]
                return self._reduce(intersection / (area_a + area_b - intersection), "max")

            if isinstance(signal, dsl.Speed):
                if self.svt.mode == "class":
                    raise ValueError(
                        "speed is unavailable in class mode because frame-local detections "
                        "have no identity; use --svt-mode tracked"
                    )
                points = self._points(signal.a)[:, 0, :]
                speed = np.full(len(points), np.nan)
                speed[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) * self.svt.fps
                speed = _smooth(speed, 3)
                if signal.unit == "person_heights_per_s":
                    if self.svt.class_for(signal.a.entity) != "person":
                        raise ValueError("unit='person_heights_per_s' needs a person")
                    boxes = self.svt.boxes_for(signal.a.entity)[:, 0, :]
                    speed = speed / (boxes[:, 3] - boxes[:, 1])
                return speed

            if isinstance(signal, dsl.InRegion):
                points = self._points(signal.a)
                x1, y1, x2, y2 = signal.region
                inside = (
                    (points[:, :, 0] >= x1 * self.svt.width)
                    & (points[:, :, 0] <= x2 * self.svt.width)
                    & (points[:, :, 1] >= y1 * self.svt.height)
                    & (points[:, :, 1] <= y2 * self.svt.height)
                )
                present = ~np.isnan(points[:, :, 0])
                result = np.full(self.svt.n_frames, np.nan)
                any_present = np.any(present, axis=1)
                result[any_present] = np.any(inside & present, axis=1)[any_present].astype(float)
                return result
        raise TypeError(f"unknown signal {type(signal).__name__}")

    def condition(self, condition) -> np.ndarray:
        if isinstance(condition, dsl.Compare):
            values = self.signal(condition.signal)
            with np.errstate(invalid="ignore"):
                return values < condition.value if condition.op == "lt" else values > condition.value
        if isinstance(condition, dsl.And):
            return np.logical_and.reduce([self.condition(item) for item in condition.args])
        if isinstance(condition, dsl.Or):
            return np.logical_or.reduce([self.condition(item) for item in condition.args])
        if isinstance(condition, dsl.Not):
            return ~self.condition(condition.arg)
        if isinstance(condition, dsl.Present):
            if condition.a.part:
                return np.any(~np.isnan(self._points(condition.a)[:, :, 0]), axis=1)
            return self.svt.entity(condition.a.entity).present()
        raise TypeError(f"unknown condition {type(condition).__name__}")

    def _window_mask(self, window) -> np.ndarray:
        mask = np.ones(self.svt.n_frames, dtype=bool)
        if window:
            if window[0] is not None:
                mask &= self.svt.times >= window[0]
            if window[1] is not None:
                mask &= self.svt.times <= window[1]
        return mask

    def run(self, query: dsl.QuerySVT | dict) -> Result:
        if isinstance(query, dict):
            query = dsl.parse_query(query)
        q = query.q
        entities = dsl.entities_in(q)
        for entity in entities:
            self.svt.entity(entity)
        window = self._window_mask(q.window_s)

        if isinstance(q, (dsl.When, dsl.Count, dsl.First)):
            intervals = runs(
                self.condition(q.condition) & window,
                merge_gap=int(round(q.merge_gap_s * self.svt.fps)),
                min_len=int(np.ceil(q.min_duration_s * self.svt.fps)),
            )
            if isinstance(q, dsl.First):
                intervals = intervals[:1]
            return Result(q.query, intervals=intervals, entities=entities, fps=self.svt.fps)

        values = np.where(window, self.signal(q.signal), np.nan)
        if np.all(np.isnan(values)):
            return Result(
                q.query, entities=entities, fps=self.svt.fps,
                note="signal undefined everywhere (class/entity or part never visible in window)",
            )
        frame = int(np.nanargmin(values) if isinstance(q, dsl.ArgMin) else np.nanargmax(values))
        return Result(q.query, frame=frame, value=float(values[frame]),
                      entities=entities, fps=self.svt.fps)

    def relate(self, source: dict, target, *, top_k: int = 5, max_at: int = 3,
               min_gap_s: float = 0.5, min_match: float = 0.0) -> Result:
        """Rank target classes against a source using automatic point/box geometry."""

        if self.svt.mode != "class":
            raise ValueError("relate requires trackerless class mode")
        source_entity = source.get("entity") if isinstance(source, dict) else None
        source_part = source.get("part") if isinstance(source, dict) else None
        if not source_entity:
            raise ValueError("source.entity is required")
        self.svt.entity(source_entity)

        target_entity = target.get("entity") if isinstance(target, dict) else target
        target_part = target.get("part") if isinstance(target, dict) else None
        if not isinstance(target_entity, str) or not target_entity:
            raise ValueError("target must be a pattern string or {entity, part}")
        try:
            target_re = re.compile(target_entity)
        except Exception as e:
            raise ValueError(f"invalid target pattern '{target_entity}': {e}") from e

        source_points = self._pattern_points(source_entity, source_part) if source_part else None
        source_boxes = None if source_part else self.svt.boxes_for(source_entity)
        candidates = []
        for name in sorted(self.svt.classes):
            if name == source_entity or target_re.fullmatch(name) is None:
                continue
            try:
                target_points = self._pattern_points(name, target_part) if target_part else None
            except ValueError:
                continue
            target_boxes = None if target_part else self.svt.boxes_for(name)
            if source_points is not None and target_points is not None:
                values = self._reduce(np.linalg.norm(
                    source_points[:, :, None, :] - target_points[:, None, :, :], axis=3), "min")
                metric = "distance"
            elif source_points is not None:
                centers = self._box_centers(target_boxes)
                values = self._reduce(np.linalg.norm(
                    source_points[:, :, None, :] - centers[:, None, :, :], axis=3), "min")
                metric = "distance"
            elif target_points is not None:
                centers = self._box_centers(source_boxes)
                values = self._reduce(np.linalg.norm(
                    centers[:, :, None, :] - target_points[:, None, :, :], axis=3), "min")
                metric = "distance"
            else:
                values = self.signal(dsl.IoU(
                    op="iou", a=dsl.Ref(entity=source_entity), b=dsl.Ref(entity=name)))
                metric = "iou"

            scores = values if metric == "iou" else 1.0 / (1.0 + values)
            threshold = scores > 0 if metric == "iou" and min_match == 0 else scores >= min_match
            valid = np.flatnonzero(~np.isnan(scores) & threshold)
            if not valid.size:
                continue
            order = valid[np.argsort(scores[valid])[::-1]]
            selected: list[int] = []
            gap = max(1, int(round(min_gap_s * self.svt.fps)))
            for frame in order:
                if all(abs(int(frame) - other) >= gap for other in selected):
                    selected.append(int(frame))
                if len(selected) >= max_at:
                    break
            points = [{"frame": frame, "score": float(scores[frame])} for frame in selected]
            candidates.append({"class": name, "metric": metric, "_points": points,
                               "_available": int(valid.size)})

        candidates.sort(key=lambda item: item["_points"][0]["score"], reverse=True)
        chosen = candidates[:top_k]
        more = len(candidates) > len(chosen) or any(
            item["_available"] > len(item["_points"]) for item in chosen
        )
        public = []
        for item in chosen:
            public.append({
                "class": item["class"],
                "at": [[round(point["frame"] / self.svt.fps, 2), round(point["score"], 3)]
                       for point in item["_points"]],
                "_points": item["_points"],
            })
        entities = {source_entity, *(item["class"] for item in chosen)}
        return Result("relate", entities=entities, fps=self.svt.fps,
                      matches=public, note="truncated" if more else None)

    def _pattern_points(self, entity: str, pattern: str | None) -> np.ndarray:
        if not pattern:
            raise ValueError("part pattern is required")
        try:
            part_re = re.compile(pattern)
        except Exception as e:
            raise ValueError(f"invalid part pattern '{pattern}': {e}") from e
        keypoints = self.svt.keypoints_for(entity)
        matched = [values for name, values in keypoints.items() if part_re.fullmatch(name)]
        if not matched:
            raise ValueError(f"'{entity}' has no parts matching '{pattern}'")
        values = np.concatenate(matched, axis=1)
        points = values[:, :, :2].copy()
        points[~(values[:, :, 2] >= KP_MIN_CONF)] = np.nan
        return points

    @staticmethod
    def _box_centers(boxes: np.ndarray) -> np.ndarray:
        return np.stack(((boxes[:, :, 0] + boxes[:, :, 2]) / 2,
                         (boxes[:, :, 1] + boxes[:, :, 3]) / 2), axis=2)


def runs(mask: np.ndarray, merge_gap: int = 0, min_len: int = 1) -> list[tuple[int, int]]:
    """Inclusive frame ranges where mask is true, optionally merging short gaps."""

    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[breaks + 1]]
    ends = np.r_[indices[breaks], indices[-1]]
    merged: list[list[int]] = []
    for start, end in zip(starts, ends):
        if merged and start - merged[-1][1] - 1 < max(merge_gap, 1):
            merged[-1][1] = int(end)
        else:
            merged.append([int(start), int(end)])
    return [
        (start, end) for start, end in merged
        if end - start + 1 >= max(min_len, 1)
    ]


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values
    result = np.full_like(values, np.nan)
    half = width // 2
    for index in range(len(values)):
        window = values[max(0, index - half): index + half + 1]
        if np.any(~np.isnan(window)):
            result[index] = np.nanmean(window)
    return result
