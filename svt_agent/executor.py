"""Execute validated geometry queries against tracked or trackerless SVTs."""
from __future__ import annotations

from dataclasses import dataclass, field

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

    def candidate_intervals(self, pad_s: float = 0.5) -> list[tuple[int, int]]:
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
