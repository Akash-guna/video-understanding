"""Execute DSL queries against an SVT with NumPy.

Every signal is a length-n_frames float array, NaN where it is undefined (an
entity or keypoint not visible). Comparisons treat NaN as False, so a missing
detection never counts as an event.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dsl
from .svt import SVT

KP_MIN_CONF = 0.3


@dataclass
class Result:
    kind: str
    intervals: list[tuple[int, int]] = field(default_factory=list)  # inclusive frame ranges
    frame: int | None = None
    value: float | None = None
    entities: set[str] = field(default_factory=set)
    fps: float = 1.0
    note: str | None = None

    @property
    def count(self) -> int:
        return len(self.intervals)

    def to_model_json(self, max_items: int = 20) -> dict:
        """Compact result the planner sees. Times in seconds."""
        s = lambda fr: round(fr / self.fps, 2)  # noqa: E731
        out: dict = {"kind": self.kind}
        if self.kind in ("when", "count", "first"):
            if self.kind == "count":
                out["count"] = self.count
            ivs = [{"start_s": s(a), "end_s": s(b + 1)} for a, b in self.intervals]
            out["intervals"] = ivs[:max_items]
            if len(ivs) > max_items:
                out["truncated"] = f"{len(ivs) - max_items} more not shown"
            if not ivs:
                out["intervals"] = []
                out["hint"] = ("no frames satisfy the condition; check the threshold, "
                               "the entity ids, and whether the parts are visible")
        else:
            out["time_s"] = None if self.frame is None else s(self.frame)
            out["value"] = None if self.value is None else round(self.value, 3)
        if self.note:
            out["note"] = self.note
        return out

    def candidate_intervals(self, pad_s: float = 0.5) -> list[tuple[int, int]]:
        """Frame ranges worth showing the verifier."""
        if self.intervals:
            return list(self.intervals)
        if self.frame is not None:
            pad = int(round(pad_s * self.fps))
            return [(max(0, self.frame - pad), self.frame + pad)]
        return []


class Executor:
    def __init__(self, svt: SVT):
        self.svt = svt

    # ---------- geometry helpers ----------
    def _point(self, ref: dsl.Ref) -> np.ndarray:
        t = self.svt.entity(ref.entity)
        if ref.part:
            if ref.part not in t.keypoints:
                avail = sorted(t.keypoints) or "none (no keypoints for this entity)"
                raise ValueError(f"'{ref.entity}' has no part '{ref.part}'. Available: {avail}")
            kp = t.keypoints[ref.part]
            xy = kp[:, :2].copy()
            xy[~(kp[:, 2] >= KP_MIN_CONF)] = np.nan
            return xy
        b = t.boxes
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)

    def _box(self, ref: dsl.Ref) -> np.ndarray:
        if ref.part:
            raise ValueError("iou/box operations take a whole entity; remove 'part'")
        return self.svt.entity(ref.entity).boxes

    def _person_height(self, *refs: dsl.Ref) -> np.ndarray | None:
        for r in refs:
            t = self.svt.entity(r.entity)
            if t.cls == "person":
                return t.boxes[:, 3] - t.boxes[:, 1]
        return None

    @staticmethod
    def _point_to_box(p: np.ndarray, b: np.ndarray) -> np.ndarray:
        dx = np.maximum.reduce([b[:, 0] - p[:, 0], np.zeros(len(p)), p[:, 0] - b[:, 2]])
        dy = np.maximum.reduce([b[:, 1] - p[:, 1], np.zeros(len(p)), p[:, 1] - b[:, 3]])
        return np.hypot(dx, dy)

    @staticmethod
    def _box_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dx = np.maximum.reduce([b[:, 0] - a[:, 2], np.zeros(len(a)), a[:, 0] - b[:, 2]])
        dy = np.maximum.reduce([b[:, 1] - a[:, 3], np.zeros(len(a)), a[:, 1] - b[:, 3]])
        return np.hypot(dx, dy)

    # ---------- signals ----------
    def signal(self, s) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            if isinstance(s, dsl.Distance):
                if s.to_box_edge and not s.b.part:
                    if s.a.part:
                        d = self._point_to_box(self._point(s.a), self._box(s.b))
                    else:
                        d = self._box_gap(self._box(s.a), self._box(s.b))
                else:
                    d = np.linalg.norm(self._point(s.a) - self._point(s.b), axis=1)
                if s.normalize == "person_height":
                    h = self._person_height(s.a, s.b)
                    if h is None:
                        raise ValueError("normalize='person_height' needs a or b to be a person")
                    d = d / h
                return d
            if isinstance(s, dsl.IoU):
                a, b = self._box(s.a), self._box(s.b)
                ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
                iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
                inter = ix * iy
                area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
                return inter / (area(a) + area(b) - inter)
            if isinstance(s, dsl.Speed):
                p = self._point(s.a)
                v = np.full(len(p), np.nan)
                v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * self.svt.fps
                v = _smooth(v, 3)
                if s.unit == "person_heights_per_s":
                    h = self._person_height(s.a)
                    if h is None:
                        raise ValueError("unit='person_heights_per_s' needs a person")
                    v = v / h
                return v
            if isinstance(s, dsl.InRegion):
                p = self._point(s.a)
                x1, y1, x2, y2 = s.region
                W, H = self.svt.width, self.svt.height
                inside = ((p[:, 0] >= x1 * W) & (p[:, 0] <= x2 * W)
                          & (p[:, 1] >= y1 * H) & (p[:, 1] <= y2 * H)).astype(float)
                inside[np.isnan(p[:, 0])] = np.nan
                return inside
        raise TypeError(f"unknown signal {type(s).__name__}")

    # ---------- conditions ----------
    def condition(self, c) -> np.ndarray:
        if isinstance(c, dsl.Compare):
            v = self.signal(c.signal)
            with np.errstate(invalid="ignore"):
                return (v < c.value) if c.op == "lt" else (v > c.value)
        if isinstance(c, dsl.And):
            return np.logical_and.reduce([self.condition(a) for a in c.args])
        if isinstance(c, dsl.Or):
            return np.logical_or.reduce([self.condition(a) for a in c.args])
        if isinstance(c, dsl.Not):
            return ~self.condition(c.arg)
        if isinstance(c, dsl.Present):
            if c.a.part:
                return ~np.isnan(self._point(c.a)[:, 0])
            return self.svt.entity(c.a.entity).present()
        raise TypeError(f"unknown condition {type(c).__name__}")

    def _window_mask(self, window) -> np.ndarray:
        m = np.ones(self.svt.n_frames, dtype=bool)
        if window:
            t = self.svt.times
            if window[0] is not None:
                m &= t >= window[0]
            if window[1] is not None:
                m &= t <= window[1]
        return m

    # ---------- queries ----------
    def run(self, query: dsl.QuerySVT | dict) -> Result:
        if isinstance(query, dict):
            query = dsl.parse_query(query)
        q = query.q
        ents = dsl.entities_in(q)
        for e in ents:  # fail early with a readable message
            self.svt.entity(e)
        fps = self.svt.fps
        win = self._window_mask(q.window_s)

        if isinstance(q, (dsl.When, dsl.Count, dsl.First)):
            mask = self.condition(q.condition) & win
            ivs = runs(mask, merge_gap=int(round(q.merge_gap_s * fps)),
                       min_len=int(np.ceil(q.min_duration_s * fps)))
            if isinstance(q, dsl.First):
                ivs = ivs[:1]
            return Result(q.query, intervals=ivs, entities=ents, fps=fps)

        sig = self.signal(q.signal)
        sig = np.where(win, sig, np.nan)
        if np.all(np.isnan(sig)):
            return Result(q.query, entities=ents, fps=fps,
                          note="signal undefined everywhere (entity or part never visible in window)")
        fr = int(np.nanargmin(sig) if isinstance(q, dsl.ArgMin) else np.nanargmax(sig))
        return Result(q.query, frame=fr, value=float(sig[fr]), entities=ents, fps=fps)


def runs(mask: np.ndarray, merge_gap: int = 0, min_len: int = 1) -> list[tuple[int, int]]:
    """Inclusive (start, end) frame ranges where mask is True, gaps < merge_gap merged."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    merged: list[list[int]] = []
    for a, b in zip(starts, ends):
        if merged and a - merged[-1][1] - 1 < max(merge_gap, 1):
            merged[-1][1] = int(b)
        else:
            merged.append([int(a), int(b)])
    return [(a, b) for a, b in merged if b - a + 1 >= max(min_len, 1)]


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    out = np.full_like(x, np.nan)
    half = k // 2
    for i in range(len(x)):
        w = x[max(0, i - half): i + half + 1]
        if np.any(~np.isnan(w)):
            out[i] = np.nanmean(w)
    return out
