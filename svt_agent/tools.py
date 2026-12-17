"""The Python functions the planner can call, their OpenAI tool specs, and dispatch.

Every failure (bad JSON, schema error, unknown entity, unknown tool) is returned to
the model as {"error": ...} so it can retry, and is recorded in the cost log as a
malformed or failed call.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

from . import dsl
from .executor import Executor, Result
from .frames import Crop, FrameSource, crop_clip, frames_at_times
from .llm import CostLog
from .prompts import VIDEO_INSPECTOR_SYSTEM, VERIFIER_SYSTEM
from .svt import SVT


class ToolBox:
    def __init__(self, svt: SVT | None, cost: CostLog, frames: FrameSource | None = None,
                 verifier=None, frames_per_clip: int = 4, crop_side: int = 448,
                 enable_verify: bool = True, enable_crops: bool = True,
                 max_images_sent: int | None = 15, adaptive_sampling: bool = True):
        self.adaptive_sampling = adaptive_sampling
        self.svt = svt
        self.ex = Executor(svt) if svt is not None else None
        self.cost = cost
        self.frames = frames
        self.verifier = verifier
        self.frames_per_clip = frames_per_clip
        self.crop_side = crop_side
        self.enable_crops = enable_crops
        self.enable_video = enable_verify and verifier is not None and frames is not None
        self.enable_verify = self.enable_video and svt is not None
        self.max_images_sent = max_images_sent
        self.visual_images_sent = 0
        self.results: dict[str, Result] = {}
        self.queries: list[dict] = []        # every query_svt call: args, ok, result
        self.verifications: list[dict] = []
        self._sampled: dict[str, set[int]] = {}
        self.video_inspections: list[dict] = []

    # ---------- specs ----------
    def specs(self) -> list[dict]:
        tools = []
        box_crop = {
            "type": "object",
            "properties": {
                "box": {"type": "array", "items": {"type": "number"},
                        "minItems": 4, "maxItems": 4},
                "normalized": {"type": "boolean"},
                "padding": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["box"],
        }
        crop_variants = [box_crop]
        if self.svt is not None:
            crop_variants.insert(0, {
                "type": "object",
                "properties": {
                    "entities": {"type": "array", "items": {"type": "string"},
                                 "minItems": 1},
                    "padding": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["entities"],
            })
        crop_schema = {"oneOf": crop_variants}
        if self.svt is not None:
            entity_description = (
                "List detector classes available in this trackerless video, including when "
                "visible, maximum instances per frame, and body parts."
                if self.svt.mode == "class" else
                "List tracked entities in this video: id, class, when visible, and body parts."
            )
            tools += [{"type": "function", "function": {
                "name": "list_entities",
                "description": entity_description,
                "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {
                "name": "query_svt",
                "description": "Run a compact geometry query. Entity references are strings "
                               "such as 'person' or 'person.right_wrist'.",
                "parameters": {"type": "object", "properties": {
                    "query": {"enum": ["when", "count", "first", "argmin", "argmax"]},
                    "condition": {"type": "object", "description": (
                        "For when/count/first. An object with an \"op\" key: present, "
                        "lt, gt, and, or, not; see the system prompt for each shape.")},
                    "signal": {"type": "object", "description": (
                        "For argmin/argmax. An object with an \"op\" key: distance, iou, "
                        "speed, in_region; see the system prompt for each shape.")},
                    "window": {"type": "array", "items": {"type": ["number", "null"]},
                               "minItems": 2, "maxItems": 2},
                    "min_duration": {"type": "number", "minimum": 0},
                    "merge_gap": {"type": "number", "minimum": 0}},
                    "required": ["query"]}}},
            ]
            if self.svt.mode == "class":
                tools.append({"type": "function", "function": {
                    "name": "relate",
                    "description": "Rank classes matching target by their geometric relation "
                                   "to source. Regex patterns are allowed. Higher match is better.",
                    "parameters": {"type": "object", "properties": {
                        "source": {"type": "object", "properties": {
                            "entity": {"type": "string"}, "part": {"type": "string"}},
                            "required": ["entity"]},
                        "target": {"oneOf": [
                            {"type": "string"},
                            {"type": "object", "properties": {
                                "entity": {"type": "string"}, "part": {"type": "string"}},
                             "required": ["entity"]}]},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                        "max_at": {"type": "integer", "minimum": 1, "maximum": 10},
                        "min_gap": {"type": "number", "minimum": 0},
                        "min_match": {"type": "number", "minimum": 0, "maximum": 1}},
                        "required": ["source", "target"]}}})
        if self.enable_video:
            tools.append({"type": "function", "function": {
                "name": "get_video_info",
                "description": "Return video duration, frame rate, frame count and size.",
                "parameters": {"type": "object", "properties": {}}}})
        if self.enable_video and self._remaining_images() != 0:
            frame_properties = {
                "at": {"type": "array", "items": {"type": "number"},
                       "minItems": 1, "maxItems": 8},
                "ask": {"type": "string"},
            }
            interval_properties = {
                "range": {"type": "array", "items": {"type": "number"},
                          "minItems": 2, "maxItems": 2},
                "n": {"type": "integer", "minimum": 1, "maximum": 8},
                "refine": {"type": "boolean", "description":
                           "Fill the largest gaps between previous samples in this range "
                           "for the same crop. Use after a coarse scan."},
                "ask": {"type": "string"},
            }
            if not self.adaptive_sampling:
                del interval_properties["refine"]
            if self.enable_crops:
                frame_properties["crop"] = crop_schema
                interval_properties["crop"] = crop_schema
            tools += [
                {"type": "function", "function": {
                    "name": "inspect_frames",
                    "description": ("Visually inspect exact timestamps, optionally cropped by "
                                    "SVT entities or a normalized/pixel box."
                                    if self.enable_crops else
                                    "Visually inspect full frames at exact timestamps."),
                    "parameters": {"type": "object", "properties": frame_properties,
                        "required": ["at", "ask"]}}},
                {"type": "function", "function": {
                    "name": "inspect_interval", "description": (
                        "Inspect samples from a range, optionally cropped by SVT entities or a "
                        "normalized/pixel box." if self.enable_crops else
                        "Inspect full-frame samples from a time range."
                    ),
                    "parameters": {"type": "object", "properties": interval_properties,
                        "required": ["range", "ask"]}}},
            ]
        if self.enable_verify and self._remaining_images() != 0:
            tools.append({"type": "function", "function": {
                "name": "verify",
                "description": "Check a query result's candidate clips visually using "
                               + ("referenced-entity crops" if self.enable_crops else "full frames")
                               + " and ask an image model a yes/no question per clip.",
                "parameters": {"type": "object", "properties": {
                    "result": {"type": "string"}, "ask": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 8}},
                    "required": ["result", "ask"]}}})
        return tools

    # ---------- dispatch ----------
    def call(self, name: str, arguments: str) -> dict:
        if name in {"list_entities", "query_svt", "relate"}:
            self.cost.svt_calls += 1
        try:
            args = json.loads(arguments) if arguments.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as e:
            return self._fail("bad_json", name, arguments, f"arguments are not valid JSON: {e}")
        fn = {
            "list_entities": self.list_entities if self.svt is not None else None,
            "query_svt": self.query_svt if self.svt is not None else None,
            "relate": self.relate if self.svt is not None and self.svt.mode == "class" else None,
            "get_video_info": self.get_video_info if self.enable_video else None,
            "inspect_frames": self.inspect_frames if self.enable_video else None,
            "inspect_interval": self.inspect_interval if self.enable_video else None,
            "verify": self.verify if self.enable_verify else None,
        }.get(name)
        if fn is None:
            return self._fail("unknown_tool", name, arguments, f"no tool named '{name}'")
        if name in ("query_svt", "relate"):
            return fn(args)
        try:
            return fn(**args)
        except TypeError as e:
            return self._fail("bad_args", name, arguments, f"bad arguments for {name}: {e}")

    def _fail(self, kind: str, name: str, arguments, msg: str) -> dict:
        self.cost.tool_errors.append({"kind": kind, "tool": name,
                                      "arguments": arguments if isinstance(arguments, str)
                                      else json.dumps(arguments), "error": msg})
        return {"error": msg}

    # ---------- tools ----------
    def list_entities(self, **_) -> dict:
        assert self.svt is not None
        entities = []
        for item in self.svt.list_entities():
            compact = {"class": item["class"]}
            if self.svt.mode == "tracked":
                compact["id"] = item["entity"]
            if item.get("parts"):
                compact["parts"] = item["parts"]
            entities.append(compact)
        return {"entities": entities}

    def query_svt(self, args: dict) -> dict:
        assert self.ex is not None
        rec = {"args": args, "ok": False}
        self.queries.append(rec)
        try:
            q = dsl.parse_compact_query(args)
        except (ValueError, TypeError) as e:
            rec["error"] = "schema"
            return self._fail("schema", "query_svt", args, f"invalid query: {e}")
        try:
            res = self.ex.run(q)
        except (KeyError, ValueError, TypeError) as e:
            rec["error"] = "execution"
            return self._fail("execution", "query_svt", args, str(e).strip("'\""))
        rid = f"r{len(self.results) + 1}"
        self.results[rid] = res
        rec.update(ok=True, result_id=rid, parsed=q.model_dump(mode="json"))
        return _with_empty_note({"id": rid, **res.to_compact_json()})

    def relate(self, args: dict) -> dict:
        assert self.ex is not None
        rec = {"tool": "relate", "args": args, "ok": False}
        self.queries.append(rec)
        try:
            res = self.ex.relate(
                args.get("source"), args.get("target"),
                top_k=int(args.get("top_k", 5)), max_at=int(args.get("max_at", 3)),
                min_gap_s=float(args.get("min_gap", 0.5)),
                min_match=float(args.get("min_match", 0.0)),
            )
        except (KeyError, ValueError, TypeError) as e:
            rec["error"] = "execution"
            return self._fail("execution", "relate", args, str(e).strip("'\""))
        rid = f"r{len(self.results) + 1}"
        self.results[rid] = res
        rec.update(ok=True, result_id=rid, parsed=args)
        return _with_empty_note({"id": rid, **res.to_compact_json()})

    def verify(self, result: str, ask: str, limit: int = 3, **_) -> dict:
        assert self.svt is not None and self.frames is not None
        res = self.results.get(result)
        if res is None:
            return self._fail("execution", "verify", {"result": result},
                              f"unknown result '{result}'. Known: {sorted(self.results)}")
        clips = res.candidate_intervals()[:limit]
        if not clips:
            return {"more": False, "verdicts": []}
        if self._remaining_images() == 0:
            return self._budget_exhausted()
        verdicts = []
        for a, b in clips:
            remaining = self._remaining_images()
            if remaining == 0:
                break
            if self.enable_crops:
                crops = crop_clip(self.svt, self.frames, (a, b), res.entities,
                                  k=self.frames_per_clip, max_side=self.crop_side)
            else:
                picks = np.unique(np.linspace(
                    a, b, num=min(self.frames_per_clip, b - a + 1)
                ).round().astype(int))
                crops = frames_at_times(
                    self.frames, [float(frame) / self.svt.fps for frame in picks]
                )
                crops = self._resize_samples(crops)
            if remaining is not None:
                crops = crops[:remaining]
            content = [{"type": "text",
                        "text": f"Frames at t = {', '.join(str(c.time_s) for c in crops)} s."}]
            content += [{"type": "image_url", "image_url": {"url": c.data_uri()}} for c in crops]
            content.append({"type": "text", "text": f"Question: {ask}"})
            msgs = [{"role": "system", "content": VERIFIER_SYSTEM},
                    {"role": "user", "content": content}]
            reply = self.verifier.chat(msgs)
            self._add_visual_cost("verifier", reply, crops)
            v = _parse_verdict(reply.content or "")
            verdicts.append({"at": [round(a / self.svt.fps, 2),
                                      round((b + 1) / self.svt.fps, 2)],
                             "answer": v["verdict"], "confidence": v.get("confidence")})
        out = {
            "more": len(res.candidate_intervals()) > len(verdicts),
            "verdicts": verdicts,
            "image_budget": self._image_budget(),
        }
        self.verifications.append({"result": result, "ask": ask, **out})
        return out

    def get_video_info(self, **_) -> dict:
        assert self.frames is not None
        info = self.frames.info()
        # Round down: a duration rounded up is a time the video does not have, and a model
        # that asks for exactly that end time would otherwise be refused.
        return {"duration": _floor3(info.duration_s), "last_frame_s": _floor3(_last_time(info)),
                "fps": round(info.fps, 3), "size": [info.width, info.height]}

    # The visual tools adjust recoverable arguments (a time just past the end, too many
    # frames) instead of refusing them, and say so in the result: a refusal costs the
    # planner a step, and small models tend to repeat the same call.
    def inspect_frames(self, at: list[float], ask: str,
                       crop: dict | None = None, **_) -> dict:
        assert self.frames is not None
        if not isinstance(at, list) or not at:
            return self._fail("bad_args", "inspect_frames", {"at": at},
                              "at must be a list of 1 to 8 timestamps in seconds")
        try:
            times = [float(t) for t in at]
        except (TypeError, ValueError):
            return self._fail("bad_args", "inspect_frames", {"at": at},
                              "at must be a list of 1 to 8 timestamps in seconds")
        notes = []
        if len(times) > 8:
            times, notes = times[:8], ["only the first 8 timestamps were used"]
        last = _last_time(self.frames.info())
        far = [t for t in times if not -CLAMP_S <= t <= last + CLAMP_S]
        if far:  # well outside the video: a real mistake (e.g. frames for seconds), not rounding
            return self._fail("bad_args", "inspect_frames", {"at": at},
                              f"timestamp {far[0]} outside video duration 0..{_floor3(last)} "
                              "seconds")
        clamped = [min(max(t, 0.0), last) for t in times]
        if clamped != times:
            notes.append(f"timestamps were clamped to the video, 0..{_floor3(last)} s")
        remaining = self._remaining_images()
        if remaining == 0:
            return self._budget_exhausted()
        requested = len(clamped)
        if remaining is not None:
            clamped = clamped[:remaining]
        try:
            crops = frames_at_times(self.frames, clamped)
            crops = self._apply_crop(crops, crop)
        except (TypeError, ValueError, IndexError) as e:
            return self._fail("execution", "inspect_frames", {"at": at}, str(e))
        return self._noted(self._inspect(
            crops, ask, "inspect_frames", crop_spec=crop,
            truncated=requested > len(clamped),
        ), notes)

    def inspect_interval(self, range: list[float], ask: str, n: int = 6,
                         crop: dict | None = None, refine: bool = False, **_) -> dict:  # noqa: A002
        assert self.frames is not None
        info = self.frames.info()
        last = _last_time(info)
        usage = f"range must be [start, end] in seconds within the video, 0..{_floor3(last)}"
        try:
            start_s, end_s = (float(value) for value in range)
            n = int(n)
        except (TypeError, ValueError):
            return self._fail("bad_args", "inspect_interval", {"range": range, "n": n}, usage)
        notes = []
        clamped = (max(start_s, 0.0), min(end_s, last))
        if clamped != (start_s, end_s):
            notes.append(f"range was clamped to the video, 0..{_floor3(last)} s")
        start_s, end_s = clamped
        if not start_s < end_s:
            return self._fail("bad_args", "inspect_interval",
                              {"start_s": start_s, "end_s": end_s},
                              usage + ", with start < end; use inspect_frames for one time")
        if not 1 <= n <= 8:
            n = min(max(n, 1), 8)
            notes.append(f"n was set to {n}; it must be 1 to 8")
        remaining = self._remaining_images()
        if remaining == 0:
            return self._budget_exhausted()
        requested = n
        if remaining is not None:
            n = min(n, remaining)
        if not isinstance(refine, bool):
            return self._fail("bad_args", "inspect_interval", {"refine": refine},
                              "refine must be a boolean")
        first, last_frame = round(start_s * info.fps), round(end_s * info.fps)
        seen = self._sampled.get(json.dumps(crop, sort_keys=True), set())
        if not self.adaptive_sampling:
            timestamps = np.linspace(start_s, end_s, n).tolist()
        elif refine and any(first <= f <= last_frame for f in seen):
            indices = _fill_gaps(first, last_frame, seen, n)
            if not indices:
                return {"sampled_at": [], "image_budget": self._image_budget(),
                        "note": "All frames in this range were already sampled for this view."}
            timestamps = [f / info.fps for f in indices]
        else:
            count = min(n, last_frame - first + 1)
            timestamps = ([round(f) / info.fps for f in np.linspace(first, last_frame, count)]
                          if count > 1
                          else [(start_s + end_s) / 2])
        try:
            crops = frames_at_times(self.frames, timestamps)
            crops = self._apply_crop(crops, crop)
        except (TypeError, ValueError, IndexError) as e:
            return self._fail("execution", "inspect_interval", {"start_s": start_s,
                              "end_s": end_s}, str(e))
        return self._noted(self._inspect(crops, ask, "inspect_interval",
                                         interval_s=[round(start_s, 3), round(end_s, 3)],
                                         crop_spec=crop,
                                         truncated=requested > n), notes)

    @staticmethod
    def _noted(out: dict, notes: list[str]) -> dict:
        if notes:
            out["note"] = "; ".join(notes)
        return out

    def _apply_crop(self, samples: list[Crop], spec: dict | None) -> list[Crop]:
        if spec is None:
            return samples
        if not self.enable_crops:
            raise ValueError("cropping is disabled for this run")
        if not isinstance(spec, dict):
            raise ValueError("crop must be an object")
        has_entities, has_box = "entities" in spec, "box" in spec
        if has_entities == has_box:
            raise ValueError("crop needs exactly one of entities or box")
        default_padding = 0.2 if has_entities else 0.0
        padding = float(spec.get("padding", default_padding))
        if not 0 <= padding <= 1:
            raise ValueError("crop padding must be between 0 and 1")

        entity_boxes: dict[str, np.ndarray] = {}
        if has_entities:
            if self.svt is None:
                raise ValueError("entity crops require an SVT")
            entities = spec["entities"]
            if not isinstance(entities, list) or not entities or not all(
                    isinstance(entity, str) and entity for entity in entities):
                raise ValueError("crop entities must be a non-empty string list")
            entity_boxes = {entity: self.svt.boxes_for(entity) for entity in entities}
        else:
            coordinates = spec["box"]
            if not isinstance(coordinates, list) or len(coordinates) != 4:
                raise ValueError("crop box must be [x1,y1,x2,y2]")
            try:
                explicit_box = [float(value) for value in coordinates]
            except (TypeError, ValueError) as error:
                raise ValueError("crop box values must be numbers") from error
            if not all(np.isfinite(explicit_box)):
                raise ValueError("crop box values must be finite")
            normalized = spec.get("normalized", True)
            if not isinstance(normalized, bool):
                raise ValueError("crop normalized must be true or false")

        prepared = []
        for sample in samples:
            width, height = sample.image.size
            boxes = []
            if has_entities:
                assert self.svt is not None
                frame = min(sample.frame, self.svt.n_frames - 1)
                for values in entity_boxes.values():
                    at_frame = values[frame]
                    boxes.extend(at_frame[~np.isnan(at_frame[:, 0])].tolist())
                if boxes:
                    values = np.asarray(boxes, dtype=float)
                    box = [values[:, 0].min(), values[:, 1].min(),
                           values[:, 2].max(), values[:, 3].max()]
                else:
                    box = [0.0, 0.0, float(width), float(height)]
            else:
                box = list(explicit_box)
                if normalized:
                    if not all(0 <= value <= 1 for value in box):
                        raise ValueError("normalized crop coordinates must be between 0 and 1")
                    box = [box[0] * width, box[1] * height,
                           box[2] * width, box[3] * height]
            pixel_box = self._padded_box(box, width, height, padding)
            full_box = (0, 0, width, height)
            prepared.append(Crop(
                sample.frame,
                sample.time_s,
                sample.image.crop(pixel_box),
                source_box=pixel_box,
                cropped=pixel_box != full_box,
            ))
        return prepared

    @staticmethod
    def _padded_box(box: list[float], width: int, height: int,
                    padding: float) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
            raise ValueError(
                f"crop must satisfy 0 <= x1 < x2 <= {width} and 0 <= y1 < y2 <= {height}"
            )
        pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
        return (
            max(0, int(np.floor(x1 - pad_x))),
            max(0, int(np.floor(y1 - pad_y))),
            min(width, int(np.ceil(x2 + pad_x))),
            min(height, int(np.ceil(y2 + pad_y))),
        )

    def _add_visual_cost(self, role: str, reply, crops: list[Crop]) -> None:
        self.cost.add(
            role,
            getattr(self.verifier, "model", "?"),
            reply,
            n_images=len(crops),
            full_frame_images=sum(not crop.cropped for crop in crops),
            cropped_images=sum(crop.cropped for crop in crops),
            image_pixels_sent=sum(crop.image.width * crop.image.height for crop in crops),
        )
        self.visual_images_sent += len(crops)

    def _remaining_images(self) -> int | None:
        if self.max_images_sent is None:
            return None
        return max(0, self.max_images_sent - self.visual_images_sent)

    def _image_budget(self) -> dict:
        return {
            "used": self.visual_images_sent,
            "remaining": self._remaining_images(),
            "limit": self.max_images_sent,
            "exhausted": self._remaining_images() == 0,
        }

    def _budget_exhausted(self) -> dict:
        return {
            "error": (
                "image budget exhausted; visual inspection is unavailable. "
                "Continue reasoning or use SVT tools, then submit the best answer."
            ),
            "image_budget": self._image_budget(),
        }

    def _inspect(self, crops: list[Crop], instruction: str, tool: str,
                 interval_s: list[float] | None = None,
                 crop_spec: dict | None = None, truncated: bool = False) -> dict:
        assert self.verifier is not None
        prepared = self._resize_samples(crops)
        times = [c.time_s for c in prepared]
        content = [{"type": "text", "text": f"Frames at t = {', '.join(map(str, times))} s."}]
        content += [{"type": "image_url", "image_url": {"url": c.data_uri()}}
                    for c in prepared]
        content.append({"type": "text", "text": f"Instruction: {instruction}"})
        msgs = [{"role": "system", "content": VIDEO_INSPECTOR_SYSTEM},
                {"role": "user", "content": content}]
        reply = self.verifier.chat(msgs)
        self._add_visual_cost("inspector", reply, prepared)
        parsed = _parse_observation(reply.content or "")
        out = {"answer": parsed["observation"], "at": parsed["relevant_times_s"],
               "confidence": parsed["confidence"],
               "image_budget": self._image_budget()}
        if truncated:
            out["truncated_to_budget"] = True
        self._sampled.setdefault(json.dumps(crop_spec, sort_keys=True), set()).update(
            c.frame for c in prepared)
        if self.adaptive_sampling:
            out["sampled_at"] = times
        if crop_spec is not None:
            info = self.frames.info()
            out["crops"] = []
            for crop in prepared:
                box = crop.source_box or (0, 0, info.width, info.height)
                area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
                out["crops"].append({
                    "at": crop.time_s,
                    "box": list(box),
                    "ratio": round(area / (info.width * info.height), 4),
                })
        self.video_inspections.append({"tool": tool, "ask": instruction,
                                       "range": interval_s, "sampled_at": times, **out})
        return out

    def _resize_samples(self, crops: list[Crop]) -> list[Crop]:
        prepared = []
        for crop in crops:
            img = crop.image
            scale = self.crop_side / max(img.size)
            if scale < 1:
                img = img.resize((max(1, int(img.width * scale)),
                                  max(1, int(img.height * scale))))
            prepared.append(Crop(crop.frame, crop.time_s, img,
                                 source_box=crop.source_box, cropped=crop.cropped))
        return prepared


CLAMP_S = 1.0  # timestamps up to this far outside the video are moved inside it

EMPTY_NOTE = ("nothing matched. The detector may have missed the object, or the condition may "
              "be too strict. Rather than more similar queries, inspect frames to look directly.")


def is_empty_result(out: dict) -> bool:
    """True for an SVT result that found nothing: no times, no matches, or a zero count."""

    if "matches" in out:
        return not out["matches"]
    return out.get("at") in (None, []) or out.get("count") == 0


def _with_empty_note(out: dict) -> dict:
    if is_empty_result(out):
        out["note"] = EMPTY_NOTE
    return out


def _fill_gaps(first: int, last: int, seen: set[int], n: int) -> list[int]:
    """Bisect the longest unseen frame runs, returning samples in video order."""
    bounds = [first - 1, *sorted(f for f in seen if first <= f <= last), last + 1]
    chosen = []
    for _ in range(n):
        i = max(range(len(bounds) - 1), key=lambda j: bounds[j + 1] - bounds[j])
        left, right = bounds[i:i + 2]
        if right - left <= 1:
            break
        mid = (left + right) // 2
        bounds.insert(i + 1, mid)
        chosen.append(mid)
    return sorted(chosen)


def _last_time(info) -> float:
    return (info.n_frames - 1) / info.fps


def _floor3(value: float) -> float:
    return math.floor(value * 1000) / 1000


def _parse_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "unclear")).lower()
            return {"verdict": v if v in ("yes", "no", "unclear") else "unclear",
                    "confidence": d.get("confidence")}
        except json.JSONDecodeError:
            pass
    low = text.lower()
    v = "yes" if re.search(r"\byes\b", low) else "no" if re.search(r"\bno\b", low) else "unclear"
    return {"verdict": v, "confidence": None}


def _parse_observation(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return {
                "observation": str(data.get("observation", ""))[:1000],
                "relevant_times_s": data.get("relevant_times_s", []),
                "confidence": data.get("confidence"),
            }
        except json.JSONDecodeError:
            pass
    return {"observation": text.strip()[:1000], "relevant_times_s": [], "confidence": None}
