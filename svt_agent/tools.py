"""The Python functions the planner can call, their OpenAI tool specs, and dispatch.

Every failure (bad JSON, schema error, unknown entity, unknown tool) is returned to
the model as {"error": ...} so it can retry, and is recorded in the cost log as a
malformed or failed call.
"""
from __future__ import annotations

import json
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
                 enable_verify: bool = True):
        self.svt = svt
        self.ex = Executor(svt) if svt is not None else None
        self.cost = cost
        self.frames = frames
        self.verifier = verifier
        self.frames_per_clip = frames_per_clip
        self.crop_side = crop_side
        self.enable_video = enable_verify and verifier is not None and frames is not None
        self.enable_verify = self.enable_video and svt is not None
        self.results: dict[str, Result] = {}
        self.queries: list[dict] = []        # every query_svt call: args, ok, result
        self.verifications: list[dict] = []
        self.video_inspections: list[dict] = []

    # ---------- specs ----------
    def specs(self) -> list[dict]:
        tools = []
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
                    "condition": {"type": "object"},
                    "signal": {"type": "object"},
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
            tools += [
                {"type": "function", "function": {
                    "name": "get_video_info",
                    "description": "Return video duration, frame rate, frame count and size.",
                    "parameters": {"type": "object", "properties": {}}}},
                {"type": "function", "function": {
                    "name": "inspect_frames",
                    "description": "Visually inspect exact timestamps.",
                    "parameters": {"type": "object", "properties": {
                        "at": {"type": "array", "items": {"type": "number"},
                               "minItems": 1, "maxItems": 8},
                        "ask": {"type": "string"}},
                        "required": ["at", "ask"]}}},
                {"type": "function", "function": {
                    "name": "inspect_interval", "description": "Inspect samples from a range.",
                    "parameters": {"type": "object", "properties": {
                        "range": {"type": "array", "items": {"type": "number"},
                                  "minItems": 2, "maxItems": 2},
                        "n": {"type": "integer", "minimum": 1, "maximum": 8},
                        "ask": {"type": "string"}},
                        "required": ["range", "ask"]}}},
            ]
        if self.enable_verify:
            tools.append({"type": "function", "function": {
                "name": "verify",
                "description": "Check a query result's candidate clips visually. Crops the "
                               "referenced entities and asks an image model a yes/no question "
                               "per clip.",
                "parameters": {"type": "object", "properties": {
                    "result": {"type": "string"}, "ask": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 8}},
                    "required": ["result", "ask"]}}})
        return tools

    # ---------- dispatch ----------
    def call(self, name: str, arguments: str) -> dict:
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
        return {"id": rid, **res.to_compact_json()}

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
        return {"id": rid, **res.to_compact_json()}

    def verify(self, result: str, ask: str, limit: int = 3, **_) -> dict:
        assert self.svt is not None and self.frames is not None
        res = self.results.get(result)
        if res is None:
            return self._fail("execution", "verify", {"result": result},
                              f"unknown result '{result}'. Known: {sorted(self.results)}")
        clips = res.candidate_intervals()[:limit]
        if not clips:
            return {"more": False, "verdicts": []}
        verdicts = []
        for a, b in clips:
            crops = crop_clip(self.svt, self.frames, (a, b), res.entities,
                              k=self.frames_per_clip, max_side=self.crop_side)
            content = [{"type": "text",
                        "text": f"Frames at t = {', '.join(str(c.time_s) for c in crops)} s."}]
            content += [{"type": "image_url", "image_url": {"url": c.data_uri()}} for c in crops]
            content.append({"type": "text", "text": f"Question: {ask}"})
            msgs = [{"role": "system", "content": VERIFIER_SYSTEM},
                    {"role": "user", "content": content}]
            reply = self.verifier.chat(msgs)
            self.cost.add("verifier", getattr(self.verifier, "model", "?"), reply, n_images=len(crops))
            v = _parse_verdict(reply.content or "")
            verdicts.append({"at": [round(a / self.svt.fps, 2),
                                      round((b + 1) / self.svt.fps, 2)],
                             "answer": v["verdict"], "confidence": v.get("confidence")})
        out = {"more": len(res.candidate_intervals()) > len(clips), "verdicts": verdicts}
        self.verifications.append({"result": result, "ask": ask, **out})
        return out

    def get_video_info(self, **_) -> dict:
        assert self.frames is not None
        info = self.frames.info()
        return {"duration": round(info.duration_s, 3), "fps": round(info.fps, 3),
                "size": [info.width, info.height]}

    def inspect_frames(self, at: list[float], ask: str, **_) -> dict:
        if not at or len(at) > 8:
            return self._fail("bad_args", "inspect_frames", {"at": at},
                              "at must contain 1 to 8 timestamps")
        try:
            crops = frames_at_times(self.frames, [float(t) for t in at])
        except (TypeError, ValueError, IndexError) as e:
            return self._fail("execution", "inspect_frames", {"at": at}, str(e))
        return self._inspect(crops, ask, "inspect_frames")

    def inspect_interval(self, range: list[float], ask: str, n: int = 6, **_) -> dict:  # noqa: A002
        assert self.frames is not None
        info = self.frames.info()
        if not isinstance(range, list) or len(range) != 2:
            return self._fail("bad_args", "inspect_interval", {"range": range},
                              "range must be [start, end]")
        start_s, end_s = map(float, range)
        if not 0 <= start_s < end_s <= info.duration_s:
            return self._fail(
                "bad_args", "inspect_interval", {"start_s": start_s, "end_s": end_s},
                f"interval must satisfy 0 <= start < end <= {info.duration_s:.3f}",
            )
        if not 1 <= n <= 8:
            return self._fail("bad_args", "inspect_interval", {"n": n},
                              "n must be between 1 and 8")
        last_time = (info.n_frames - 1) / info.fps
        timestamps = np.linspace(start_s, min(end_s, last_time), n).tolist()
        try:
            crops = frames_at_times(self.frames, timestamps)
        except (TypeError, ValueError, IndexError) as e:
            return self._fail("execution", "inspect_interval", {"start_s": start_s,
                              "end_s": end_s}, str(e))
        return self._inspect(crops, ask, "inspect_interval",
                             interval_s=[round(start_s, 3), round(end_s, 3)])

    def _inspect(self, crops: list[Crop], instruction: str, tool: str,
                 interval_s: list[float] | None = None) -> dict:
        assert self.verifier is not None
        prepared = []
        for crop in crops:
            img = crop.image
            scale = self.crop_side / max(img.size)
            if scale < 1:
                img = img.resize((max(1, int(img.width * scale)),
                                  max(1, int(img.height * scale))))
            prepared.append(Crop(crop.frame, crop.time_s, img))
        times = [c.time_s for c in prepared]
        content = [{"type": "text", "text": f"Frames at t = {', '.join(map(str, times))} s."}]
        content += [{"type": "image_url", "image_url": {"url": c.data_uri()}}
                    for c in prepared]
        content.append({"type": "text", "text": f"Instruction: {instruction}"})
        msgs = [{"role": "system", "content": VIDEO_INSPECTOR_SYSTEM},
                {"role": "user", "content": content}]
        reply = self.verifier.chat(msgs)
        self.cost.add("inspector", getattr(self.verifier, "model", "?"), reply,
                      n_images=len(prepared))
        parsed = _parse_observation(reply.content or "")
        out = {"answer": parsed["observation"], "at": parsed["relevant_times_s"],
               "confidence": parsed["confidence"]}
        self.video_inspections.append({"tool": tool, "ask": instruction,
                                       "sampled_at": times, "range": interval_s, **out})
        return out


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
