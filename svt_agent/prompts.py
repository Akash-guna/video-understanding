"""Compact prompts for the planner and vision helpers."""
from __future__ import annotations


CLASS_SVT = '''\
An optional trackerless SVT contains per-frame object boxes grouped by class and person
keypoints. No identity persists across frames.

Use list_entities to see exact classes and parts.
Use relate for one-to-many retrieval. Example:
  {"source":{"entity":"person","part":".*_wrist"},"target":".*"}
It returns classes with "at" pairs [time_s, match], sorted by match descending. Higher is
always better. "more":true means results were clipped. Objects matching the source class are
excluded automatically. Inspect only the best separate times; never turn disjoint times into
one earliest-to-latest interval.

Use query_svt for a known class or geometry query. References are compact strings such as
"person", "person.right_wrist", or a tracked id in tracked mode.
Signals:
  {"op":"distance","a":"person.right_wrist","b":"bag"}
  {"op":"iou","a":"person","b":"chair"}
  {"op":"in_region","a":"person","region":[0,0,0.5,1]}
Conditions:
  {"op":"present","entity":"clothes"}
  {"op":"lt"|"gt","signal":SIGNAL,"value":NUMBER}
  {"op":"and"|"or","args":[COND,COND]}  {"op":"not","arg":COND}
Queries:
  {"query":"when"|"count"|"first","condition":COND}
  {"query":"argmin"|"argmax","signal":SIGNAL}
Optional overrides: "window", "min_duration", "merge_gap".
'''

TRACKED_SVT = '''\
An optional tracked SVT contains per-frame boxes and person keypoints. Use list_entities for
exact ids. Use query_svt with compact references such as "person_1.right_wrist" and "door_1".
Signals are distance, iou, speed, and in_region. Conditions are present, lt, gt, and, or, not.
Queries are when, count, first, argmin, and argmax. Use the tool schema for fields.
'''

VIDEO = '''\
You may inspect the video. get_video_info returns duration, fps and size.
inspect_frames takes {"at":[times],"ask":"..."}.
inspect_interval takes {"range":[start,end],"n":6,"ask":"..."}.
Both accept an optional crop. Use {"entities":["person","bag"],"padding":0.2}
when SVT boxes exist, or {"box":[x1,y1,x2,y2],"normalized":true} in either mode.
Prefer a crop when the answer depends on a small region, hand, or object.
Use as few images as possible. Inspect the best SVT candidate times directly rather than a broad
range. Base visual claims only on returned observations.
'''

RULES = '''\
Answer the question with minimal tool calls.
- Use SVT only when it can reduce the frames or crop area that vision must inspect.
- For an unknown interacted object, call relate once instead of testing classes one by one.
- Geometry retrieves candidates; vision decides semantic actions, identity and appearance.
- verify takes {"result":"r1","ask":"yes/no question","limit":3} when a geometry result
  needs visual confirmation.
- Finish with a short plain-text answer and no tool call.
'''

VIDEO_ONLY = '''\
Use get_video_info, then inspect the fewest frames needed. Start broad only when the question
provides no temporal clue; narrow after each observation. Finish with a short plain-text answer.
'''

FEWSHOT = '''\
Examples:
Q: Which object does the person pick up?
relate: {"source":{"entity":"person","part":".*_wrist"},"target":".*"}
Then inspect_frames at the highest matching separate times.

Q: What color are the clothes?
query_svt: {"query":"when","condition":{"op":"present","entity":"clothes"}}
Then inspect a few returned times, not their full envelope.
'''


def planner_system(variant: str = "fewshot", verify: bool = True,
                   has_svt: bool = True, has_video: bool = False,
                   svt_mode: str = "tracked") -> str:
    if not has_svt and not has_video:
        raise ValueError("planner needs at least one of SVT or video tools")
    parts = []
    if has_svt:
        parts.append(CLASS_SVT if svt_mode == "class" else TRACKED_SVT)
    if has_video:
        parts.append(VIDEO)
    parts.append(RULES if has_svt else VIDEO_ONLY)
    if variant == "fewshot" and has_svt and svt_mode == "class":
        parts.append(FEWSHOT)
    elif variant not in ("zero", "fewshot"):
        raise ValueError(f"unknown prompt variant '{variant}'")
    return "\n\n".join(parts).strip()


VERIFIER_SYSTEM = '''\
Judge a yes/no question from the supplied cropped video frames. Reply with JSON only:
{"verdict":"yes"|"no"|"unclear","confidence":0.0}'''

VIDEO_INSPECTOR_SYSTEM = '''\
Answer the instruction using only the timestamped frames. Mention ambiguity when evidence may
fall between samples. Reply with JSON only:
{"observation":"concise answer","relevant_times_s":[0.0],"confidence":0.0}'''
