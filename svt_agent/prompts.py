"""Prompts. Variants exist so the requirement-2 study can compare them.

  zero     : DSL reference + rules, no examples
  fewshot  : zero + worked examples (on entities NOT in the eval videos)
"""
from __future__ import annotations

import json

DSL_REFERENCE = """\
You answer questions about a video by querying its spatio-visual trace (SVT): per-frame
boxes for tracked entities (ids like "person_1", "door_1") and body keypoints for people
("right_wrist", "left_ankle", ...). Coordinates are pixels; times are seconds.

Query language (the JSON you pass to query_svt):

Signals (one number per frame):
  {"op":"distance","a":REF,"b":REF}          pixels. If b has no part, distance to b's box
                                             edge (0 = touching/inside). Add
                                             "normalize":"person_height" for scale-free values.
  {"op":"iou","a":REF,"b":REF}               box overlap 0..1 (whole entities only)
  {"op":"speed","a":REF}                     px/s of the box centre or keypoint
  {"op":"in_region","a":REF,"region":[x1,y1,x2,y2]}   1 if inside, region in 0..1 fractions
REF = {"entity":"person_1"} or {"entity":"person_1","part":"right_wrist"}

Conditions (true/false per frame):
  {"op":"lt"|"gt","signal":SIGNAL,"value":NUMBER}
  {"op":"and"|"or","args":[COND, COND, ...]}   {"op":"not","arg":COND}
  {"op":"present","a":REF}

Queries (top level):
  {"query":"when", "condition":COND}    all time intervals where COND holds
  {"query":"count","condition":COND}    number of such intervals (separate events)
  {"query":"first","condition":COND}    the first interval
  {"query":"argmin"|"argmax","signal":SIGNAL}   the moment the signal is smallest/largest
Optional on every query: "window_s":[start,end] (null = open end).
Optional on when/count/first: "min_duration_s" (drop short blips), "merge_gap_s" (default 0.3).

Useful thresholds: "touching" = distance from a keypoint to an object's box < 5 px;
"near" = box-to-box distance < ~40 px or < 0.2 person heights; "moving" = speed > ~20 px/s.
Geometry can be wrong (overlap in 2D is not contact in 3D), which is why candidates are
checked visually.
"""

CLASS_DSL_REFERENCE = """\
You answer questions about a video by querying its trackerless spatio-visual trace (SVT):
per-frame object boxes grouped by class and body keypoints for detected people. There is no
identity linking a detection in one frame to a detection in another frame.

Use exact class names returned by list_entities as REF.entity, for example
{"entity":"person"}, {"entity":"chair"}, or
{"entity":"person","part":"right_wrist"}.

Query language (the JSON you pass to query_svt):

Signals (one number per frame):
  {"op":"distance","a":REF,"b":REF}          minimum distance across every matching pair
  {"op":"iou","a":REF,"b":REF}               maximum overlap across every matching pair
  {"op":"in_region","a":REF,"region":[x1,y1,x2,y2]}   1 if any instance is inside

Conditions:
  {"op":"lt"|"gt","signal":SIGNAL,"value":NUMBER}
  {"op":"and"|"or","args":[COND, COND, ...]}   {"op":"not","arg":COND}
  {"op":"present","a":REF}                    true if any matching detection is present

Queries:
  {"query":"when", "condition":COND}           matching time intervals
  {"query":"count","condition":COND}           number of separated intervals
  {"query":"first","condition":COND}           first interval
  {"query":"argmin"|"argmax","signal":SIGNAL}  smallest/largest moment

Optional: "window_s":[start,end], "min_duration_s", and "merge_gap_s".
Coordinates and distance thresholds are pixels; times are seconds. Speed is unavailable because
frame-local detections have no persistent identity. Geometry retrieves candidates rather than
proving semantic actions, so inspect or verify candidate moments visually.
"""

VIDEO_REFERENCE = """\
You can inspect the source video directly. Use get_video_info to learn its duration and frame
rate. Use inspect_frames for exact timestamps and inspect_interval to sample a time range.
Visual tools return observations from a vision model; they do not return SVT geometry.

For an unfamiliar video, inspect a broad interval first, then narrow to the relevant moments.
Do not claim visual details from timestamps you have not inspected. Keep each request focused and
use no more frames than needed.
"""

RULES = """\
How to work:
1. Call list_entities first to learn the available selectors, classes and body parts.
2. Translate the question into one query_svt call. Answer only from query results.
3. If a result is empty or surprising, fix the query (entity, part, threshold) and retry.
4. {verify_rule}
5. Finish with a short answer in plain text, giving the times in seconds. Do not call a tool
   in your final message.
"""
VERIFY_ON = ("Before answering, call verify with the result_id of your final query and a "
             "yes/no question for the image checker, e.g. \"Is the person's hand touching the door?\". "
             "Use its verdicts: drop candidates it rejects.")
VERIFY_OFF = "Do not verify; answer from the query result."

VIDEO_ONLY_RULES = """\
How to work:
1. Call get_video_info first.
2. Inspect the video coarsely, then narrow to the relevant interval or timestamps.
3. Base the answer only on returned visual observations.
4. Finish with a short answer in plain text. Do not call a tool in your final message.
"""

HYBRID_RULES = """\
How to work:
1. Use list_entities and query_svt when geometry can efficiently retrieve candidate moments.
2. Use direct video inspection when the SVT is missing, ambiguous, surprising, or insufficient
   for the question. You may also inspect SVT-retrieved timestamps for visual detail.
3. Before relying on a final SVT candidate, call verify when appropriate. If SVT retrieval fails,
   broaden the query or search the video directly rather than declaring the answer unavailable.
4. Finish with a short answer in plain text, giving relevant times in seconds. Do not call a tool
   in your final message.
"""

FEWSHOT = [
    {"q": "How many times does the dog jump onto the sofa?",
     "a": {"query": "count", "min_duration_s": 0.3, "condition": {"op": "gt", "value": 0.3, "signal": {
         "op": "iou", "a": {"entity": "dog_1"}, "b": {"entity": "sofa_1"}}}}},
    {"q": "When does the woman's left hand get closest to the laptop?",
     "a": {"query": "argmin", "signal": {"op": "distance",
                                          "a": {"entity": "person_2", "part": "left_wrist"},
                                          "b": {"entity": "laptop_1"}}}},
    {"q": "When is the child running near the swing after the 10 second mark?",
     "a": {"query": "when", "window_s": [10, None], "condition": {"op": "and", "args": [
         {"op": "gt", "value": 80, "signal": {"op": "speed", "a": {"entity": "person_3"}}},
         {"op": "lt", "value": 0.2, "signal": {"op": "distance", "a": {"entity": "person_3"},
                                               "b": {"entity": "swing_1"},
                                               "normalize": "person_height"}}]}}},
    {"q": "When does the car first enter the right half of the frame?",
     "a": {"query": "first", "condition": {"op": "gt", "value": 0.5, "signal": {
         "op": "in_region", "a": {"entity": "car_1"}, "region": [0.5, 0, 1, 1]}}}},
]


def planner_system(variant: str = "fewshot", verify: bool = True,
                   has_svt: bool = True, has_video: bool = False,
                   svt_mode: str = "tracked") -> str:
    if not has_svt and not has_video:
        raise ValueError("planner needs at least one of SVT or video tools")
    parts = []
    if has_svt:
        parts.append(CLASS_DSL_REFERENCE if svt_mode == "class" else DSL_REFERENCE)
    if has_video:
        parts.append(VIDEO_REFERENCE)
    if has_svt and has_video:
        parts.append(HYBRID_RULES if verify else RULES.format(verify_rule=VERIFY_OFF))
    elif has_svt:
        parts.append(RULES.format(verify_rule=VERIFY_ON if verify else VERIFY_OFF))
    else:
        parts.append(VIDEO_ONLY_RULES)
    if variant == "fewshot":
        if has_svt:
            examples = FEWSHOT
            if svt_mode == "class":
                examples = [
                    {"q": "When is a person's right hand closest to a laptop?", "a": {
                        "query": "argmin", "signal": {"op": "distance",
                            "a": {"entity": "person", "part": "right_wrist"},
                            "b": {"entity": "laptop"}}}},
                    {"q": "When does any person overlap a chair?", "a": {
                        "query": "when", "condition": {"op": "gt", "value": 0.1,
                            "signal": {"op": "iou", "a": {"entity": "person"},
                                       "b": {"entity": "chair"}}}}},
                ]
            ex = "\n".join(f"Q: {e['q']}\nquery_svt arguments: {json.dumps({'q': e['a']})}"
                           for e in examples)
            parts.append("Examples (different videos, illustrative entity ids):\n" + ex)
    elif variant != "zero":
        raise ValueError(f"unknown prompt variant '{variant}'")
    return "\n\n".join(parts)


VERIFIER_SYSTEM = """\
You check candidate moments in a video. You get a few cropped frames from one short clip,
in time order, and one yes/no question. Look only at the images.
Reply with JSON only: {"verdict": "yes" | "no" | "unclear", "reason": "<one short sentence>"}"""

VIDEO_INSPECTOR_SYSTEM = """\
You inspect sampled frames from a video. Follow the user's instruction using only the supplied
frames and their timestamps. Be explicit when the evidence is ambiguous or an event could occur
between sampled frames. Reply with JSON only:
{"observation": "<concise visual finding>", "relevant_times_s": [<numbers>],
 "confidence": <number from 0 to 1>}"""
