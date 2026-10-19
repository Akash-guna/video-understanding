"""A small synthetic scene with known ground truth, for testing without a GPU or real video.

640x360 at 10 fps for 30 s. A person walks to a door, touches it three times with
the right hand, walks back, and kicks a ball, which rolls away. A cup on a table
is never touched (a distractor).
"""
from __future__ import annotations

import numpy as np

from .svt import SVT, Track

FPS, W, H, N = 10, 640, 360, 300
DOOR = (470.0, 90.0, 560.0, 330.0)
CUP = (40.0, 230.0, 62.0, 255.0)
TOUCHES_S = [(9.0, 10.0), (12.0, 13.0), (15.0, 16.5)]   # right wrist inside the door box
KICK_S = 20.0


def _person_cx(t: float) -> float:
    if t < 8:      # walk right to the door
        return 120 + (400 - 120) * t / 8
    if t < 18:     # stand at the door
        return 400.0
    if t < 22:     # walk back left past the ball
        return 400 - (400 - 260) * (t - 18) / 4
    return 260.0


def _ball_cx(t: float) -> float:
    if t < KICK_S:
        return 300.0
    return min(300 + 60 * (t - KICK_S), 610.0)


def make_demo_scene() -> SVT:
    times = np.arange(N) / FPS
    person = Track("person_1", "person", np.full((N, 4), np.nan))
    door = Track("door_1", "door", np.tile(np.array(DOOR), (N, 1)))
    ball = Track("ball_1", "ball", np.full((N, 4), np.nan))
    cup = Track("cup_1", "cup", np.tile(np.array(CUP), (N, 1)))

    kp_names = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                "left_wrist", "right_wrist", "left_hip", "right_hip",
                "left_ankle", "right_ankle"]
    for k in kp_names:
        person.keypoints[k] = np.full((N, 3), np.nan)

    y0, y1 = 120.0, 320.0          # person top / bottom
    for i, t in enumerate(times):
        cx = _person_cx(t)
        person.boxes[i] = [cx - 40, y0, cx + 40, y1]
        kp = person.keypoints
        kp["nose"][i] = [cx, y0 + 15, 0.95]
        kp["left_shoulder"][i] = [cx - 22, y0 + 45, 0.9]
        kp["right_shoulder"][i] = [cx + 22, y0 + 45, 0.9]
        kp["left_hip"][i] = [cx - 15, y0 + 110, 0.9]
        kp["right_hip"][i] = [cx + 15, y0 + 110, 0.9]
        kp["left_elbow"][i] = [cx - 30, y0 + 80, 0.85]
        kp["left_wrist"][i] = [cx - 32, y0 + 110, 0.85]
        # right arm: reaches into the door box during touches
        reach = any(a <= t < b for a, b in TOUCHES_S)
        wx = 480.0 if reach else cx + 30
        kp["right_elbow"][i] = [(cx + 22 + wx) / 2, y0 + 70, 0.85]
        kp["right_wrist"][i] = [wx, y0 + 85 if reach else y0 + 110, 0.85]
        kp["left_ankle"][i] = [cx - 15, y1 - 5, 0.9]
        # right foot swings to the ball at the kick
        kick = KICK_S - 0.5 <= t < KICK_S + 0.2
        kp["right_ankle"][i] = [_ball_cx(t) - 8, 292, 0.9] if kick else [cx + 15, y1 - 5, 0.9]
        bx = _ball_cx(t)
        ball.boxes[i] = [bx - 12, 278, bx + 12, 302]  # further back than the feet

    return SVT(FPS, W, H, N, {t.entity_id: t for t in (person, door, ball, cup)})


def render_frame(svt: SVT, frame: int):
    """Draw boxes and a stick figure. Stands in for real video frames."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (svt.width, svt.height), (236, 232, 222))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 322, svt.width, svt.height], fill=(200, 190, 170))  # floor
    colors = {"door": (120, 80, 40), "ball": (220, 60, 50), "cup": (60, 120, 200)}
    for t in svt.tracks.values():
        b = t.boxes[frame]
        if np.isnan(b[0]) or t.cls == "person":
            continue
        if t.cls == "ball":
            d.ellipse(b.tolist(), fill=colors["ball"])
        else:
            d.rectangle(b.tolist(), fill=colors.get(t.cls, (90, 90, 90)))
    p = svt.tracks.get("person_1")
    if p is not None and not np.isnan(p.boxes[frame, 0]):
        k = {n: a[frame, :2] for n, a in p.keypoints.items()}
        seg = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
               ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
               ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
               ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
               ("left_hip", "left_ankle"), ("right_hip", "right_ankle")]
        for a, b in seg:
            d.line([*k[a], *k[b]], fill=(30, 30, 30), width=5)
        nx, ny = k["nose"]
        d.ellipse([nx - 14, ny - 14, nx + 14, ny + 14], fill=(30, 30, 30))
    return img


DEMO_QUESTIONS = [
    {"id": "touch_count", "question": "How many times does the person touch the door?",
     "gold": {"query": "count", "condition": {"op": "lt", "value": 5, "signal": {
         "op": "distance", "a": {"entity": "person_1", "part": "right_wrist"},
         "b": {"entity": "door_1"}}}}},
    {"id": "first_touch", "question": "When does the person first touch the door?",
     "gold": {"query": "first", "condition": {"op": "lt", "value": 5, "signal": {
         "op": "distance", "a": {"entity": "person_1", "part": "right_wrist"},
         "b": {"entity": "door_1"}}}}},
    {"id": "kick", "question": "At what moment is the person's right foot closest to the ball?",
     "gold": {"query": "argmin", "signal": {
         "op": "distance", "a": {"entity": "person_1", "part": "right_ankle"},
         "b": {"entity": "ball_1"}}}},
    {"id": "near_door", "question": "During which period is the person standing next to the door?",
     "gold": {"query": "when", "min_duration_s": 1.0, "condition": {"op": "lt", "value": 40, "signal": {
         "op": "distance", "a": {"entity": "person_1"}, "b": {"entity": "door_1"}}}}},
    {"id": "ball_moves", "question": "When does the ball start rolling?",
     "gold": {"query": "first", "condition": {"op": "gt", "value": 20, "signal": {
         "op": "speed", "a": {"entity": "ball_1"}}}}},
    {"id": "cup_touch", "question": "How many times does the person touch the cup?",
     "gold": {"query": "count", "condition": {"op": "lt", "value": 5, "signal": {
         "op": "distance", "a": {"entity": "person_1", "part": "right_wrist"},
         "b": {"entity": "cup_1"}}}}},
    {"id": "left_third", "question": "When is the person in the left third of the frame?",
     "gold": {"query": "when", "condition": {"op": "gt", "value": 0.5, "signal": {
         "op": "in_region", "a": {"entity": "person_1"}, "region": [0, 0, 0.333, 1]}}}},
]
