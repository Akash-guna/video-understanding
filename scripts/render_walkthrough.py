"""Render the README animations from the synthetic SVT and its reference queries.

Run from the repository root with python -m scripts.render_walkthrough.
"""
from pathlib import Path
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from svt_agent.demo_scene import DEMO_QUESTIONS, make_demo_scene
from svt_agent.executor import Executor

OUT = Path(__file__).resolve().parents[1] / "docs/media"
NAVY, MUTED, MINT, INK = "#102239", "#abc1d4", "#65efc9", "#143554"


@lru_cache(None)
def font(size):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_frame(scene, i, result, start, end):
    door_query = result.kind == "count"
    hits = result.intervals if door_query else [(result.frame, result.frame)]
    active = any(a <= i <= b for a, b in hits)
    image = Image.new("RGB", (960, 444), NAVY)
    d = ImageDraw.Draw(image)

    def label(x, y, text, color, size):
        d.text((x, y), text, font=font(size), fill=color, anchor="lm")

    def dot(point, radius, fill):
        x, y = point
        d.ellipse((x-radius, y-radius, x+radius, y+radius), fill)

    # The left pane uses the native 640 x 360 scene coordinates.
    d.rectangle((0, 0, 639, 359), "#edf4f6")
    d.rectangle((0, 322, 639, 359), "#c8dce3")
    d.rectangle((12, 255, 91, 266), "#96aebe")
    d.rectangle((21, 266, 29, 321), "#96aebe")
    d.rectangle((76, 266, 84, 321), "#96aebe")
    d.rounded_rectangle(scene.tracks["cup_1"].boxes[i].tolist(), 4, "#4388c8")
    door = scene.tracks["door_1"].boxes[i].tolist()
    d.rectangle(door, "#79e0c1" if active and door_query else "#bed3dd", INK, 3)
    for top in (106, 224):
        d.rectangle((485, top, 545, top+83), outline="#94afbc", width=2)
    dot((486, 205), 5, INK)
    ball = scene.tracks["ball_1"].boxes[i].tolist()
    d.ellipse(ball, "#fa8045", INK, 2)
    kp = {k: tuple(map(int, v[i, :2])) for k, v in scene.tracks["person_1"].keypoints.items()}
    for side in ("left", "right"):
        joints = [kp[side+"_"+part] for part in ("wrist", "elbow", "shoulder", "hip", "ankle")]
        d.line(joints, INK, 8, joint="curve")
        for p in joints:
            dot(p, 5, INK)
    d.polygon([kp[k] for k in ("left_shoulder", "right_shoulder", "right_hip", "left_hip")], "#29629a")
    dot(kp["nose"], 18, INK)
    wrist = kp["right_wrist" if door_query else "right_ankle"]
    dot(wrist, 10, NAVY)
    dot(wrist, 7, MINT if active else "#ffb64e")
    d.rounded_rectangle((20, 18, 158, 54), 18, NAVY)
    label(35, 36, f"FRAME  {i:03}", "white", 16)
    label(515, 36, f"{i/scene.fps:.1f} s", INK, 21)
    label(670, 38, "01   /   COUNT" if door_query else "02   /   ARGMIN", MINT, 16)
    title = ("Right wrist", "and door") if door_query else ("Right ankle", "and ball")
    for y, text in zip((90, 125), title):
        label(670, y, text, "white", 31)
    label(670, 175, "Matching intervals" if door_query else "First minimum", MUTED, 17)
    for j, (a, b) in enumerate(hits):
        text = f"{a/scene.fps:.1f} – {(b+1)/scene.fps:.1f} s" if door_query else f"{a/scene.fps:.1f} s"
        y = 222 + j*42
        dot((680, y), 6, MINT if a <= i <= b else "#47647e")
        label(704, y, text, MINT if a <= i <= b else "white", 22)
    if not door_query:
        label(670, 276, "Distance to box", MUTED, 17)
        label(670, 309, f"{result.value:.0f} px at frame {result.frame}", "white", 19)
    def position(frame):
        return 32 + round(896 * (frame-start)/(end-start))
    d.rounded_rectangle((32, 386, 928, 394), 4, "#415f76")
    for a, b in hits:
        d.rectangle((position(a), 384, max(position(a)+3, position(b+1)), 396), MINT)
    dot((position(i), 390), 8, "white")
    label(32, 419, f"{start/scene.fps:g} s", MUTED, 15)
    label(880, 419, f"{end/scene.fps:g} s", MUTED, 15)
    return image


def main():
    scene = make_demo_scene()
    executor = Executor(scene)
    queries = {q["id"]: q["gold"] for q in DEMO_QUESTIONS}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, start, end in (("touch_count", 70, 180), ("kick", 180, 240)):
        result = executor.run(queries[name])
        frames = [draw_frame(scene, i, result, start, end) for i in range(start, end+1)]
        durations = [800 if i == result.frame else 70 for i in range(start, end+1)]
        frames[0].save(OUT / f"{name}.gif", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)


if __name__ == "__main__":
    main()
