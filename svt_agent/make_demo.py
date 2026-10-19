"""Write the synthetic demo SVT, its dev set, and a few rendered frames.

  python -m svt_agent.make_demo data/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .demo_scene import DEMO_QUESTIONS, make_demo_scene, render_frame


def main(out="data"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    svt = make_demo_scene()
    svt.save(out / "demo.svt.jsonl")
    with (out / "demo_devset.jsonl").open("w") as f:
        for q in DEMO_QUESTIONS:
            f.write(json.dumps({"id": q["id"], "svt": "demo.svt.jsonl",
                                "question": q["question"], "gold": q["gold"]}) + "\n")
    (out / "frames").mkdir(exist_ok=True)
    for t in (0, 9.5, 19.5, 24):
        render_frame(svt, int(t * svt.fps)).save(out / "frames" / f"t{t:05.1f}.png")
    print(f"wrote {out}/demo.svt.jsonl, {out}/demo_devset.jsonl ({len(DEMO_QUESTIONS)} questions), "
          f"{out}/frames/")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["data"]))
