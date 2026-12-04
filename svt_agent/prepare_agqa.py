"""Choose the AGQA videos that need SVTs, and cache the answer vocabulary.

  python3 -m svt_agent.prepare_agqa                         # every test-split video
  python3 -m svt_agent.prepare_agqa --max-videos 200        # a seeded sample of them
  python3 -m svt_agent.prepare_agqa --scope all             # every downloaded video

The sample uses the same seeded shuffle as eval_agqa, so evaluating with the same --seed
and --max-videos selects exactly these videos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .eval_agqa import load_answer_vocabulary, select_video_ids, video_ids_with_questions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video-dir", type=Path, default=Path("data/agqa/videos"))
    parser.add_argument("--question-file", type=Path,
                        default=Path("data/agqa/questions/test_balanced.txt"))
    parser.add_argument("--train-question-file", type=Path,
                        default=Path("data/agqa/questions/train_balanced.txt"))
    parser.add_argument("--answer-vocab-file", type=Path,
                        default=Path("data/agqa/questions/answer_vocabulary.json"))
    parser.add_argument("--scope", choices=["test", "all"], default="test",
                        help="test: videos with questions in --question-file; all: every video")
    parser.add_argument("--max-videos", type=int, default=None,
                        help="keep a seeded sample of this many videos (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/agqa/svt_videos.txt"))
    parser.add_argument("--skip-vocab", action="store_true",
                        help="do not build the answer vocabulary from the training split")
    args = parser.parse_args(argv)
    if args.max_videos is not None and args.max_videos < 1:
        parser.error("--max-videos must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    downloaded = sorted(path.stem for path in args.video_dir.glob("*.mp4"))
    if not downloaded:
        raise SystemExit(f"no .mp4 videos in {args.video_dir}")
    if args.scope == "test":
        print(f"Reading video ids from {args.question_file} ...", flush=True)
        candidates = video_ids_with_questions(args.question_file, downloaded)
    else:
        candidates = downloaded
    chosen = sorted(select_video_ids(candidates, args.seed, args.max_videos))
    if not chosen:
        raise SystemExit("no videos selected; check --video-dir and --question-file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{video_id}\n" for video_id in chosen), encoding="utf-8")
    print(f"Downloaded videos: {len(downloaded)} | {args.scope} candidates: {len(candidates)} "
          f"| selected: {len(chosen)} -> {args.out}")
    if not args.skip_vocab:
        print(f"Building answer vocabulary from {args.train_question_file} ...", flush=True)
        groups = load_answer_vocabulary(args.answer_vocab_file, args.train_question_file)
        print(f"Answer vocabulary: {len(groups)} groups -> {args.answer_vocab_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
