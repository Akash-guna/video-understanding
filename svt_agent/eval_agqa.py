"""Paired AGQA evaluation: hybrid SVT+video versus video-only.

The evaluator samples videos deterministically, selects questions for each sampled
video, runs both agent modes, and records answers, gold labels, token/image usage,
latency, errors, and full traces. Results are appended after every question so an
interrupted run can resume safely.

Example:
  python -m svt_agent.eval_agqa \
    --question-file data/agqa/questions/test_balanced.txt \
    --video-dir data/agqa/videos --svt-dir data/agqa/svt \
    --model svt-llm --max-videos 25 --seed 42 --verbose
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import secrets
import string
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from .agent import AgentResult, run_agent
from . import compression
from .example_selector import add_selector_flags, make_selector
from .examples import FORMATS, Example, load_examples
from .frames import VideoFrames
from .llm import OpenAIChat
from .svt import SVT


WANDB_TABLE_COLUMNS = [
    "question_id", "video_id", "question", "gold_answer", "raw_answer",
    "predicted_answer", "correct", "legacy_relaxed_match", "stop", "steps", "llm_calls",
    "tool_errors", "svt_calls", "prompt_tokens", "completion_tokens", "total_tokens",
    "images_sent", "full_frame_images", "cropped_images", "image_pixels_sent",
    "llm_latency_s", "wall_s", "error",
]


class _JSONStream:
    """Incrementally decode one large top-level JSON object."""

    def __init__(self, path: Path, chunk_size: int = 1024 * 1024):
        self.stream = path.open(encoding="utf-8")
        self.chunk_size = chunk_size
        self.buffer = ""
        self.pos = 0
        self.eof = False
        self.decoder = json.JSONDecoder()

    def close(self) -> None:
        self.stream.close()

    def _read(self) -> bool:
        if self.eof:
            return False
        if self.pos:
            self.buffer = self.buffer[self.pos:]
            self.pos = 0
        chunk = self.stream.read(self.chunk_size)
        if not chunk:
            self.eof = True
            return False
        self.buffer += chunk
        return True

    def _ensure(self) -> bool:
        return self.pos < len(self.buffer) or self._read()

    def skip_space(self) -> None:
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos].isspace():
                self.pos += 1
            if self.pos < len(self.buffer) or not self._read():
                return

    def take(self, expected: str) -> None:
        self.skip_space()
        if not self._ensure() or self.buffer[self.pos] != expected:
            found = self.buffer[self.pos:self.pos + 20]
            raise ValueError(f"expected {expected!r}, found {found!r}")
        self.pos += 1

    def decode(self) -> Any:
        self.skip_space()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
                self.pos = end
                return value
            except json.JSONDecodeError:
                if not self._read():
                    raise


def iter_question_records(path: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(question_id, record)`` without loading the huge AGQA JSON at once."""

    reader = _JSONStream(Path(path))
    try:
        reader.take("{")
        reader.skip_space()
        if reader._ensure() and reader.buffer[reader.pos] == "}":
            reader.pos += 1
            return
        while True:
            question_id = reader.decode()
            if not isinstance(question_id, str):
                raise ValueError("AGQA question keys must be strings")
            reader.take(":")
            record = reader.decode()
            if not isinstance(record, dict):
                raise ValueError(f"AGQA record {question_id!r} must be an object")
            yield question_id, record
            reader.skip_space()
            if not reader._ensure():
                raise ValueError("unexpected end of AGQA question file")
            delimiter = reader.buffer[reader.pos]
            reader.pos += 1
            if delimiter == "}":
                break
            if delimiter != ",":
                raise ValueError(f"expected ',' or '}}', found {delimiter!r}")
    finally:
        reader.close()


def eligible_video_ids(video_dir: Path, svt_dir: Path) -> list[str]:
    videos = {path.stem for path in video_dir.glob("*.mp4")}
    svts = {
        path.name.removesuffix(".svt.jsonl")
        for path in svt_dir.glob("*.svt.jsonl")
    }
    return sorted(videos & svts)


def video_ids_with_questions(question_file: Path, eligible: list[str]) -> list[str]:
    """Return eligible video ids that actually occur in this AGQA split."""

    eligible_set = set(eligible)
    found = {
        record.get("video_id")
        for _, record in iter_question_records(question_file)
        if record.get("video_id") in eligible_set
    }
    return sorted(found)


def select_video_ids(ids: list[str], seed: int, max_videos: int | None) -> list[str]:
    selected = list(ids)
    random.Random(seed).shuffle(selected)
    return selected if max_videos is None else selected[:max_videos]


def sample_questions(
    question_file: Path,
    video_ids: list[str],
    questions_per_video: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Reservoir-sample questions per video using stable per-video RNGs."""

    wanted = set(video_ids)
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    rngs = {video_id: random.Random(f"{seed}:{video_id}") for video_id in video_ids}
    for question_id, record in iter_question_records(question_file):
        video_id = record.get("video_id")
        if video_id not in wanted:
            continue
        candidate = {"question_id": question_id, **record}
        seen[video_id] += 1
        bucket = samples[video_id]
        if len(bucket) < questions_per_video:
            bucket.append(candidate)
        else:
            replacement = rngs[video_id].randrange(seen[video_id])
            if replacement < questions_per_video:
                bucket[replacement] = candidate
    return [question for video_id in video_ids for question in samples.get(video_id, [])]


def build_answer_vocabulary(training_question_file: Path) -> dict[str, list[str]]:
    """Build canonical label groups exclusively from AGQA training answers."""

    groups: dict[str, set[str]] = defaultdict(set)
    for _, record in iter_question_records(training_question_file):
        answer = str(record.get("answer", "")).strip()
        answer_type = str(record.get("ans_type", "open")).strip().lower()
        semantic = str(record.get("semantic", "")).strip().lower()
        if not answer:
            continue
        groups[answer_type].add(answer)
        if semantic:
            groups[f"{answer_type}:{semantic}"].add(answer)
    vocabulary = {key: sorted(values) for key, values in sorted(groups.items())}
    if not vocabulary:
        raise ValueError(f"no answer labels found in {training_question_file}")
    return vocabulary


def load_answer_vocabulary(
    vocabulary_file: Path, training_question_file: Path
) -> dict[str, list[str]]:
    """Load a cached training vocabulary, creating it on first use."""

    if vocabulary_file.exists():
        payload = json.loads(vocabulary_file.read_text(encoding="utf-8"))
        groups = payload.get("groups", payload)
        if not isinstance(groups, dict) or not groups:
            raise ValueError(f"invalid answer vocabulary: {vocabulary_file}")
        return {str(key): [str(value) for value in values]
                for key, values in groups.items()}
    vocabulary = build_answer_vocabulary(training_question_file)
    vocabulary_file.parent.mkdir(parents=True, exist_ok=True)
    vocabulary_file.write_text(json.dumps({
        "version": 1,
        "source": str(training_question_file.resolve()),
        "groups": vocabulary,
    }, indent=2), encoding="utf-8")
    return vocabulary


def answer_choices_for_question(
    vocabulary: dict[str, list[str]], question: dict[str, Any]
) -> list[str]:
    answer_type = str(question.get("ans_type", "open")).strip().lower()
    semantic = str(question.get("semantic", "")).strip().lower()
    choices = vocabulary.get(f"{answer_type}:{semantic}") if semantic else None
    choices = choices or vocabulary.get(answer_type)
    if not choices:
        raise ValueError(
            f"no training answer vocabulary for ans_type={answer_type!r}, "
            f"semantic={semantic!r}"
        )
    return choices


def normalize_answer(value: Any) -> str:
    text = str(value or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(word for word in text.split() if word not in {"a", "an", "the"})


def answer_scores(prediction: str | None, gold: Any) -> dict[str, bool]:
    predicted = normalize_answer(prediction)
    expected = normalize_answer(gold)
    exact = prediction is not None and str(prediction).strip() == str(gold).strip()
    if expected in {"yes", "no"}:
        match = re.match(r"^\s*(yes|no)\b", str(prediction or ""), re.I)
        relaxed = bool(match and match.group(1).lower() == expected)
    else:
        relaxed = bool(expected) and re.search(
            rf"(?:^|\s){re.escape(expected)}(?:$|\s)", predicted
        ) is not None
    return {"exact_match": exact, "relaxed_match": relaxed}


def compact_metrics(result: AgentResult, gold: Any, wall_s: float) -> dict[str, Any]:
    summary = result.cost["summary"]
    roles = [value for value in summary.values() if isinstance(value, dict)]
    prompt_tokens = sum(int(role.get("prompt_tokens", 0)) for role in roles)
    completion_tokens = sum(int(role.get("completion_tokens", 0)) for role in roles)
    images_sent = sum(int(role.get("images", 0)) for role in roles)
    scores = answer_scores(result.answer, gold)
    return {
        "answer": result.answer,
        "raw_answer": result.raw_answer,
        "predicted_answer": result.answer,
        "correct": scores["exact_match"],
        "exact_match": scores["exact_match"],
        "legacy_relaxed_match": scores["relaxed_match"],
        "relaxed_match": scores["relaxed_match"],
        "stop": result.stop_reason,
        "steps": result.steps,
        "selection_route": result.selection_route,
        "compression_accepted": len(result.compression_info.get("accepted_ids", [])),
        "compression_requested": result.compression_info.get("requested", 0),
        "compression_rejections": result.compression_info.get("rejections", {}),
        "examples_used": result.examples_used,
        "llm_calls": summary.get("llm_calls", 0),
        "tool_errors": summary.get("tool_errors", 0),
        "svt_calls": summary.get("svt_calls", 0),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "images_sent": images_sent,
        "full_frame_images": sum(int(role.get("full_frame_images", 0)) for role in roles),
        "cropped_images": sum(int(role.get("cropped_images", 0)) for role in roles),
        "image_pixels_sent": sum(int(role.get("image_pixels_sent", 0)) for role in roles),
        "llm_latency_s": round(sum(float(role.get("latency_s", 0)) for role in roles), 3),
        "wall_s": round(wall_s, 3),
        "by_role": {key: value for key, value in summary.items() if isinstance(value, dict)},
    }


def failed_metrics(error: Exception, wall_s: float) -> dict[str, Any]:
    return {
        "answer": None,
        "raw_answer": None,
        "predicted_answer": None,
        "correct": False,
        "exact_match": False,
        "legacy_relaxed_match": False,
        "relaxed_match": False,
        "error": repr(error)[:1000],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "images_sent": 0,
        "full_frame_images": 0,
        "cropped_images": 0,
        "image_pixels_sent": 0,
        "llm_calls": 0,
        "tool_errors": 0,
        "svt_calls": 0,
        "llm_latency_s": 0,
        "wall_s": round(wall_s, 3),
    }


def match_label(metrics: dict[str, Any]) -> str:
    return "exact" if metrics.get("correct", metrics.get("exact_match")) else "no_match"


def read_prompt(path: str | None) -> str | None:
    if path is None:
        return None
    prompt = Path(path).read_text().strip()
    if not prompt:
        raise ValueError(f"system prompt is empty: {path}")
    return prompt


def run_mode(
    mode: str,
    *,
    question: str,
    gold: Any,
    video_path: Path,
    svt_path: Path,
    planner: OpenAIChat,
    verifier: OpenAIChat,
    system_prompt: str | None,
    max_steps: int,
    prompt_variant: str,
    frames_per_clip: int,
    crop_side: int,
    answer_choices: list[str],
    allow_crops: bool,
    max_images_sent: int | None,
    examples: list[Example] | None = None,
    examples_format: str = "system",
    max_examples: int | None = None,
    dynamic_examples: bool = False,
    example_selector=None,
    compressor=None,
) -> tuple[dict[str, Any], AgentResult | None]:
    started = time.monotonic()
    try:
        frames = VideoFrames(str(video_path))
        svt = SVT.load(svt_path, mode="class") if mode == "svt" else None
        result = run_agent(
            question,
            svt,
            planner,
            verifier=verifier,
            frames=frames,
            prompt_variant=prompt_variant,
            max_steps=max_steps,
            frames_per_clip=frames_per_clip,
            crop_side=crop_side,
            system_prompt=system_prompt,
            answer_choices=answer_choices,
            allow_crops=allow_crops,
            max_images_sent=max_images_sent,
            examples=examples,
            examples_format=examples_format,
            max_examples=max_examples,
            dynamic_examples=dynamic_examples,
            example_selector=example_selector,
            compressor=compressor,
        )
        return compact_metrics(result, gold, time.monotonic() - started), result
    except Exception as error:  # one failed sample must not stop a long benchmark
        return failed_metrics(error, time.monotonic() - started), None


def paired_record(question: dict[str, Any], svt: dict, video: dict) -> dict[str, Any]:
    return {
        "question_id": question["question_id"],
        "video_id": question["video_id"],
        "question": question["question"],
        "gold_answer": question.get("answer"),
        "metadata": {
            key: question.get(key)
            for key in ("ans_type", "semantic", "structural", "steps", "program")
            if key in question
        },
        "svt": svt,
        "video_only": video,
        "difference": {
            "correctness_gain_by_svt": int(bool(svt["correct"])) - int(bool(video["correct"])),
            "tokens_saved_by_svt": video["total_tokens"] - svt["total_tokens"],
            "images_saved_by_svt": video["images_sent"] - svt["images_sent"],
            "image_pixels_saved_by_svt": (
                video["image_pixels_sent"] - svt["image_pixels_sent"]
            ),
            "latency_s_saved_by_svt": round(video["wall_s"] - svt["wall_s"], 3),
        },
    }


def flatten_csv(record: dict[str, Any]) -> dict[str, Any]:
    row = {
        "question_id": record["question_id"],
        "video_id": record["video_id"],
        "question": record["question"],
        "gold_answer": record["gold_answer"],
    }
    for mode in ("svt", "video_only"):
        metrics = record[mode]
        for key in (
            "selection_route", "examples_used", "compression_accepted", "compression_requested",
            "raw_answer", "predicted_answer", "correct", "exact_match",
            "legacy_relaxed_match", "stop", "steps", "llm_calls",
            "tool_errors", "svt_calls", "prompt_tokens", "completion_tokens", "total_tokens",
            "images_sent", "full_frame_images", "cropped_images", "image_pixels_sent",
            "llm_latency_s", "wall_s", "error",
        ):
            row[f"{mode}_{key}"] = metrics.get(key)
    row.update(record["difference"])
    return row


def read_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries without adding another runtime dependency."""

    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def wandb_table_rows(records: list[dict[str, Any]], mode: str) -> list[list[Any]]:
    """Build one compact W&B table for either SVT or video-only results."""

    rows: list[list[Any]] = []
    for record in records:
        metrics = record[mode]
        values = {
            "question_id": record["question_id"],
            "video_id": record["video_id"],
            "question": record["question"],
            "gold_answer": record["gold_answer"],
            **metrics,
        }
        rows.append([values.get(column) for column in WANDB_TABLE_COLUMNS])
    return rows


def _scalar_summary(summary: dict[str, Any]) -> dict[str, int | float | str | bool]:
    flattened: dict[str, int | float | str | bool] = {}

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                visit(f"{prefix}/{key}" if prefix else key, nested)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            if value is not None:
                flattened[prefix] = value

    for key in ("questions_completed", "videos_completed", "svt", "video_only",
                "accuracy_gain_by_svt", "mean_savings", "benchmark_wall_s"):
        visit(key, summary.get(key))
    return flattened


class WandbProgress:
    """Maintain one resumable W&B run and publish cumulative tables repeatedly."""

    def __init__(self, *, project: str, entity: str | None, run_name: str | None,
                 env_file: Path, out_dir: Path, config: dict[str, Any]):
        env_values = read_env_file(env_file)
        api_key = os.environ.get("WANDB_API_KEY") or env_values.get("WANDB_API_KEY")
        if not api_key:
            raise ValueError(f"WANDB_API_KEY is missing from the environment and {env_file}")
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError(
                "W&B logging requires the 'wandb' package; rerun hpc/setup.sh or install wandb"
            ) from error

        entity = entity or os.environ.get("WANDB_ENTITY") or env_values.get("WANDB_ENTITY")
        run_name = (run_name or os.environ.get("WANDB_RUN_NAME")
                    or env_values.get("WANDB_RUN_NAME"))
        wandb.login(key=api_key)
        run_id_path = out_dir / ".wandb_run_id"
        if run_id_path.exists():
            run_id = run_id_path.read_text(encoding="utf-8").strip()
        else:
            run_id = secrets.token_hex(4)
            run_id_path.write_text(run_id, encoding="utf-8")
        self.wandb = wandb
        self.run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            id=run_id,
            resume="allow",
            config=config,
        )

    @property
    def url(self) -> str:
        return self.run.url

    def log(self, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
        """Publish cumulative tables and partial aggregate metrics."""

        self.run.log({
            "svt_results": self.wandb.Table(
                columns=WANDB_TABLE_COLUMNS,
                data=wandb_table_rows(records, "svt"),
            ),
            "video_only_results": self.wandb.Table(
                columns=WANDB_TABLE_COLUMNS,
                data=wandb_table_rows(records, "video_only"),
            ),
            **_scalar_summary(summary),
        })

    def finish(self, out_dir: Path) -> None:
        artifact = self.wandb.Artifact(
            f"agqa-evaluation-{self.run.id}", type="evaluation"
        )
        artifact.add_dir(str(out_dir))
        self.run.log_artifact(artifact)
        self.run.finish()


def log_to_wandb(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    out_dir: Path,
    *,
    project: str,
    entity: str | None,
    run_name: str | None,
    env_file: Path,
) -> str:
    """Upload paired result tables, summaries, and local outputs to W&B."""

    progress = WandbProgress(
        project=project, entity=entity, run_name=run_name, env_file=env_file,
        out_dir=out_dir, config=summary["config"],
    )
    progress.log(records, summary)
    url = progress.url
    progress.finish(out_dir)
    return url


def summarize(records: list[dict[str, Any]], config: dict[str, Any], wall_s: float) -> dict:
    def mean(mode: str, key: str) -> float:
        return round(
            sum(float(record[mode].get(key, 0) or 0) for record in records)
            / max(len(records), 1),
            3,
        )

    def delta_mean(key: str) -> float:
        return round(
            sum(float(record["difference"].get(key, 0) or 0) for record in records)
            / max(len(records), 1),
            3,
        )

    return {
        "config": config,
        "questions_completed": len(records),
        "compression_stats": {
            mode: {
                "accepted": sum(r[mode].get("compression_accepted", 0) for r in records),
                "requested": sum(r[mode].get("compression_requested", 0) for r in records),
                "rejection_reasons": dict(Counter(
                    reason for r in records
                    for reason in r[mode].get("compression_rejections", {}).values()
                )),
            } for mode in ("svt", "video_only")
        },
        "videos_completed": len({record["video_id"] for record in records}),
        "svt": {
            **{
                "accuracy": mean("svt", "correct"),
                "legacy_relaxed_accuracy": mean("svt", "legacy_relaxed_match"),
            },
            **{key: mean("svt", key)
            for key in (
                "total_tokens", "prompt_tokens",
                "completion_tokens", "images_sent", "full_frame_images", "cropped_images",
                "image_pixels_sent", "llm_calls", "tool_errors", "svt_calls", "wall_s",
            )}
        },
        "video_only": {
            **{
                "accuracy": mean("video_only", "correct"),
                "legacy_relaxed_accuracy": mean("video_only", "legacy_relaxed_match"),
            },
            **{key: mean("video_only", key)
            for key in (
                "total_tokens", "prompt_tokens",
                "completion_tokens", "images_sent", "full_frame_images", "cropped_images",
                "image_pixels_sent", "llm_calls", "tool_errors", "svt_calls", "wall_s",
            )}
        },
        "accuracy_gain_by_svt": delta_mean("correctness_gain_by_svt"),
        "mean_savings": {
            key: delta_mean(key)
            for key in (
                "tokens_saved_by_svt", "images_saved_by_svt", "image_pixels_saved_by_svt",
                "latency_s_saved_by_svt",
            )
        },
        "benchmark_wall_s": round(wall_s, 1),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-file", type=Path,
                        default=Path("data/agqa/questions/test_balanced.txt"))
    parser.add_argument("--train-question-file", type=Path,
                        default=Path("data/agqa/questions/train_balanced.txt"),
                        help="training split used only to construct the answer vocabulary")
    parser.add_argument("--answer-vocab-file", type=Path,
                        default=Path("data/agqa/questions/answer_vocabulary.json"),
                        help="cached canonical answer vocabulary built from training answers")
    parser.add_argument("--video-dir", type=Path, default=Path("data/agqa/videos"))
    parser.add_argument("--svt-dir", type=Path, default=Path("data/agqa/svt"))
    parser.add_argument("--max-videos", type=int, default=None,
                        help="deterministically sample this many videos; omitted means all")
    parser.add_argument("--questions-per-video", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--thinking", choices=["off", "low", "medium", "xhigh"], default="off")
    parser.add_argument("--prompt", choices=["zero", "fewshot"], default="fewshot")
    parser.add_argument("--svt-system-prompt")
    parser.add_argument("--video-system-prompt")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--examples", type=Path, default=None,
                        help="in-context example file; each mode sees only examples whose "
                             "tools it has")
    parser.add_argument("--examples-format", choices=FORMATS, default="system")
    add_selector_flags(parser)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument(
        "--max-images-sent", type=int, default=15,
        help="hard per-mode image budget; visual tools disappear when exhausted",
    )
    parser.add_argument("--frames-per-clip", type=int, default=4)
    parser.add_argument("--crop-side", type=int, default=448)
    parser.add_argument("--no-crops", action="store_true",
                        help="remove crop controls and send only full frames to vision")
    parser.add_argument("--out-dir", type=Path, default=Path("results/agqa_paired"))
    parser.add_argument("--wandb-project",
                        help="upload two result tables and outputs to this W&B project")
    parser.add_argument("--wandb-entity", help="optional W&B team or username")
    parser.add_argument("--wandb-run-name", help="optional W&B run name")
    parser.add_argument("--env-file", type=Path, default=Path(".env"),
                        help="file containing WANDB_API_KEY (default: .env)")
    parser.add_argument("--verbose", action="store_true",
                        help="print the gold, SVT answer, video-only answer, and metrics")
    args = parser.parse_args(argv)
    compression.validate_format(parser, args)
    if args.max_videos is not None and args.max_videos < 1:
        parser.error("--max-videos must be at least 1")
    if args.questions_per_video < 1:
        parser.error("--questions-per-video must be at least 1")
    if (args.dynamic_examples or args.example_selector) and not args.examples:
        parser.error("example selection requires --examples")
    if args.max_examples is not None and args.max_examples < 0:
        parser.error("--max-examples must be nonnegative")
    if args.max_images_sent < 0:
        parser.error("--max-images-sent must be nonnegative")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    started = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = args.out_dir / "traces"
    traces_dir.mkdir(exist_ok=True)

    config = {
        # v2: the planner is told its step budget and gets a final submit_answer turn
        # when it runs out. v3: the query grammar states units and signal-vs-condition.
        # v4: video tools clamp out-of-range times instead of refusing them, tool results
        # carry steps_left, empty SVT results say so, the forced answer gets one retry.
        # Bumped so results from an older protocol are never resumed into a newer one.
        "answer_protocol": "training_vocabulary_submit_answer_v4",
        "crop_error_handling": "retry_unknown_entity_v1",
        "question_file": str(args.question_file.resolve()),
        "train_question_file": str(args.train_question_file.resolve()),
        "answer_vocab_file": str(args.answer_vocab_file.resolve()),
        "video_dir": str(args.video_dir.resolve()),
        "svt_dir": str(args.svt_dir.resolve()),
        "max_videos": args.max_videos,
        "questions_per_video": args.questions_per_video,
        "seed": args.seed,
        "model": args.model,
        "thinking": args.thinking,
        "prompt": args.prompt,
        "svt_system_prompt": args.svt_system_prompt,
        "video_system_prompt": args.video_system_prompt,
        "max_steps": args.max_steps,
        "max_images_sent": args.max_images_sent,
        "frames_per_clip": args.frames_per_clip,
        "crop_side": args.crop_side,
        "allow_crops": not args.no_crops,
    }
    if args.examples is not None:
        # Added only when used, so manifests of earlier runs still match on resume.
        config.update({
            "examples": str(args.examples.resolve()),
            "examples_sha256": hashlib.sha256(args.examples.read_bytes()).hexdigest(),
            "examples_format": args.examples_format,
            "max_examples": args.max_examples,
        })
    if args.dynamic_examples:
        config["example_selection"] = "dynamic_v1"
    elif args.example_selector:
        config["example_selection"] = f"{args.example_selector}_v1"
    if args.examples_format == "compressed":
        config["example_compression"] = "question_conditioned_v2"
    elif args.examples_format == "guided":
        config["example_compression"] = "guided_top_two_v2"
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != config:
        raise ValueError(
            f"{args.out_dir} contains a different benchmark configuration; use another --out-dir"
        )
    manifest_path.write_text(json.dumps(config, indent=2))

    files_available = eligible_video_ids(args.video_dir, args.svt_dir)
    available = video_ids_with_questions(args.question_file, files_available)
    selected = select_video_ids(available, args.seed, args.max_videos)
    questions = sample_questions(
        args.question_file, selected, args.questions_per_video, args.seed
    )
    if not questions:
        raise ValueError("no AGQA questions matched videos with both video and SVT files")
    answer_vocabulary = load_answer_vocabulary(
        args.answer_vocab_file, args.train_question_file
    )
    (args.out_dir / "answer_vocabulary.json").write_text(json.dumps({
        "source": str(args.train_question_file.resolve()),
        "groups": answer_vocabulary,
    }, indent=2), encoding="utf-8")

    results_path = args.out_dir / "per_question.jsonl"
    records: list[dict[str, Any]] = []
    completed: set[str] = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                records.append(record)
                completed.add(record["question_id"])

    think = args.thinking != "off"
    planner = OpenAIChat(
        args.base_url,
        args.model,
        thinking=think,
        reasoning_effort=args.thinking if think else None,
    )
    verifier = OpenAIChat(args.base_url, args.model, thinking=False, max_tokens=256)
    selector = make_selector(args.example_selector, args.base_url, args.model)
    svt_prompt = read_prompt(args.svt_system_prompt)
    examples = load_examples(args.examples) if args.examples is not None else None
    video_prompt = read_prompt(args.video_system_prompt)
    compressor = compression.make_compressor(args.examples_format, args.base_url, args.model)

    print(
        f"Eligible videos: {len(available)} | selected: {len(selected)} | "
        f"questions: {len(questions)} | already complete: {len(completed)}"
    )
    wandb_progress = None
    if args.wandb_project:
        wandb_progress = WandbProgress(
            project=args.wandb_project,
            entity=args.wandb_entity,
            run_name=args.wandb_run_name,
            env_file=args.env_file,
            out_dir=args.out_dir,
            config=config,
        )
    remaining_by_video = Counter(
        question["video_id"]
        for question in questions
        if question["question_id"] not in completed
    )
    with results_path.open("a", encoding="utf-8") as output:
        for index, question in enumerate(questions, 1):
            question_id = question["question_id"]
            if question_id in completed:
                continue
            video_id = question["video_id"]
            video_path = args.video_dir / f"{video_id}.mp4"
            svt_path = args.svt_dir / f"{video_id}.svt.jsonl"
            answer_choices = answer_choices_for_question(answer_vocabulary, question)
            gold_answer = str(question.get("answer", "")).strip()
            if gold_answer not in answer_choices:
                raise ValueError(
                    f"gold label {gold_answer!r} for {question_id} is absent from its "
                    "training-derived answer vocabulary"
                )
            common = dict(
                question=question["question"],
                gold=gold_answer,
                video_path=video_path,
                svt_path=svt_path,
                planner=planner,
                verifier=verifier,
                max_steps=args.max_steps,
                prompt_variant=args.prompt,
                frames_per_clip=args.frames_per_clip,
                crop_side=args.crop_side,
                answer_choices=answer_choices,
                allow_crops=not args.no_crops,
                max_images_sent=args.max_images_sent,
                examples=examples,
                examples_format=args.examples_format,
                max_examples=args.max_examples,
                dynamic_examples=args.dynamic_examples,
                example_selector=selector,
                compressor=compressor,
            )
            svt_metrics, svt_result = run_mode(
                "svt", system_prompt=svt_prompt, **common
            )
            video_metrics, video_result = run_mode(
                "video_only", system_prompt=video_prompt, **common
            )
            record = paired_record(question, svt_metrics, video_metrics)
            output.write(json.dumps(record) + "\n")
            output.flush()
            records.append(record)
            completed.add(question_id)
            if svt_result is not None:
                (traces_dir / f"{question_id}.svt.json").write_text(
                    json.dumps(svt_result.to_json(with_messages=True), indent=1)
                )
            if video_result is not None:
                (traces_dir / f"{question_id}.video.json").write_text(
                    json.dumps(video_result.to_json(with_messages=True), indent=1)
                )
            if args.verbose:
                print(f"[{index}/{len(questions)}] {question_id}: {question['question']}")
                print(f"  GOLD:  {question.get('answer')}")
                print(
                    f"  SVT:   {svt_metrics.get('predicted_answer')} | "
                    f"tokens={svt_metrics['total_tokens']} "
                    f"match={match_label(svt_metrics)} "
                    f"svt_calls={svt_metrics['svt_calls']} "
                    f"images={svt_metrics['images_sent']} "
                    f"image_full={svt_metrics['full_frame_images']} "
                    f"image_cropped={svt_metrics['cropped_images']} "
                    f"pixels={svt_metrics['image_pixels_sent']} wall={svt_metrics['wall_s']}s"
                )
                print(
                    f"  VIDEO: {video_metrics.get('predicted_answer')} | "
                    f"tokens={video_metrics['total_tokens']} "
                    f"match={match_label(video_metrics)} "
                    f"svt_calls={video_metrics['svt_calls']} "
                    f"images={video_metrics['images_sent']} "
                    f"image_full={video_metrics['full_frame_images']} "
                    f"image_cropped={video_metrics['cropped_images']} "
                    f"pixels={video_metrics['image_pixels_sent']} "
                    f"wall={video_metrics['wall_s']}s"
                )
            else:
                print(f"[{index}/{len(questions)}] {question_id} complete")

            remaining_by_video[video_id] -= 1
            if wandb_progress is not None and remaining_by_video[video_id] == 0:
                partial_summary = summarize(
                    records, config, time.monotonic() - started
                )
                wandb_progress.log(records, partial_summary)

    csv_rows = [flatten_csv(record) for record in records]
    if csv_rows:
        with (args.out_dir / "per_question.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    summary = summarize(records, config, time.monotonic() - started)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if wandb_progress is not None:
        wandb_progress.log(records, summary)
        url = wandb_progress.url
        wandb_progress.finish(args.out_dir)
        print(f"W&B run: {url}")
    return summary


if __name__ == "__main__":
    main()
