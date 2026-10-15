#!/usr/bin/env python3
"""Set up local data for the SVT experiments.

This script intentionally uses only the Python standard library. It downloads
the public CaST-Bench v1 release directly from its official Hugging Face dataset
repository and stores it outside version control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DATASET_REPO = "wovenbytoyota-vai/CaST-Bench"
DEFAULT_REVISION = "8628e6243f5c4be4f61f18849f92ba60b58e7f6e"
ANNOTATIONS_FILE = "castbench_hf.jsonl"
USER_AGENT = "svt-rag-setup/0.1"


@dataclass(frozen=True)
class DatasetFile:
    path: str
    size: int
    sha256: str | None = None


def repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download data required by the SVT experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root() / "data" / "cast_bench",
        help="Dataset destination (default: data/cast_bench).",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="Hugging Face dataset revision or commit SHA.",
    )
    parser.add_argument(
        "--max-videos",
        type=positive_int,
        help="Download only the first N videos for a small experiment.",
    )
    parser.add_argument(
        "--annotations-only",
        action="store_true",
        help="Download the annotations without any videos.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download files again even when a same-sized file exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which files would be downloaded without writing them.",
    )
    parser.add_argument(
        "--timeout",
        type=positive_int,
        default=60,
        help="Network timeout in seconds (default: 60).",
    )
    return parser.parse_args()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def request_json(url: str, timeout: int) -> tuple[Any, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
        link_header = response.headers.get("Link", "")

    next_url = None
    for link in link_header.split(","):
        match = re.match(r'\s*<([^>]+)>;\s*rel="next"\s*$', link)
        if match:
            next_url = match.group(1)
            break
    return payload, next_url


def dataset_manifest(revision: str, timeout: int) -> list[DatasetFile]:
    encoded_revision = urllib.parse.quote(revision, safe="")
    url = (
        f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/"
        f"{encoded_revision}?recursive=true&expand=true"
    )
    records: list[dict[str, Any]] = []
    visited_urls: set[str] = set()
    while url is not None:
        if url in visited_urls:
            raise RuntimeError("The Hugging Face manifest pagination contains a loop.")
        visited_urls.add(url)

        page, url = request_json(url, timeout)
        if not isinstance(page, list):
            raise RuntimeError("The Hugging Face manifest response was not a list.")
        records.extend(page)

    files: list[DatasetFile] = []
    for record in records:
        if record.get("type") != "file":
            continue

        path = record.get("path")
        size = record.get("size")
        if path != ANNOTATIONS_FILE and not str(path).startswith("videos/"):
            continue
        if not isinstance(path, str) or not isinstance(size, int):
            raise RuntimeError(f"Invalid manifest entry: {record!r}")

        lfs = record.get("lfs") or {}
        sha256 = lfs.get("oid") if isinstance(lfs, dict) else None
        files.append(DatasetFile(path=path, size=size, sha256=sha256))

    if not any(item.path == ANNOTATIONS_FILE for item in files):
        raise RuntimeError(f"Dataset manifest does not contain {ANNOTATIONS_FILE}.")

    return sorted(files, key=lambda item: item.path)


def select_files(
    files: list[DatasetFile], annotations_only: bool, max_videos: int | None
) -> list[DatasetFile]:
    annotations = [item for item in files if item.path == ANNOTATIONS_FILE]
    if annotations_only:
        return annotations

    videos = [item for item in files if item.path.startswith("videos/")]
    if max_videos is not None:
        videos = videos[:max_videos]
    return annotations + videos


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def file_url(revision: str, relative_path: str) -> str:
    encoded_revision = urllib.parse.quote(revision, safe="")
    encoded_path = urllib.parse.quote(relative_path, safe="/")
    return (
        f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/"
        f"{encoded_revision}/{encoded_path}?download=true"
    )


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    item: DatasetFile,
    destination: Path,
    revision: str,
    timeout: int,
    force: bool,
) -> str:
    target = destination / item.path
    if not force and target.is_file() and target.stat().st_size == item.size:
        return "skipped"

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.part")
    partial.unlink(missing_ok=True)

    request = urllib.request.Request(
        file_url(revision, item.path), headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with partial.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    actual_size = partial.stat().st_size
    if actual_size != item.size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch for {item.path}: expected {item.size}, got {actual_size}."
        )

    if item.sha256 is not None:
        actual_sha256 = hash_file(partial)
        if actual_sha256 != item.sha256:
            partial.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {item.path}: expected {item.sha256}, "
                f"got {actual_sha256}."
            )

    os.replace(partial, target)
    return "downloaded"


def write_local_manifest(
    destination: Path, revision: str, files: list[DatasetFile]
) -> None:
    payload = {
        "dataset": DATASET_REPO,
        "revision": revision,
        "source": f"https://huggingface.co/datasets/{DATASET_REPO}",
        "license": "CC-BY-4.0",
        "files": [asdict(item) for item in files],
    }
    manifest_path = destination / "download_manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    destination = args.output_dir.expanduser().resolve()

    print(f"Reading manifest for {DATASET_REPO}@{args.revision} ...")
    available = dataset_manifest(args.revision, args.timeout)
    selected = select_files(available, args.annotations_only, args.max_videos)
    total_size = sum(item.size for item in selected)

    print(f"Destination: {destination}")
    print(f"Selected: {len(selected)} files ({human_size(total_size)})")
    for item in selected:
        print(f"  {item.path} ({human_size(item.size)})")

    if args.dry_run:
        print("Dry run complete; no files were written.")
        return 0

    destination.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    for index, item in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] {item.path} ...", end=" ", flush=True)
        result = download_file(
            item=item,
            destination=destination,
            revision=args.revision,
            timeout=args.timeout,
            force=args.force,
        )
        print(result)
        downloaded += result == "downloaded"
        skipped += result == "skipped"

    write_local_manifest(destination, args.revision, selected)
    print(f"Setup complete: {downloaded} downloaded, {skipped} skipped.")
    print("CaST-Bench is licensed under CC BY 4.0; retain attribution when used.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, urllib.error.URLError, OSError) as error:
        print(f"setup failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
