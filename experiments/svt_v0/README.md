# SVT v0 Experiment

This directory contains the first experimental Structured Video Trace pipeline.
The implementation will begin with frame decoding, object detection, tracking,
and JSONL trace generation against the CaST-Bench v1 benchmark.

## Dataset setup

The setup script downloads the public CaST-Bench release from its official
Hugging Face repository. It uses only the Python standard library.

Preview the complete download:

```bash
python3 scripts/setup.py --dry-run
```

Download a small five-video subset for development:

```bash
python3 scripts/setup.py --max-videos 5
```

Download the complete release:

```bash
python3 scripts/setup.py
```

By default, files are stored under `data/cast_bench/`. Existing files with the
expected size are skipped. Use `--force` to download them again or
`--output-dir PATH` to choose another location.

CaST-Bench is distributed under the CC BY 4.0 license. Retain the dataset's
attribution when using or redistributing it.
