#!/usr/bin/env python3
"""Check that the HPC setup for the SVT experiments is complete and consistent.

Run from the repository root with any Python 3.7+ (standard library only):

  python3 hpc/doctor.py            # everything; a login node is fine
  python3 hpc/doctor.py --gpu      # on a GPU node: also require CUDA for detectors
  python3 hpc/doctor.py --quick    # files only; skip the slower environment imports

Each line is OK, WARN (works, but worth a look), FAIL (something a job needs is missing or
broken) or SKIP, followed by how to fix it. Exits 1 when anything FAILs.
Paths follow hpc/common.sh and can be overridden the same way: SCRATCH_DIR, HF_HOME, SIF,
SVT_PYTHON.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = os.environ.get("USER") or getpass.getuser()
SCRATCH_DIR = Path(os.environ.get("SCRATCH_DIR", f"/scratch/{USER}"))
HF_HOME = Path(os.environ.get("HF_HOME", SCRATCH_DIR / "hf"))
SIF = Path(os.environ.get("SIF", SCRATCH_DIR / "containers" / "vllm-openai.sif"))
CONTAINER_PYUSER = Path(os.environ.get(
    "CONTAINER_PYUSER", SCRATCH_DIR / "video-understanding-pyuser"))
SVT_PYTHON = Path(os.environ.get(
    "SVT_PYTHON", SCRATCH_DIR / "conda-envs" / "svt-generation" / "bin" / "python"))
AGQA = ROOT / "data" / "agqa"

# Exact sizes of the released files, from the archives' own indexes.
QUESTION_FILES = {"train_balanced.txt": 1527743145, "test_balanced.txt": 789587666}
ACTION_GENOME_FILES = {
    "frame_list.txt": 6064422, "object_bbox_and_relationship.pkl": 135848907,
    "object_classes.txt": 278, "person_bbox.pkl": 156185639, "relationship_classes.txt": 252,
}
CHARADES_VIDEOS = 9848
DEFAULT_LLMS = ("qwen35-4b", "qwen35-9b")  # what hpc/setup.sh downloads
SVT_SCHEMA = "svt.frame_detections.v1"

OK, WARN, FAIL, SKIP = "OK", "WARN", "FAIL", "SKIP"


@dataclass
class Check:
    status: str
    name: str
    detail: str = ""
    fix: str = ""


@dataclass
class Report:
    sections: list = field(default_factory=list)

    def section(self, title: str) -> list:
        checks: list = []
        self.sections.append((title, checks))
        return checks

    @property
    def failed(self) -> bool:
        return any(c.status == FAIL for _, checks in self.sections for c in checks)

    def render(self, color: bool) -> str:
        paint = {OK: "32", WARN: "33", FAIL: "31", SKIP: "90"}
        lines = []
        for title, checks in self.sections:
            lines.append(f"\n== {title}")
            for c in checks:
                tag = f"{c.status:<4}"
                if color:
                    tag = f"\033[{paint[c.status]}m{tag}\033[0m"
                lines.append(f"  {tag} {c.name}" + (f": {c.detail}" if c.detail else ""))
                if c.fix and c.status in (WARN, FAIL):
                    lines.append(f"       -> {c.fix}")
        counts = {s: sum(c.status == s for _, cs in self.sections for c in cs)
                  for s in (OK, WARN, FAIL, SKIP)}
        lines.append("\n" + ", ".join(f"{n} {s}" for s, n in counts.items()))
        return "\n".join(lines)


def run(cmd: list, timeout: int = 600, env: dict | None = None) -> tuple:
    """(returncode, stdout, stderr); returncode 127 if the program is missing."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              env=None if env is None else {**os.environ, **env})
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"{cmd[0]} not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout} s"


def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


def visible_gpus() -> list:
    """GPUs this process can use. nvidia-smi may be installed on nodes without GPUs."""
    code, stdout, _ = run(["nvidia-smi", "-L"], timeout=30)
    return [line.strip() for line in stdout.splitlines() if line.startswith("GPU ")] \
        if code == 0 else []


def container_tool() -> str | None:
    return shutil.which("apptainer") or shutil.which("singularity")


# ---------------------------------------------------------------- repository and cluster
def check_repo(out: list) -> None:
    if not (ROOT / "hpc" / "common.sh").exists() or not (ROOT / "svt_agent").is_dir():
        out.append(Check(FAIL, "repository", f"{ROOT} does not look like the repo root"))
        return
    out.append(Check(OK, "repository", str(ROOT)))
    data = ROOT / "data"
    real = data.resolve() if data.exists() else ROOT.resolve() / "data"
    if str(real).startswith("/scratch/"):
        out.append(Check(OK, "data/ on scratch", str(real)))
    else:
        out.append(Check(WARN, "data/ on scratch", f"{real} is outside /scratch",
                         "the AGQA data is ~35 GB; use the /scratch clone (the job scripts "
                         "refuse otherwise unless ALLOW_NON_SCRATCH=1)"))
    code, branch, _ = run(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"])
    if code == 0:
        code, status, _ = run(["git", "-C", str(ROOT), "status", "-sb", "--porcelain"])
        head = status.splitlines()[0] if status else ""
        behind = re.search(r"behind (\d+)", head)
        dirty = [line for line in status.splitlines()[1:] if not line.startswith("??")]
        detail = f"branch {branch.strip()}" + (f", {len(dirty)} modified files" if dirty else "")
        if behind:
            out.append(Check(WARN, "git", f"{detail}, behind remote by {behind.group(1)}",
                             "git pull"))
        else:
            out.append(Check(OK, "git", detail + " (run git fetch to compare with GitHub)"))
    (ROOT / "logs").exists() or out.append(
        Check(WARN, "logs/", "missing; Slurm cannot write job logs", "mkdir -p logs"))


def check_cache_variables(out: list) -> None:
    """Cache locations exported by the shell are inherited by every job (sbatch exports
    the environment), so a value set for another project silently redirects this one."""
    defaults = {
        "HF_HOME": (SCRATCH_DIR / "hf", "LLM weights; vLLM runs offline, so they must be here"),
        "TORCH_HOME": (ROOT / "data" / "model_cache" / "rtmlib", "pose-model weights"),
        "YOLO_CONFIG_DIR": (ROOT / "data" / "model_cache" / "ultralytics_config",
                            "Ultralytics settings, which decide where CLIP weights go"),
    }
    for name, (default, used_for) in defaults.items():
        value = os.environ.get(name)
        if not value:
            out.append(Check(OK, name, f"not set; using {default}"))
        elif Path(value).expanduser().resolve() == default.resolve():
            out.append(Check(OK, name, value))
        else:
            out.append(Check(WARN, name, f"set by your shell to {value} ({used_for})",
                             f"jobs inherit it; if it belongs to another project, unset it "
                             f"before submitting (unset {name}) or remove it from ~/.bashrc"))


def check_user_site(out: list) -> None:
    """Packages in ~/.local/lib/pythonX.Y are imported by every Python X.Y that has user
    site-packages enabled (conda environments included) and win over its own packages."""
    local = Path.home() / ".local" / "lib"
    found = []
    for site in sorted(local.glob("python3*/site-packages")):
        names = sorted({p.name.split("-")[0].lower() for p in site.glob("*.dist-info")})
        if names:
            found.append(f"{site.parent.name}: {len(names)} packages "
                         f"({', '.join(names[:8])}{', ...' if len(names) > 8 else ''})")
    if found:
        out.append(Check(WARN, "packages in ~/.local", "; ".join(found),
                         "these shadow packages in every environment of that Python version; "
                         "if a project did not put them there on purpose, list them with "
                         "python3.X -m pip list --user and remove with pip uninstall"))
    else:
        out.append(Check(OK, "packages in ~/.local", "none (no cross-project interference)"))
    out.append(Check(OK, "container --user packages", f"go to {CONTAINER_PYUSER}"))


def check_tools(out: list) -> None:
    hints = {"sbatch": "run the doctor on the cluster (login or compute node)",
             "curl": "module load curl", "unzip": "module avail unzip, then module load it",
             "git": "module load git"}
    for tool, why in (("sbatch", "submitting jobs"), ("curl", "downloads"),
                      ("unzip", "unpacking downloads"), ("git", "updates")):
        path = shutil.which(tool)
        out.append(Check(OK if path else FAIL, tool, path or f"not on PATH (needed for {why})",
                         hints[tool] if not path else ""))
    ct = container_tool()
    out.append(Check(OK if ct else FAIL, "apptainer/singularity", ct or "not on PATH",
                     "module load apptainer" if not ct else ""))
    gpus = visible_gpus()
    out.append(Check(OK if gpus else SKIP, "GPU on this node",
                     "; ".join(gpus) if gpus else "none (normal on a login or CPU node)"))
    try:
        usage = shutil.disk_usage(AGQA if AGQA.exists() else ROOT)
        status = OK if usage.free > 50e9 else WARN
        out.append(Check(status, "free space for data", gb(usage.free),
                         "a fresh AGQA run needs about 40 GB" if status == WARN else ""))
    except OSError as error:
        out.append(Check(WARN, "free space for data", str(error)))


# ------------------------------------------------------------- vLLM container and weights
CONTAINER_PROBE = r"""
import importlib, json
out = {}
for name in ("vllm", "openai", "pydantic", "numpy", "PIL", "av", "wandb"):
    try:
        module = importlib.import_module(name)
        out[name] = getattr(module, "__version__", "ok")
    except Exception as error:
        out[name] = "ERROR " + repr(error)[:200]
try:
    import site, sys
    from importlib import metadata
    user_site = site.getusersitepackages()
    others = [p for p in sys.path if p and p != user_site]
    def versions(paths):
        return {(d.metadata["Name"] or "").lower(): d.version
                for d in metadata.distributions(path=paths)}
    mine, base = versions([user_site]), versions(others)
    out["_shadowed"] = sorted(f"{n} {v} over {base[n]}" for n, v in mine.items()
                              if n in base and base[n] != v)
except Exception as error:
    out["_shadowed"] = ["could not check: " + repr(error)[:100]]
print(json.dumps(out))
"""


def check_container(out: list, quick: bool) -> None:
    if not SIF.exists():
        out.append(Check(FAIL, "vLLM container", f"{SIF} missing", "bash hpc/setup.sh"))
        return
    out.append(Check(OK, "vLLM container", f"{SIF} ({gb(SIF.stat().st_size)})"))
    ct = container_tool()
    if quick or not ct:
        out.append(Check(SKIP, "container packages",
                         "--quick" if quick else "no apptainer/singularity"))
        return
    # Same as hpc/common.sh: --user packages live in CONTAINER_PYUSER, not ~/.local.
    prefix = "APPTAINERENV_" if Path(ct).name == "apptainer" else "SINGULARITYENV_"
    bind = ["-B", str(SCRATCH_DIR)] if SCRATCH_DIR.exists() else []
    code, stdout, stderr = run([ct, "exec", *bind, str(SIF), "python3", "-c", CONTAINER_PROBE],
                               env={f"{prefix}PYTHONUSERBASE": str(CONTAINER_PYUSER)})
    try:
        found = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        out.append(Check(FAIL, "container packages", (stderr or stdout).strip()[-300:],
                         "bash hpc/setup.sh"))
        return
    shadowed = found.pop("_shadowed", [])
    if shadowed:
        out.append(Check(FAIL, "container packages overridden", "; ".join(shadowed),
                         f"packages in {CONTAINER_PYUSER} replace the container's own and can "
                         f"break vLLM: rm -rf {CONTAINER_PYUSER} && env -u HF_HOME bash "
                         "hpc/setup.sh"))
    else:
        out.append(Check(OK, "container packages overridden", "none"))
    optional = {"wandb": "only for --wandb-project"}
    for name, version in found.items():
        if version.startswith("ERROR"):
            status = WARN if name in optional else FAIL
            out.append(Check(status, f"container: {name}", version,
                             optional.get(name, "bash hpc/setup.sh")))
        else:
            out.append(Check(OK, f"container: {name}", version))


def llm_presets() -> dict:
    """MODEL_KEY -> HF repo, read from hpc/common.sh so the two never disagree."""
    text = (ROOT / "hpc" / "common.sh").read_text()
    presets = {}
    for key, body in re.findall(r"^\s*([\w.-]+)\)\s*(.*?);;", text, re.M | re.S):
        repo = re.search(r'HF_REPO="(?:\$\{[^:]+:-)?([^"}]+)\}?"', body)
        if repo:
            presets[key] = repo.group(1)
    return presets


def check_llm_weights(out: list) -> None:
    hub = HF_HOME / "hub"
    for key, repo in llm_presets().items():
        snapshots = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
        shards = list(snapshots.glob("*/*.safetensors")) if snapshots.exists() else []
        if shards:
            size = sum(p.stat().st_size for p in shards)
            out.append(Check(OK, f"weights {key}", f"{repo}, {len(shards)} shards, {gb(size)}"))
        elif key in DEFAULT_LLMS:
            out.append(Check(FAIL, f"weights {key}", f"{repo} not in {hub}",
                             "bash hpc/setup.sh (GPU jobs run with HF_HUB_OFFLINE=1)"))
        else:
            out.append(Check(SKIP, f"weights {key}", "not downloaded (optional preset)"))


# ------------------------------------------------------------- SVT detector environment
SVT_PROBE = r"""
import importlib, json
out = {}
for name in ("torch", "torchvision", "ultralytics", "clip", "rtmlib", "onnxruntime", "cv2",
             "tqdm", "gdown"):
    try:
        module = importlib.import_module(name)
        out[name] = getattr(module, "__version__", "ok")
    except Exception as error:
        out[name] = "ERROR " + repr(error)[:200]
try:
    import torch
    out["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    out["torch_cuda_build"] = torch.version.cuda or ""
except Exception:
    out["cuda"] = ""
try:
    import onnxruntime
    out["onnx_providers"] = onnxruntime.get_available_providers()
except Exception:
    out["onnx_providers"] = []
try:
    from importlib import metadata
    names = {(d.metadata["Name"] or "").lower() for d in metadata.distributions()}
    out["onnx_dists"] = [d for d in ("onnxruntime", "onnxruntime-gpu") if d in names]
except Exception:
    out["onnx_dists"] = []
print(json.dumps(out))
"""


def pip_cuda_lib_path() -> str:
    """CUDA/cuDNN library folders shipped by pip wheels, plus the existing path."""
    code, stdout, _ = run([str(SVT_PYTHON), "-c",
                           "import glob, os, sysconfig; print(':'.join(sorted(glob.glob("
                           "os.path.join(sysconfig.get_paths()['purelib'], 'nvidia', '*', "
                           "'lib')))))"], timeout=60)
    dirs = stdout.strip() if code == 0 else ""
    current = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join(part for part in (dirs, current) if part)


def pose_weights_dir() -> Path:
    base = Path(os.environ.get("TORCH_HOME", ROOT / "data" / "model_cache" / "rtmlib"))
    return base / "hub" / "checkpoints"


def check_svt_env(out: list, quick: bool) -> None:
    if not SVT_PYTHON.exists():
        out.append(Check(FAIL, "SVT environment", f"{SVT_PYTHON} missing",
                         "bash hpc/setup_svt_env.sh (on a login node)"))
        return
    out.append(Check(OK, "SVT environment", str(SVT_PYTHON)))
    if quick:
        out.append(Check(SKIP, "SVT packages", "--quick"))
        return
    code, stdout, stderr = run([str(SVT_PYTHON), "-c", SVT_PROBE], timeout=300)
    try:
        found = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        out.append(Check(FAIL, "SVT packages", (stderr or stdout).strip()[-300:],
                         "bash hpc/setup_svt_env.sh"))
        return
    for name in ("torch", "torchvision", "ultralytics", "clip", "rtmlib", "onnxruntime",
                 "cv2", "tqdm", "gdown"):
        version = found.get(name, "ERROR missing")
        if version.startswith("ERROR"):
            fix = ("pip install 'gdown>=5' into the SVT env (Action Genome download only)"
                   if name == "gdown" else "bash hpc/setup_svt_env.sh")
            out.append(Check(WARN if name == "gdown" else FAIL, f"svt: {name}", version, fix))
        else:
            out.append(Check(OK, f"svt: {name}", version))

    dists = found.get("onnx_dists", [])
    if "onnxruntime" in dists and "onnxruntime-gpu" in dists:
        out.append(Check(FAIL, "ONNX Runtime install",
                         "both onnxruntime and onnxruntime-gpu are installed; they overwrite "
                         "each other's files", "bash hpc/setup_svt_env.sh (it repairs this)"))
    elif "onnxruntime-gpu" not in dists:
        out.append(Check(WARN, "ONNX Runtime install", f"GPU build missing ({dists or 'none'})",
                         "bash hpc/setup_svt_env.sh; otherwise pose estimation runs on CPU"))
    else:
        out.append(Check(OK, "ONNX Runtime install", "onnxruntime-gpu only"))

    out.append(Check(OK if found.get("torch_cuda_build") else FAIL, "torch CUDA build",
                     found.get("torch_cuda_build") or "CPU-only torch",
                     "bash hpc/setup_svt_env.sh (installs the CUDA build of torch)"))


def check_detector_weights(out: list) -> None:
    fix = ("source hpc/common.sh && $SCRATCH_DIR/conda-envs/svt-generation/bin/python "
           "hpc/cache_detector_weights.py   (on a login node; GPU nodes may lack internet)")
    yolo = ROOT / "data" / "model_cache" / "ultralytics" / "yolov8s-worldv2.pt"
    out.append(Check(OK if yolo.exists() else FAIL, "YOLO-World weights",
                     str(yolo) if yolo.exists() else f"{yolo} missing", fix))
    pose_dir = Path(os.environ.get("TORCH_HOME", ROOT / "data" / "model_cache" / "rtmlib"))
    onnx = list((pose_dir / "hub" / "checkpoints").glob("*.onnx"))
    out.append(Check(OK if len(onnx) >= 2 else FAIL, "RTMPose + person detector weights",
                     f"{len(onnx)} ONNX files in {pose_dir / 'hub' / 'checkpoints'}", fix))

    # YOLO-World's CLIP text encoder goes to <weights_dir>/clip, where weights_dir comes
    # from this project's Ultralytics settings (YOLO_CONFIG_DIR, set by hpc/common.sh).
    config_dir = Path(os.environ.get(
        "YOLO_CONFIG_DIR", ROOT / "data" / "model_cache" / "ultralytics_config"))
    settings = config_dir / "Ultralytics" / "settings.json"
    try:
        weights_dir = Path(json.loads(settings.read_text())["weights_dir"])
    except (OSError, ValueError, KeyError):
        out.append(Check(FAIL, "project Ultralytics settings", f"{settings} missing", fix))
        return
    expected = ROOT / "data" / "model_cache" / "ultralytics"
    out.append(Check(OK if weights_dir == expected else WARN, "project Ultralytics settings",
                     f"weights_dir = {weights_dir}",
                     "" if weights_dir == expected else fix))
    clip = sorted(p.name for p in (weights_dir / "clip").glob("*.pt"))
    out.append(Check(OK if clip else FAIL, "CLIP text encoder (YOLO-World)",
                     ", ".join(clip) if clip else f"nothing in {weights_dir / 'clip'}", fix))


# ----------------------------------------------------------------- work that needs the GPU
SVT_GPU_PROBE = r"""
import json, os
out = {}
try:  # PyTorch: YOLO-World and its CLIP text encoder
    import torch
    x = torch.randn(512, 512, device="cuda")
    float((x @ x).sum())  # a real kernel: catches driver/CUDA and GPU-architecture mismatches
    out["torch"] = "ok on " + torch.cuda.get_device_name(0)
except Exception as error:
    out["torch"] = "ERROR " + repr(error)[:300]
weights = os.environ.get("DOCTOR_YOLO")
if weights:  # object detection, the way the generator runs it (device 0)
    try:
        import numpy as np
        from ultralytics import YOLOWorld
        model = YOLOWorld(weights)
        model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=0, verbose=False)
        # predict() runs a copy of the network held by the predictor; check that one
        backend = model.predictor.model
        device = getattr(backend, "device", None)
        if device is None:
            device = next(backend.parameters()).device
        out["yolo"] = torch.device(device).type
    except Exception as error:
        out["yolo"] = "ERROR " + repr(error)[:300]
for path in filter(None, os.environ.get("DOCTOR_ONNX_MODELS", "").split(os.pathsep)):
    try:  # pose: person detector + RTMPose, opened as rtmlib opens them
        import onnxruntime
        session = onnxruntime.InferenceSession(
            path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        out["onnx:" + os.path.basename(path)] = session.get_providers()[0]
    except Exception as error:
        out["onnx:" + os.path.basename(path)] = "ERROR " + repr(error)[:300]
print(json.dumps(out))
"""

CONTAINER_GPU_PROBE = r"""
import json
try:  # vLLM serves the planner and verifier through PyTorch on the GPU
    import torch
    x = torch.randn(512, 512, device="cuda")
    float((x @ x).sum())
    print(json.dumps({"torch": "ok on " + torch.cuda.get_device_name(0)}))
except Exception as error:
    print(json.dumps({"torch": "ERROR " + repr(error)[:300]}))
"""

GPU_JOB_HINT = ("submit from the repo on scratch: sbatch --account=csci_ga_2271-2026fa "
                "--partition=c12m85-a100-1 --gres=gpu:a100:1 --time=00:15:00 "
                "--output=logs/doctor_gpu_%j.out --wrap 'python3 hpc/doctor.py --gpu'")


def last_json(stdout: str) -> dict | None:
    try:
        return json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def check_gpu_execution(out: list, gpu: bool) -> None:
    """Run a little of every GPU workload and check it really stays on the GPU."""
    if not gpu:
        out.append(Check(SKIP, "GPU workloads", "only tested with --gpu, on a GPU node"))
        return
    gpus = visible_gpus()
    if not gpus:
        out.append(Check(FAIL, "GPU workloads", "--gpu given, but this node has no GPU",
                         GPU_JOB_HINT))
        return
    out.append(Check(OK, "GPU", "; ".join(gpus)))

    # SVT generation: same library path and Ultralytics settings as hpc/agqa_svt.sbatch
    if SVT_PYTHON.exists():
        yolo = ROOT / "data" / "model_cache" / "ultralytics" / "yolov8s-worldv2.pt"
        onnx = sorted(pose_weights_dir().glob("*.onnx"))
        env = {"LD_LIBRARY_PATH": pip_cuda_lib_path(),
               "YOLO_CONFIG_DIR": os.environ.get(
                   "YOLO_CONFIG_DIR", str(ROOT / "data" / "model_cache" / "ultralytics_config")),
               "DOCTOR_YOLO": str(yolo) if yolo.exists() else "",
               "DOCTOR_ONNX_MODELS": os.pathsep.join(map(str, onnx))}
        code, stdout, stderr = run([str(SVT_PYTHON), "-c", SVT_GPU_PROBE], timeout=600, env=env)
        found = last_json(stdout)
        if found is None:
            out.append(Check(FAIL, "SVT GPU probe", (stderr or stdout).strip()[-300:]))
        else:
            torch_ok = not found["torch"].startswith("ERROR")
            out.append(Check(OK if torch_ok else FAIL, "SVT env PyTorch on GPU", found["torch"],
                             "reinstall torch for this cluster's driver in the SVT env"))
            if "yolo" not in found:
                out.append(Check(FAIL, "YOLO-World on GPU", "not tested: weights not cached",
                                 "python hpc/cache_detector_weights.py (see the weights section)"))
            else:
                on_gpu = found["yolo"] == "cuda"
                out.append(Check(OK if on_gpu else FAIL, "YOLO-World on GPU",
                                 "ran one frame on cuda" if on_gpu else found["yolo"],
                                 "see the PyTorch line above"))
            missing = sorted(set(re.findall(r"error: (\S+?): cannot open shared object file",
                                            stderr)))
            onnx_results = {k[5:]: v for k, v in found.items() if k.startswith("onnx:")}
            if not onnx_results:
                out.append(Check(FAIL, "pose models on GPU", "not tested: no cached ONNX models",
                                 "python hpc/cache_detector_weights.py"))
            for name, provider in onnx_results.items():
                on_gpu = provider == "CUDAExecutionProvider"
                why = f" (could not load {', '.join(missing)})" if missing else ""
                fix = ("pip install 'nvidia-curand>=10.4,<11' into the SVT env (for CUDA 13 "
                       "torch; nvidia-curand-cu12 for CUDA 12)"
                       if any(lib.startswith("libcurand") for lib in missing) else
                       "ONNX Runtime cannot load CUDA/cuDNN: hpc/common.sh use_pip_cuda_libs "
                       "must find site-packages/nvidia/*/lib, and onnxruntime-gpu must target "
                       "torch's CUDA major version")
                out.append(Check(OK if on_gpu else FAIL, f"pose model {name} on GPU",
                                 provider if on_gpu else f"fell back to {provider}{why}",
                                 fix))

    # vLLM container: started with --nv, as start_vllm does
    ct = container_tool()
    if SIF.exists() and ct:
        bind = ["-B", str(SCRATCH_DIR)] if SCRATCH_DIR.exists() else []
        code, stdout, stderr = run([ct, "exec", "--nv", *bind, str(SIF), "python3", "-c",
                                    CONTAINER_GPU_PROBE], timeout=300)
        found = last_json(stdout)
        result = found["torch"] if found else (stderr or stdout).strip()[-300:]
        ok = bool(found) and not result.startswith("ERROR")
        out.append(Check(OK if ok else FAIL, "vLLM container PyTorch on GPU", result,
                         "the container cannot use the GPU: check --nv and that the node's "
                         "driver supports the container's CUDA version"))


# ------------------------------------------------------------------------- AGQA data
def check_downloads(out: list) -> None:
    videos = AGQA / "videos"
    n_videos = len(list(videos.glob("*.mp4"))) if videos.exists() else 0
    marker = (videos / ".download_complete").exists()
    if marker and n_videos >= CHARADES_VIDEOS:
        out.append(Check(OK, "Charades videos", f"{n_videos} mp4 in {videos}"))
    elif n_videos:
        out.append(Check(WARN, "Charades videos", f"{n_videos} of {CHARADES_VIDEOS}, "
                         "download not finished", "wait for, or rerun, "
                         "sbatch hpc/agqa_download.sbatch videos"))
    else:
        out.append(Check(FAIL, "Charades videos", f"none in {videos}",
                         "sbatch hpc/agqa_download.sbatch videos"))

    parts = list((AGQA / "downloads").glob("*.part*")) if (AGQA / "downloads").exists() else []
    if parts:
        done = sum(p.stat().st_size for p in parts)
        out.append(Check(WARN, "video download in progress",
                         f"{len(parts)} part files, {gb(done)} so far",
                         "if no agqa-download job is running, rerun it to resume"))

    for name, size in QUESTION_FILES.items():
        path = AGQA / "questions" / name
        actual = path.stat().st_size if path.exists() else None
        if actual == size:
            out.append(Check(OK, f"questions {name}", gb(size)))
        else:
            out.append(Check(FAIL, f"questions {name}",
                             "missing" if actual is None else f"{actual} bytes, expected {size}",
                             "rm -rf data/agqa/questions; sbatch hpc/agqa_download.sbatch "
                             "questions"))

    vocab = AGQA / "questions" / "answer_vocabulary.json"
    try:
        groups = json.loads(vocab.read_text()).get("groups", {})
        out.append(Check(OK if groups else FAIL, "answer vocabulary",
                         f"{len(groups)} groups", "" if groups else f"delete {vocab} and rerun "
                         "sbatch hpc/agqa_select.sbatch"))
    except FileNotFoundError:
        out.append(Check(WARN, "answer vocabulary", "not built yet",
                         "sbatch hpc/agqa_select.sbatch (eval_agqa also builds it)"))
    except (OSError, ValueError) as error:
        out.append(Check(FAIL, "answer vocabulary", str(error),
                         f"delete {vocab} and rerun sbatch hpc/agqa_select.sbatch"))

    genome = AGQA / "action_genome"
    wrong = [name for name, size in ACTION_GENOME_FILES.items()
             if not (genome / name).exists() or (genome / name).stat().st_size != size]
    if not wrong:
        out.append(Check(OK, "Action Genome annotations", f"5 files in {genome}"))
    else:
        out.append(Check(WARN, "Action Genome annotations",
                         f"missing or wrong size: {', '.join(wrong)}",
                         "sbatch hpc/agqa_download.sbatch action_genome (not needed for SVTs)"))


def svt_complete(path: Path) -> bool:
    """Same rule as experiments.svt_generation.pipeline.is_complete_svt."""
    try:
        with path.open(encoding="utf-8") as stream:
            meta = json.loads(stream.readline()).get("_meta", {})
    except (OSError, ValueError, AttributeError):
        return False
    return (meta.get("schema_version") == SVT_SCHEMA and meta.get("tracked") is False
            and meta.get("complete") is True)


def check_svts(out: list) -> None:
    listing = AGQA / "svt_videos.txt"
    if not listing.exists():
        out.append(Check(SKIP, "SVT video list", "not created yet",
                         "sbatch hpc/agqa_select.sbatch (or bash hpc/prepare_agqa.sh)"))
        return
    listed = listing.read_text().split()
    absent = [v for v in listed if not (AGQA / "videos" / f"{v}.mp4").exists()]
    out.append(Check(FAIL if absent else OK, "SVT video list",
                     f"{len(listed)} videos" + (f"; {len(absent)} have no mp4, e.g. "
                                                f"{absent[0]}" if absent else ""),
                     "rerun sbatch hpc/agqa_select.sbatch after the video download"
                     if absent else ""))
    svt_dir = AGQA / "svt"
    done = [v for v in listed if svt_complete(svt_dir / f"{v}.svt.jsonl")]
    missing = len(listed) - len(done)
    out.append(Check(OK if not missing else WARN, "SVTs", f"{len(done)} / {len(listed)} complete",
                     "" if not missing else "if no agqa-svt jobs are running: "
                     "bash hpc/prepare_agqa.sh with SKIP_DOWNLOAD=1 resumes"))
    if done:
        sizes = [(svt_dir / f"{v}.svt.jsonl").stat().st_size for v in done]
        out.append(Check(OK, "SVT size", f"{gb(sum(sizes))} total, "
                         f"{sum(sizes) / len(sizes) / 1e6:.1f} MB per video"))
    failures = svt_dir / "failures.jsonl"
    if failures.exists():
        lines = failures.read_text().splitlines()
        if lines:
            last = json.loads(lines[-1]).get("error", "")[:160]
            out.append(Check(WARN, "SVT failures", f"{len(lines)} logged; latest: {last}",
                             f"see {failures}"))
    stale = list(svt_dir.glob(".*.part")) if svt_dir.exists() else []
    if stale:
        out.append(Check(WARN, "unfinished SVT files", f"{len(stale)} .part files",
                         "normal while jobs run; otherwise they are leftovers and safe to delete"))


def check_jobs(out: list) -> None:
    code, stdout, _ = run(["squeue", "-u", USER, "-h", "-o", "%i %j %T"], timeout=30)
    if code != 0:
        out.append(Check(SKIP, "Slurm jobs", "squeue unavailable"))
        return
    agqa = [line for line in stdout.splitlines() if " agqa-" in line]
    out.append(Check(OK, "AGQA jobs in the queue",
                     "; ".join(agqa) if agqa else "none (results above are final)"))


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", action="store_true",
                        help="require CUDA for the detectors (run on a GPU node)")
    parser.add_argument("--quick", action="store_true",
                        help="skip importing packages inside the container and SVT env")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)

    report = Report()
    check_repo(report.section("Repository"))
    check_tools(report.section("Cluster tools and disk"))
    check_cache_variables(report.section("Cache locations from your shell"))
    check_user_site(report.section("Shared Python packages"))
    check_container(report.section("vLLM container (planner / verifier)"), args.quick)
    check_llm_weights(report.section(f"LLM weights in {HF_HOME}"))
    check_svt_env(report.section("SVT generation environment"), args.quick)
    check_detector_weights(report.section("Detector weights (needed offline on GPU nodes)"))
    check_gpu_execution(report.section("Work that must run on the GPU (--gpu)"), args.gpu)
    check_downloads(report.section(f"AGQA downloads in {AGQA}"))
    check_svts(report.section("SVTs"))
    check_jobs(report.section("Slurm"))
    print(report.render(color=sys.stdout.isatty() and not args.no_color))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
