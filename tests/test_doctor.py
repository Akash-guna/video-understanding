import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def doctor(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("doctor", ROOT / "hpc" / "doctor.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "doctor", module)  # dataclasses look the module up
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "AGQA", tmp_path / "agqa")
    monkeypatch.setattr(module, "CHARADES_VIDEOS", 3)
    return module


def _sized(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:  # sparse: exact size without writing the bytes
        stream.truncate(size)


def _complete_downloads(doctor) -> Path:
    agqa = doctor.AGQA
    for video in ("AAAAA", "BBBBB", "CCCCC"):
        _sized(agqa / "videos" / f"{video}.mp4", 10)
    (agqa / "videos" / ".download_complete").write_text("3 files")
    for name, size in doctor.QUESTION_FILES.items():
        _sized(agqa / "questions" / name, size)
    (agqa / "questions" / "answer_vocabulary.json").write_text(
        json.dumps({"groups": {"open": ["bag"]}}))
    for name, size in doctor.ACTION_GENOME_FILES.items():
        _sized(agqa / "action_genome" / name, size)
    return agqa


def _statuses(checks):
    return {check.name: check.status for check in checks}


def test_complete_downloads_pass(doctor):
    _complete_downloads(doctor)
    out = []
    doctor.check_downloads(out)
    assert set(_statuses(out).values()) == {"OK"}, out


def test_truncated_question_file_fails(doctor):
    agqa = _complete_downloads(doctor)
    _sized(agqa / "questions" / "test_balanced.txt", 1000)
    out = []
    doctor.check_downloads(out)
    assert _statuses(out)["questions test_balanced.txt"] == "FAIL"


def test_partial_video_download_is_reported(doctor):
    agqa = _complete_downloads(doctor)
    (agqa / "videos" / ".download_complete").unlink()
    _sized(agqa / "downloads" / "Charades_v1_480.zip.part0", 500)
    out = []
    doctor.check_downloads(out)
    statuses = _statuses(out)
    assert statuses["video download in progress"] == "WARN"


def test_svt_progress_counts_only_complete_files(doctor):
    agqa = _complete_downloads(doctor)
    (agqa / "svt_videos.txt").write_text("AAAAA\nBBBBB\n")
    meta = {"_meta": {"schema_version": doctor.SVT_SCHEMA, "tracked": False, "complete": True}}
    (agqa / "svt").mkdir()
    (agqa / "svt" / "AAAAA.svt.jsonl").write_text(json.dumps(meta) + "\n")
    meta["_meta"]["complete"] = False
    (agqa / "svt" / "BBBBB.svt.jsonl").write_text(json.dumps(meta) + "\n")
    out = []
    doctor.check_svts(out)
    svts = next(check for check in out if check.name == "SVTs")
    assert svts.status == "WARN" and svts.detail.startswith("1 / 2")


def test_svt_rule_matches_the_generator(doctor, tmp_path):
    from experiments.svt_generation.pipeline import SCHEMA_VERSION, is_complete_svt

    assert doctor.SVT_SCHEMA == SCHEMA_VERSION
    path = tmp_path / "x.svt.jsonl"
    for complete in (True, False):
        path.write_text(json.dumps({"_meta": {"schema_version": SCHEMA_VERSION,
                                              "tracked": False, "complete": complete}}) + "\n")
        assert doctor.svt_complete(path) == is_complete_svt(path)


def test_llm_presets_come_from_common_sh(doctor):
    presets = doctor.llm_presets()
    assert presets["qwen35-4b"] == "Qwen/Qwen3.5-4B"
    assert set(doctor.DEFAULT_LLMS) <= set(presets)


def test_cache_variables_from_another_project_are_ignored(doctor, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "other-project" / "hf"))
    out = []
    doctor.check_cache_variables(out)
    hf = next(check for check in out if check.name == "HF_HOME")
    assert hf.status == "OK" and "ignored" in hf.detail
    assert str(doctor.HF_HOME) in hf.detail

def test_gpu_flag_without_a_gpu_fails_clearly(doctor, monkeypatch):
    monkeypatch.setattr(doctor, "visible_gpus", lambda: [])
    out = []
    doctor.check_gpu_execution(out, gpu=True)
    assert out[0].status == "FAIL" and "no GPU" in out[0].detail and "sbatch" in out[0].fix

def test_user_site_packages_are_reported(doctor, monkeypatch, tmp_path):
    monkeypatch.setattr(doctor.Path, "home", lambda: tmp_path)
    out = []
    doctor.check_user_site(out)
    assert out[0].status == "OK"
    (tmp_path / ".local/lib/python3.12/site-packages/protobuf-5.0.dist-info").mkdir(parents=True)
    out = []
    doctor.check_user_site(out)
    assert out[0].status == "WARN" and "protobuf" in out[0].detail


def test_clip_is_found_through_project_ultralytics_settings(doctor, monkeypatch, tmp_path):
    root = tmp_path / "repo"
    monkeypatch.setattr(doctor, "ROOT", root)
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    monkeypatch.setattr(doctor, "TORCH_HOME", root / "data/model_cache/rtmlib")
    out = []
    doctor.check_detector_weights(out)
    assert {c.name: c.status for c in out}["project Ultralytics settings"] == "FAIL"

    weights = root / "data/model_cache/ultralytics"
    settings = root / "data/model_cache/ultralytics_config/Ultralytics/settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"weights_dir": str(weights)}))
    _sized(weights / "clip" / "ViT-B-32.pt", 10)
    out = []
    doctor.check_detector_weights(out)
    statuses = {c.name: c.status for c in out}
    assert statuses["project Ultralytics settings"] == "OK"
    assert statuses["CLIP text encoder (YOLO-World)"] == "OK"


@pytest.mark.parametrize("probe, expected", [
    ({"torch": "ok on A100", "yolo": "cuda", "onnx:det.onnx": "CUDAExecutionProvider",
      "onnx:pose.onnx": "CUDAExecutionProvider"},
     {"SVT env PyTorch on GPU": "OK", "YOLO-World on GPU": "OK",
      "pose model det.onnx on GPU": "OK", "pose model pose.onnx on GPU": "OK"}),
    ({"torch": "ok on A100", "yolo": "cpu", "onnx:det.onnx": "CPUExecutionProvider",
      "onnx:pose.onnx": "CUDAExecutionProvider"},
     {"YOLO-World on GPU": "FAIL", "pose model det.onnx on GPU": "FAIL",
      "pose model pose.onnx on GPU": "OK"}),
    ({"torch": "ERROR RuntimeError('no kernel image')"},
     {"SVT env PyTorch on GPU": "FAIL", "YOLO-World on GPU": "FAIL"}),
])
def test_gpu_workloads_are_checked_individually(doctor, monkeypatch, tmp_path, probe, expected):
    for name in ("det.onnx", "pose.onnx"):
        _sized(tmp_path / "hub" / "checkpoints" / name, 10)
    monkeypatch.setattr(doctor, "TORCH_HOME", tmp_path)
    monkeypatch.setattr(doctor, "visible_gpus", lambda: ["GPU 0: A100"])
    monkeypatch.setattr(doctor, "SVT_PYTHON", Path(sys.executable))
    monkeypatch.setattr(doctor, "container_tool", lambda: None)
    seen = {}

    def fake_run(cmd, timeout=600, env=None):
        if env and "DOCTOR_ONNX_MODELS" in env:
            seen.update(env)
            return 0, json.dumps(probe), ""
        return 0, "", ""

    monkeypatch.setattr(doctor, "run", fake_run)
    out = []
    doctor.check_gpu_execution(out, gpu=True)
    statuses = {c.name: c.status for c in out}
    for name, status in expected.items():
        assert statuses[name] == status, (name, out)
    assert len(seen["DOCTOR_ONNX_MODELS"].split(os.pathsep)) == 2
    assert "LD_LIBRARY_PATH" in seen and "YOLO_CONFIG_DIR" in seen


def test_container_gpu_probe_uses_nv(doctor, monkeypatch, tmp_path):
    sif = tmp_path / "vllm.sif"
    sif.write_bytes(b"")
    monkeypatch.setattr(doctor, "SIF", sif)
    monkeypatch.setattr(doctor, "SVT_PYTHON", tmp_path / "missing-python")
    monkeypatch.setattr(doctor, "visible_gpus", lambda: ["GPU 0: A100"])
    monkeypatch.setattr(doctor, "container_tool", lambda: "/usr/bin/singularity")
    calls = []

    def fake_run(cmd, timeout=600, env=None):
        calls.append(cmd)
        return 0, json.dumps({"torch": "ok on A100"}), ""

    monkeypatch.setattr(doctor, "run", fake_run)
    out = []
    doctor.check_gpu_execution(out, gpu=True)
    assert "--nv" in calls[-1]
    assert {c.name: c.status for c in out}["vLLM container PyTorch on GPU"] == "OK"


def test_pose_fallback_names_the_missing_library(doctor, monkeypatch, tmp_path):
    _sized(tmp_path / "hub" / "checkpoints" / "pose.onnx", 10)
    monkeypatch.setattr(doctor, "TORCH_HOME", tmp_path)
    monkeypatch.setattr(doctor, "visible_gpus", lambda: ["GPU 0: A100"])
    monkeypatch.setattr(doctor, "SVT_PYTHON", Path(sys.executable))
    monkeypatch.setattr(doctor, "container_tool", lambda: None)
    stderr = ("[E:onnxruntime] Failed to load library .../libonnxruntime_providers_cuda.so "
              "with error: libcurand.so.10: cannot open shared object file: No such file")

    def fake_run(cmd, timeout=600, env=None):
        if env and "DOCTOR_ONNX_MODELS" in env:
            probe = {"torch": "ok", "yolo": "cuda", "onnx:pose.onnx": "CPUExecutionProvider"}
            return 0, json.dumps(probe), stderr
        return 0, "", ""

    monkeypatch.setattr(doctor, "run", fake_run)
    out = []
    doctor.check_gpu_execution(out, gpu=True)
    pose = next(c for c in out if c.name == "pose model pose.onnx on GPU")
    assert pose.status == "FAIL" and "libcurand.so.10" in pose.detail
    assert "nvidia-curand" in pose.fix
