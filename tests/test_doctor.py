import importlib.util
import json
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


def test_cache_variable_from_another_project_warns(doctor, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "other-project" / "hf"))
    monkeypatch.delenv("TORCH_HOME", raising=False)
    out = []
    doctor.check_cache_variables(out)
    statuses = {check.name: check.status for check in out}
    assert statuses["HF_HOME"] == "WARN" and statuses["TORCH_HOME"] == "OK"


def test_gpu_flag_without_a_gpu_fails_clearly(doctor, monkeypatch):
    monkeypatch.setattr(doctor, "visible_gpus", lambda: [])
    monkeypatch.setattr(doctor, "SVT_PYTHON", Path(sys.executable))
    monkeypatch.setattr(doctor, "run", lambda cmd, timeout=600, env=None: (0, json.dumps({}), ""))
    out = []
    doctor.check_svt_env(out, quick=False, gpu=True)
    cuda = next(check for check in out if check.name == "CUDA for detectors")
    assert cuda.status == "FAIL" and "no GPU" in cuda.detail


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
    monkeypatch.delenv("TORCH_HOME", raising=False)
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


@pytest.mark.parametrize("providers, status", [
    (["CUDAExecutionProvider", "CPUExecutionProvider"], "OK"),
    (["CPUExecutionProvider"], "FAIL"),
])
def test_gpu_check_opens_a_pose_model(doctor, monkeypatch, tmp_path, providers, status):
    _sized(tmp_path / "hub" / "checkpoints" / "pose.onnx", 10)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setattr(doctor, "visible_gpus", lambda: ["GPU 0: A100"])
    monkeypatch.setattr(doctor, "SVT_PYTHON", Path(sys.executable))
    seen = {}

    def fake_run(cmd, timeout=600, env=None):
        if env and "DOCTOR_ONNX_MODEL" in env:
            seen.update(env)
            return 0, json.dumps({"cuda": "A100", "ort_session": providers}), ""
        return 0, "", ""

    monkeypatch.setattr(doctor, "run", fake_run)
    out = []
    doctor.check_svt_env(out, quick=False, gpu=True)
    check = next(c for c in out if c.name == "ONNX Runtime CUDA (pose)")
    assert check.status == status
    assert seen["DOCTOR_ONNX_MODEL"].endswith("pose.onnx") and "LD_LIBRARY_PATH" in seen
