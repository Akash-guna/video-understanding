import json

from svt_agent.eval_agqa import select_video_ids
from svt_agent.prepare_agqa import main


def _layout(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    for video_id in ("AAAAA", "BBBBB", "CCCCC", "DDDDD"):
        (videos / f"{video_id}.mp4").write_bytes(b"")
    questions = tmp_path / "questions"
    questions.mkdir()
    test = {f"{v}-1": {"video_id": v, "question": "Q?", "answer": "yes"}
            for v in ("AAAAA", "CCCCC", "DDDDD", "ZZZZZ")}  # ZZZZZ was never downloaded
    (questions / "test_balanced.txt").write_text(json.dumps(test))
    train = {"T-1": {"video_id": "T", "question": "Q?", "answer": "bag",
                     "ans_type": "open", "semantic": "object"}}
    (questions / "train_balanced.txt").write_text(json.dumps(train))
    return [
        "--video-dir", str(videos),
        "--question-file", str(questions / "test_balanced.txt"),
        "--train-question-file", str(questions / "train_balanced.txt"),
        "--answer-vocab-file", str(questions / "answer_vocabulary.json"),
    ], questions


def test_test_scope_lists_downloaded_videos_that_have_test_questions(tmp_path):
    args, questions = _layout(tmp_path)
    out = tmp_path / "list.txt"
    assert main([*args, "--out", str(out)]) == 0
    assert out.read_text().split() == ["AAAAA", "CCCCC", "DDDDD"]
    vocab = json.loads((questions / "answer_vocabulary.json").read_text())
    assert vocab["groups"]["open"] == ["bag"]


def test_sample_matches_eval_selection(tmp_path):
    args, _ = _layout(tmp_path)
    out = tmp_path / "list.txt"
    main([*args, "--out", str(out), "--max-videos", "2", "--seed", "7", "--skip-vocab"])
    expected = sorted(select_video_ids(["AAAAA", "CCCCC", "DDDDD"], 7, 2))
    assert out.read_text().split() == expected


def test_all_scope_lists_every_downloaded_video(tmp_path):
    args, _ = _layout(tmp_path)
    out = tmp_path / "list.txt"
    main([*args, "--out", str(out), "--scope", "all", "--skip-vocab"])
    assert out.read_text().split() == ["AAAAA", "BBBBB", "CCCCC", "DDDDD"]
