import json
import sys
from types import SimpleNamespace

from svt_agent.eval_agqa import (
    WANDB_TABLE_COLUMNS,
    answer_choices_for_question,
    answer_scores,
    build_answer_vocabulary,
    iter_question_records,
    log_to_wandb,
    match_label,
    read_env_file,
    sample_questions,
    select_video_ids,
    video_ids_with_questions,
    wandb_table_rows,
)


def test_streams_large_style_top_level_object(tmp_path):
    path = tmp_path / "questions.json"
    data = {
        "A-1": {"video_id": "A", "question": "Q1?", "answer": "yes"},
        "B-1": {"video_id": "B", "question": "Q2?", "answer": "bag"},
    }
    path.write_text(json.dumps(data))
    assert dict(iter_question_records(path)) == data


def test_video_and_question_sampling_is_deterministic(tmp_path):
    path = tmp_path / "questions.json"
    data = {
        f"A-{i}": {"video_id": "A", "question": f"Q{i}?", "answer": str(i)}
        for i in range(10)
    }
    data.update({
        f"B-{i}": {"video_id": "B", "question": f"B{i}?", "answer": str(i)}
        for i in range(10)
    })
    path.write_text(json.dumps(data))
    ids1 = select_video_ids(["A", "B", "C"], 17, 2)
    ids2 = select_video_ids(["A", "B", "C"], 17, 2)
    assert ids1 == ids2
    first = sample_questions(path, ids1, 2, 17)
    second = sample_questions(path, ids2, 2, 17)
    assert [item["question_id"] for item in first] == [item["question_id"] for item in second]
    assert len(first) == 4


def test_filters_eligible_videos_to_question_split(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({
        "A-1": {"video_id": "A", "question": "Q?", "answer": "yes"},
        "C-1": {"video_id": "C", "question": "Q?", "answer": "no"},
    }))
    assert video_ids_with_questions(path, ["A", "B"]) == ["A"]


def test_relaxed_answer_matching():
    assert answer_scores("The person held a black shoe.", "shoe") == {
        "exact_match": False,
        "relaxed_match": True,
    }
    assert answer_scores("Yes, they did.", "yes")["relaxed_match"]
    assert not answer_scores("No, they did not.", "yes")["relaxed_match"]


def test_match_label_prefers_exact_then_relaxed():
    assert match_label({"correct": True}) == "exact"
    assert match_label({"correct": False, "legacy_relaxed_match": True}) == "no_match"
    assert match_label({"correct": False}) == "no_match"


def test_builds_grouped_answer_vocabulary_from_training_split(tmp_path):
    path = tmp_path / "train.json"
    path.write_text(json.dumps({
        "q1": {"answer": "yes", "ans_type": "binary", "semantic": "object"},
        "q2": {"answer": "no", "ans_type": "binary", "semantic": "object"},
        "q3": {"answer": "bag", "ans_type": "open", "semantic": "object"},
        "q4": {"answer": "shoe", "ans_type": "open", "semantic": "object"},
        "q5": {"answer": "holding", "ans_type": "open", "semantic": "relation"},
    }))
    vocabulary = build_answer_vocabulary(path)
    assert vocabulary["binary:object"] == ["no", "yes"]
    assert vocabulary["open:object"] == ["bag", "shoe"]
    assert answer_choices_for_question(
        vocabulary, {"ans_type": "open", "semantic": "object"}
    ) == ["bag", "shoe"]


def test_reads_wandb_key_from_env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# local secrets\nexport WANDB_API_KEY='secret-key'\nWANDB_ENTITY=team-name\n"
    )
    assert read_env_file(path) == {
        "WANDB_API_KEY": "secret-key",
        "WANDB_ENTITY": "team-name",
    }


def test_builds_separate_wandb_rows():
    records = [{
        "question_id": "q1",
        "video_id": "v1",
        "question": "What happened?",
        "gold_answer": "bag",
        "svt": {"raw_answer": "bag", "predicted_answer": "bag",
                "correct": True, "total_tokens": 10},
        "video_only": {"raw_answer": "shoe", "predicted_answer": "shoe",
                       "correct": False, "total_tokens": 20},
    }]
    svt_row = dict(zip(WANDB_TABLE_COLUMNS, wandb_table_rows(records, "svt")[0]))
    video_row = dict(
        zip(WANDB_TABLE_COLUMNS, wandb_table_rows(records, "video_only")[0])
    )
    assert svt_row["predicted_answer"] == "bag"
    assert svt_row["correct"] is True
    assert svt_row["total_tokens"] == 10
    assert video_row["predicted_answer"] == "shoe"
    assert video_row["total_tokens"] == 20


def test_logs_two_wandb_tables_and_reuses_run_id(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("WANDB_API_KEY=test-key\n")
    records = [{
        "question_id": "q1", "video_id": "v1", "question": "Q?",
        "gold_answer": "yes", "svt": {"answer": "yes"},
        "video_only": {"answer": "no"},
    }]
    summary = {
        "config": {"seed": 42}, "questions_completed": 1, "videos_completed": 1,
        "svt": {"total_tokens": 10}, "video_only": {"total_tokens": 20},
        "mean_savings": {"tokens_saved_by_svt": 10}, "benchmark_wall_s": 1.5,
    }
    calls = {"login": [], "init": [], "logs": [], "artifacts": [], "finished": 0}

    class FakeRun:
        id = "stable-id"
        url = "https://wandb.example/run/stable-id"

        def log(self, value):
            calls["logs"].append(value)

        def log_artifact(self, artifact):
            calls["artifacts"].append(artifact)

        def finish(self):
            calls["finished"] += 1

    class FakeArtifact:
        def __init__(self, name, type):
            self.name, self.type, self.directory = name, type, None

        def add_dir(self, directory):
            self.directory = directory

    fake_wandb = SimpleNamespace(
        login=lambda **kwargs: calls["login"].append(kwargs),
        init=lambda **kwargs: calls["init"].append(kwargs) or FakeRun(),
        Table=lambda **kwargs: kwargs,
        Artifact=FakeArtifact,
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr("svt_agent.eval_agqa.secrets.token_hex", lambda _: "stable-id")

    url = log_to_wandb(
        records, summary, tmp_path, project="svt-rag", entity=None,
        run_name="test", env_file=env_file,
    )

    assert url == "https://wandb.example/run/stable-id"
    assert calls["login"] == [{"key": "test-key"}]
    assert calls["init"][0]["id"] == "stable-id"
    assert calls["init"][0]["resume"] == "allow"
    assert {"svt_results", "video_only_results"} <= calls["logs"][0].keys()
    assert calls["finished"] == 1
    assert (tmp_path / ".wandb_run_id").read_text() == "stable-id"
