import json

from svt_agent.eval_agqa import (
    answer_scores,
    iter_question_records,
    sample_questions,
    select_video_ids,
    video_ids_with_questions,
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
