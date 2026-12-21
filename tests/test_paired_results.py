import json

import pytest

from scripts.paired_results import report


def record(key, correct, pixels):
    mode = dict(correct=True, total_tokens=100, images_sent=1, image_pixels_sent=100)
    return json.dumps(dict(question_id=key, video_id="video", question="What?", gold_answer="cup",
                           svt=dict(mode, correct=correct, image_pixels_sent=pixels,
                                    stop="forced_answer", selection_route="fallback_invalid"),
                           video_only=mode))


def run(path, *lines):
    path.mkdir()
    (path / "per_question.jsonl").write_text("\n".join(lines))
    return path


def test_pooled_per_question_and_routes(tmp_path):
    rows = [record("a", True, 10), record("b", False, 130), record("c", False, 130)]
    text = report([run(tmp_path / "first", *rows), run(tmp_path / "second", *reversed(rows))], 3)
    assert text.count("+90.00 (n=1) | -30.00 (n=2) | +10.00 (n=3)") == 2
    assert "33.3% | 100 | 1.00 | 3 | 0 | fallback_invalid=3" in text


def test_incomplete_or_unpaired(tmp_path):
    first = run(tmp_path / "first", record("a", True, 10))
    with pytest.raises(ValueError, match="expected 100"):
        report([first], 100)
    with pytest.raises(ValueError, match="sample differs"):
        report([first, run(tmp_path / "other", record("b", True, 10))], 1)


@pytest.mark.parametrize("bad", ["{", record("x", False, 20), "{}"])
def test_reject_bad_line(tmp_path, bad):
    with pytest.raises(ValueError, match="jsonl:2:"):
        report([run(tmp_path / "bad", record("x", True, 10), bad)], 2)
