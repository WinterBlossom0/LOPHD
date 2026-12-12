import pytest

from scripts.verify_grpo import verify_answers


@pytest.mark.parametrize("arc", [True, False])
def test_grpo_scores(arc):
    row = dict(Answer="45", question_concat="Question")
    answers = [" 45\n", "45", "44", "No"]
    if arc:
        row.update(prefix="fixture", Answer="A", question_concat="A. apple\nB. ball")
        answers = [" A\n", "A", "B", "Z"]
    final = dict(
        scored_answers=[answers] * 300, per_prompt=[0.5] * 300, accuracy=0.5, format_rate=0.75
    )
    verify_answers(final, [row] * 300)
    for field, value in (("per_prompt", [0] * 300), ("accuracy", 0), ("format_rate", 1)):
        with pytest.raises(ValueError):
            verify_answers(final | {field: value}, [row] * 300)
