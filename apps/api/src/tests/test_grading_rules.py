from src.services.grading.rules import grade_answer


def test_exact_answer_match():
    result = grade_answer("B", "B", "multiple_choice", 1)
    assert result.is_correct is True
    assert result.score == 1


def test_normalized_answer_match():
    result = grade_answer("  3 / 4 ", "3/4", "fill_blank", 2)
    assert result.is_correct is True
    assert result.score == 2


def test_wrong_answer():
    result = grade_answer("A", "B", "multiple_choice", 1)
    assert result.is_correct is False
    assert result.score == 0


def test_case_insensitive_multiple_choice():
    result = grade_answer("c", "C", "multiple_choice", 1)
    assert result.is_correct is True


def test_numeric_tolerance_for_simple_math_answer():
    result = grade_answer("2.0004", "2", "math_final_answer", 3)
    assert result.is_correct is True
    assert result.score == 3
