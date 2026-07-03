from src.services.grading.base import GradeResult
from src.services.grading.rules import grade_answer


class MockLLMGradingAdapter:
    mode = "mock"

    def grade(self, recognized: str, standard: str, max_score: float) -> GradeResult:
        return grade_answer(recognized, standard, "short_answer", max_score)
