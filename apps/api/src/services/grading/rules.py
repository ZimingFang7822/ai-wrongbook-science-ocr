import re
from decimal import Decimal, InvalidOperation

from src.services.grading.base import GradeResult


def _normalize(value: str) -> str:
    return re.sub(r"\s+", "", str(value)).strip().lower()


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(_normalize(value))
    except InvalidOperation:
        return None


def grade_answer(recognized: str, standard: str, question_type: str, max_score: float) -> GradeResult:
    if recognized is None or str(recognized).strip() == "":
        return GradeResult(False, 0, 0.2, "No answer recognized", True)

    if question_type == "math_final_answer":
        got = _decimal(recognized)
        expected = _decimal(standard)
        if got is not None and expected is not None and abs(got - expected) <= Decimal("0.001"):
            return GradeResult(True, float(max_score), 0.98, "Numeric answer within tolerance")

    if _normalize(recognized) == _normalize(standard):
        return GradeResult(True, float(max_score), 0.99, "Answer matches standard answer")

    if question_type == "short_answer":
        return GradeResult(False, 0, 0.55, "Short answer differs from reference; teacher review recommended", True)

    return GradeResult(False, 0, 0.95, "Answer does not match standard answer")
