from dataclasses import dataclass


@dataclass(slots=True)
class GradeResult:
    is_correct: bool
    score: float
    confidence: float
    reason: str
    needs_review: bool = False
