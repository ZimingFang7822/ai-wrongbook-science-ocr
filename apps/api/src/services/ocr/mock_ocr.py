from pathlib import Path

from src.services.ocr.base import OCRAdapter, OCRResult


class MockOCRAdapter(OCRAdapter):
    mode = "mock"

    def __init__(self, answers: dict[str, str] | None = None):
        self.answers = answers or {}

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        context = context or {}
        if "expected_text" in context:
            return OCRResult(text=str(context["expected_text"]), confidence=0.99)
        key = str(context.get("question_no", Path(image_path).stem))
        return OCRResult(text=self.answers.get(key, ""), confidence=0.92)
