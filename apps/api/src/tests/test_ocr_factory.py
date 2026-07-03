import pytest

from src.config import Settings
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.formula_ocr import PaddleFormulaOCRAdapter
from src.services.ocr.factory import LocalHandwritingOCRAdapter, build_ocr_adapter
from src.services.ocr.mock_ocr import MockOCRAdapter


class FakeAdapter(OCRAdapter):
    def __init__(self, mode: str, text: str) -> None:
        self.mode = mode
        self.text = text

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        return OCRResult(text=self.text, confidence=0.9)


def test_build_mock_adapter_by_default():
    adapter = build_ocr_adapter(Settings(ocr_mode="mock"))
    assert isinstance(adapter, MockOCRAdapter)


def test_local_adapter_routes_formula_questions_to_formula_ocr():
    adapter = LocalHandwritingOCRAdapter(
        general=FakeAdapter("general", "plain text"),
        formula=FakeAdapter("pix2tex", "x^2 + 1"),
    )

    result = adapter.recognize("crop.png", {"question_type": "math_formula"})

    assert result.text == "x^2 + 1"


def test_local_adapter_uses_general_ocr_for_regular_questions():
    adapter = LocalHandwritingOCRAdapter(
        general=FakeAdapter("general", "42"),
        formula=FakeAdapter("pix2tex", "x^2 + 1"),
    )

    result = adapter.recognize("crop.png", {"question_type": "math_final_answer"})

    assert result.text == "42"


def test_hmer_mode_builds_paddle_formula_adapter():
    adapter = build_ocr_adapter(Settings(ocr_mode="local", math_ocr_mode="hmer"))

    assert isinstance(adapter.formula, PaddleFormulaOCRAdapter)


def test_unsupported_ocr_mode_is_rejected():
    with pytest.raises(ValueError, match="unsupported OCR_MODE"):
        build_ocr_adapter(Settings(ocr_mode="remote"))
