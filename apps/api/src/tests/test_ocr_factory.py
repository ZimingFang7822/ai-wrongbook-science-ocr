import pytest

from src.config import Settings
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.formula_ocr import PaddleFormulaOCRAdapter
from src.services.ocr.factory import FallbackOCRAdapter, LocalHandwritingOCRAdapter, build_ocr_adapter
from src.services.ocr.hybrid_ocr import HybridScienceOCRAdapter
from src.services.ocr.mock_ocr import MockOCRAdapter
from src.services.ocr.paddle_ocr import PaddleOCRAdapter
from src.services.ocr.paddle_vl_ocr import PaddleOCRVLAdapter, _extract_vl_texts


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


def test_local_adapter_routes_hybrid_questions_to_hybrid_ocr():
    adapter = LocalHandwritingOCRAdapter(
        general=FakeAdapter("general", "42"),
        formula=FakeAdapter("pix2tex", "x^2 + 1"),
        hybrid=FakeAdapter("hybrid", "面积是1.92m^2"),
    )

    result = adapter.recognize("crop.png", {"question_type": "hybrid"})

    assert result.text == "面积是1.92m^2"


def test_hmer_mode_builds_paddle_formula_adapter():
    adapter = build_ocr_adapter(Settings(ocr_mode="local", math_ocr_mode="hmer", ocr_device="gpu:0"))

    assert isinstance(adapter.formula.primary, PaddleFormulaOCRAdapter)
    assert isinstance(adapter.general, PaddleOCRAdapter)
    assert adapter.general.device == "gpu:0"
    assert isinstance(adapter.hybrid, HybridScienceOCRAdapter)


def test_vl_mode_builds_vl_general_adapter_and_keeps_formula_ocr():
    adapter = build_ocr_adapter(Settings(ocr_mode="vl", math_ocr_mode="hmer", ocr_device="gpu:0"))

    assert isinstance(adapter.general, PaddleOCRVLAdapter)
    assert adapter.general.device == "gpu:0"
    assert isinstance(adapter.formula.primary, PaddleFormulaOCRAdapter)


def test_vl_text_extraction_prefers_markdown_texts_over_generic_strings():
    output = [{
        "json": {
            "res": {
                "input_path": "scan.png",
                "parsing_res_list": [
                    {"block_content": "fallback row 1"},
                    {"block_content": "fallback row 2"},
                ],
            },
        },
        "markdown": {
            "markdown_texts": "line 1\n\nline 2",
            "page_index": 0,
        },
    }]

    texts = _extract_vl_texts(output)

    assert texts == ["line 1\n\nline 2"]


def test_vl_text_extraction_falls_back_to_block_contents():
    output = [{
        "json": {
            "res": {
                "parsing_res_list": [
                    {"block_content": "row 1"},
                    {"block_content": "row 2"},
                    {"block_content": "row 1"},
                ],
            },
        },
    }]

    texts = _extract_vl_texts(output)

    assert texts == ["row 1", "row 2"]


def test_fallback_ocr_adapter_uses_secondary_engine_after_primary_failure():
    class FailingAdapter(OCRAdapter):
        mode = "texteller"

        def recognize(self, image_path, context: dict | None = None) -> OCRResult:
            raise RuntimeError("missing dependency")

    fallback = FallbackOCRAdapter(FailingAdapter(), FakeAdapter("hmer", r"x^2"))

    result = fallback.recognize("crop.png", {"question_type": "formula"})

    assert result.text == r"x^2"
    assert "used_fallback_engine" in result.risk_flags


def test_unsupported_ocr_mode_is_rejected():
    with pytest.raises(ValueError, match="unsupported OCR_MODE"):
        build_ocr_adapter(Settings(ocr_mode="remote"))
