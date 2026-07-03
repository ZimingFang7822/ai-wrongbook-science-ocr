from pathlib import Path

from src.config import Settings
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.formula_ocr import (
    PaddleFormulaOCRAdapter,
    Pix2TexOCRAdapter,
    TexifyOCRAdapter,
)
from src.services.ocr.mock_ocr import MockOCRAdapter
from src.services.ocr.paddle_ocr import PaddleOCRAdapter


FORMULA_QUESTION_TYPES = {"math_formula", "formula", "proof_with_formula"}


class LocalHandwritingOCRAdapter(OCRAdapter):
    mode = "local"

    def __init__(self, general: OCRAdapter, formula: OCRAdapter | None = None) -> None:
        self.general = general
        self.formula = formula
        self.mode = general.mode if formula is None else f"{general.mode}+{formula.mode}"

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        context = context or {}
        question_type = str(context.get("question_type", "")).lower()
        if question_type in FORMULA_QUESTION_TYPES and self.formula is not None:
            return self.formula.recognize(image_path, context)
        return self.general.recognize(image_path, context)


def build_ocr_adapter(settings: Settings) -> OCRAdapter:
    mode = settings.ocr_mode.strip().lower()
    if mode == "mock":
        return MockOCRAdapter()
    if mode in {"local", "paddleocr"}:
        formula_root = (
            settings.formula_model_root
            or settings.project_root / "data" / "models" / "ocr" / "formula"
        )
        formula = _build_formula_adapter(settings.math_ocr_mode, formula_root)
        cache_dir = settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle"
        return LocalHandwritingOCRAdapter(PaddleOCRAdapter(cache_dir=cache_dir), formula)
    raise ValueError(f"unsupported OCR_MODE: {settings.ocr_mode}")


def _build_formula_adapter(mode: str, model_root: Path) -> OCRAdapter | None:
    normalized = mode.strip().lower()
    if normalized in {"", "none", "off", "disabled"}:
        return None
    if normalized in {"hmer", "mathhandwriting", "paddle_formula", "pp-formulanet"}:
        return PaddleFormulaOCRAdapter(cache_dir=model_root / "paddle_formula")
    if normalized == "pix2tex":
        return Pix2TexOCRAdapter(cache_dir=model_root / "pix2tex")
    if normalized == "texify":
        return TexifyOCRAdapter()
    raise ValueError(f"unsupported MATH_OCR_MODE: {mode}")
