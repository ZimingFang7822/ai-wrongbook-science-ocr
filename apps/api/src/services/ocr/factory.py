from pathlib import Path

from src.config import Settings
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.formula_ocr import (
    PaddleFormulaOCRAdapter,
    Pix2TexOCRAdapter,
    TexTellerOCRAdapter,
    TexifyOCRAdapter,
)
from src.services.ocr.hybrid_ocr import HybridScienceOCRAdapter
from src.services.ocr.mock_ocr import MockOCRAdapter
from src.services.ocr.paddle_ocr import PaddleOCRAdapter
from src.services.ocr.paddle_vl_ocr import PaddleOCRVLAdapter


FORMULA_QUESTION_TYPES = {"math_formula", "formula", "proof_with_formula"}
HYBRID_QUESTION_TYPES = {"hybrid", "mixed_text_formula"}


class LocalHandwritingOCRAdapter(OCRAdapter):
    mode = "local"

    def __init__(
        self,
        general: OCRAdapter,
        formula: OCRAdapter | None = None,
        hybrid: OCRAdapter | None = None,
    ) -> None:
        self.general = general
        self.formula = formula
        self.hybrid = hybrid
        self.mode = "local_science" if formula is not None or hybrid is not None else general.mode

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        context = context or {}
        question_type = str(context.get("question_type", "")).lower()
        if question_type in HYBRID_QUESTION_TYPES and self.hybrid is not None:
            return self.hybrid.recognize(image_path, context)
        if question_type in FORMULA_QUESTION_TYPES and self.formula is not None:
            return self.formula.recognize(image_path, context)
        return self.general.recognize(image_path, context)


class FallbackOCRAdapter(OCRAdapter):
    mode = "fallback"

    def __init__(self, primary: OCRAdapter | None, fallback: OCRAdapter | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        modes = [adapter.mode for adapter in (primary, fallback) if adapter is not None]
        self.mode = ">".join(modes) if modes else "fallback"

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        errors: list[str] = []
        for adapter in (self.primary, self.fallback):
            if adapter is None:
                continue
            try:
                result = adapter.recognize(image_path, context)
            except RuntimeError as exc:
                errors.append(f"{adapter.mode}:{exc}")
                continue
            if result.text.strip():
                if errors:
                    result.risk_flags.append("used_fallback_engine")
                    result.metadata["fallback_errors"] = errors
                return result
        if errors:
            raise RuntimeError(" | ".join(errors))
        return OCRResult(text="", confidence=0, engine=self.mode, risk_flags=["empty_result"])


def build_ocr_adapter(settings: Settings) -> OCRAdapter:
    mode = settings.ocr_mode.strip().lower()
    if mode == "mock":
        return MockOCRAdapter()
    if mode in {"local", "paddleocr", "vl", "paddleocr_vl"}:
        formula_root = (
            settings.formula_model_root
            or settings.project_root / "data" / "models" / "ocr" / "formula"
        )
        primary_formula = _build_formula_adapter(
            settings.math_ocr_mode,
            formula_root,
            device=settings.ocr_device,
            enable_hpi=settings.ocr_enable_hpi,
        )
        fallback_formula = _build_formula_adapter(
            settings.ocr_formula_fallback_mode,
            formula_root,
            device=settings.ocr_device,
            enable_hpi=settings.ocr_enable_hpi,
        )
        formula = FallbackOCRAdapter(primary_formula, fallback_formula)
        cache_dir = settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle"
        if mode in {"vl", "paddleocr_vl"}:
            general = PaddleOCRVLAdapter(
                cache_dir=cache_dir,
                device=settings.ocr_device,
                enable_hpi=settings.ocr_enable_hpi,
                engine=settings.ocr_vl_engine,
                model_name=settings.ocr_vl_model_name,
            )
        else:
            general = PaddleOCRAdapter(
                cache_dir=cache_dir,
                device=settings.ocr_device,
                enable_hpi=settings.ocr_enable_hpi,
            )
        hybrid = HybridScienceOCRAdapter(
            general=general,
            formula=primary_formula,
            fallback_formula=fallback_formula,
            subject_profile=settings.ocr_subject_profile,
        )
        return LocalHandwritingOCRAdapter(general=general, formula=formula, hybrid=hybrid)
    raise ValueError(f"unsupported OCR_MODE: {settings.ocr_mode}")


def _build_formula_adapter(
    mode: str,
    model_root: Path,
    device: str | None = None,
    enable_hpi: bool | None = None,
) -> OCRAdapter | None:
    normalized = mode.strip().lower()
    if normalized in {"", "none", "off", "disabled"}:
        return None
    if normalized == "texteller":
        return TexTellerOCRAdapter(cache_dir=model_root / "texteller", model_dir=model_root / "texteller")
    if normalized in {"hmer", "mathhandwriting", "paddle_formula", "pp-formulanet"}:
        return PaddleFormulaOCRAdapter(
            cache_dir=model_root / "paddle_formula",
            device=device,
            enable_hpi=enable_hpi,
        )
    if normalized == "pix2tex":
        return Pix2TexOCRAdapter(cache_dir=model_root / "pix2tex")
    if normalized == "texify":
        return TexifyOCRAdapter()
    raise ValueError(f"unsupported MATH_OCR_MODE: {mode}")
