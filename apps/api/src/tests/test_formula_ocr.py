from pathlib import Path

from PIL import Image

from src.services.ocr.base import OCRResult
from src.services.ocr.formula_ocr import TexTellerOCRAdapter
from src.services.ocr.hybrid_ocr import HybridScienceOCRAdapter


class _FakeTexTeller(TexTellerOCRAdapter):
    def __init__(self) -> None:
        super().__init__(cache_dir=None, model_dir=None)
        self.calls: list[tuple[str, str]] = []
        self.paragraph_error: Exception | None = None
        self.paragraph_result = OCRResult(
            text="para text with $x^2$",
            confidence=0.82,
            normalized_text="para text with $x^2$",
            latex="para text with $x^2$",
            engine=self.mode,
            metadata={"backend": self.mode, "strategy": "paragraph2md"},
        )
        self.formula_result = OCRResult(
            text=r"x^2+1",
            confidence=0.85,
            normalized_text=r"x^2+1",
            latex=r"x^2+1",
            engine=self.mode,
            metadata={"backend": self.mode, "strategy": "img2latex"},
        )

    def _recognize_formula_only(self, path: Path) -> OCRResult:
        self.calls.append(("formula", path.name))
        return OCRResult(
            text=self.formula_result.text,
            confidence=self.formula_result.confidence,
            normalized_text=self.formula_result.normalized_text,
            latex=self.formula_result.latex,
            engine=self.formula_result.engine,
            tokens=list(self.formula_result.tokens),
            alternatives=list(self.formula_result.alternatives),
            risk_flags=list(self.formula_result.risk_flags),
            subject_hints=list(self.formula_result.subject_hints),
            metadata=dict(self.formula_result.metadata),
        )

    def _recognize_hybrid_paragraph(self, path: Path) -> OCRResult:
        self.calls.append(("paragraph", path.name))
        if self.paragraph_error is not None:
            raise self.paragraph_error
        return OCRResult(
            text=self.paragraph_result.text,
            confidence=self.paragraph_result.confidence,
            normalized_text=self.paragraph_result.normalized_text,
            latex=self.paragraph_result.latex,
            engine=self.paragraph_result.engine,
            tokens=list(self.paragraph_result.tokens),
            alternatives=list(self.paragraph_result.alternatives),
            risk_flags=list(self.paragraph_result.risk_flags),
            subject_hints=list(self.paragraph_result.subject_hints),
            metadata=dict(self.paragraph_result.metadata),
        )


def _make_image(tmp_path: Path, name: str = "formula.png") -> Path:
    path = tmp_path / name
    Image.new("RGB", (120, 60), "white").save(path)
    return path


def test_texteller_hybrid_formula_hint_uses_formula_mode(tmp_path: Path):
    image_path = _make_image(tmp_path)
    adapter = _FakeTexTeller()

    result = adapter.recognize(image_path, {"question_type": "hybrid", "content_shape_hint": "formula"})

    assert result.text == r"x^2+1"
    assert result.metadata["strategy"] == "img2latex_hybrid_formula"
    assert "hybrid_formula_mode" in result.risk_flags
    assert adapter.calls == [("formula", image_path.name)]


def test_texteller_hybrid_falls_back_to_formula_when_paragraph_unavailable(tmp_path: Path):
    image_path = _make_image(tmp_path, "hybrid.png")
    adapter = _FakeTexTeller()
    adapter.paragraph_error = RuntimeError("paragraph2md unavailable")

    result = adapter.recognize(image_path, {"question_type": "hybrid"})

    assert result.text == r"x^2+1"
    assert result.metadata["strategy"] == "img2latex_hybrid_fallback"
    assert "hybrid_fallback_to_formula" in result.risk_flags
    assert "paragraph2md unavailable" in result.metadata["hybrid_fallback_error"]
    assert adapter.calls == [("paragraph", image_path.name), ("formula", image_path.name)]


def test_texteller_hybrid_prefers_paragraph_mode_when_available(tmp_path: Path):
    image_path = _make_image(tmp_path, "mixed.png")
    adapter = _FakeTexTeller()

    result = adapter.recognize(image_path, {"question_type": "hybrid", "content_shape_hint": "hybrid"})

    assert result.text == "para text with $x^2$"
    assert result.metadata["strategy"] == "paragraph2md"
    assert adapter.calls == [("paragraph", image_path.name)]


class _GeneralFormulaOCR:
    mode = "fake-general"

    def recognize(self, image_path, context=None):
        return OCRResult(text="x^2+1=0", confidence=0.9, engine=self.mode)


class _ContextCapturingFormulaOCR:
    mode = "fake-formula"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def recognize(self, image_path, context=None):
        self.calls.append(dict(context or {}))
        return OCRResult(text=r"x^2+1=0", confidence=0.85, latex=r"x^2+1=0", engine=self.mode)


def test_hybrid_adapter_passes_formula_shape_hint_to_formula_engine(tmp_path: Path):
    image_path = _make_image(tmp_path, "line.png")
    formula = _ContextCapturingFormulaOCR()
    adapter = HybridScienceOCRAdapter(general=_GeneralFormulaOCR(), formula=formula)

    result = adapter.recognize(image_path, {})

    assert result.text == r"x^2+1=0"
    assert formula.calls
    assert all(call.get("content_shape_hint") == "formula" for call in formula.calls)
