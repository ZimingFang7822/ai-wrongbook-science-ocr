"""Test multi-variant consistency scoring in HybridScienceOCRAdapter.

These tests prove that the new candidate-selection logic picks a better
result than the old "first non-empty wins" strategy by constructing
scenarios where the first variant produces a wrong answer but later
variants produce the correct one.
"""
from pathlib import Path

from PIL import Image

from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.hybrid_ocr import HybridScienceOCRAdapter
from src.services.ocr.science_postprocess import (
    brackets_balanced,
    normalize_formula_text,
    score_formula_structure,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _GeneralOCR(OCRAdapter):
    """Always returns a short text so content shape is 'text'."""

    mode = "fake-general"

    def recognize(self, image_path, context=None):
        return OCRResult(text="plain", confidence=0.9, engine=self.mode)


class _VariantAwareFormulaOCR(OCRAdapter):
    """Returns different results depending on the preprocessing variant filename.

    Simulates a real formula engine that misidentifies characters on some
    preprocessed variants but gets it right on others.
    """

    mode = "fake-formula"

    def __init__(self, variant_results: dict[str, str]):
        self.variant_results = variant_results

    def recognize(self, image_path, context=None):
        path = str(image_path)
        for key, text in self.variant_results.items():
            if key in path:
                return OCRResult(text=text, confidence=0.85, latex=text, engine=self.mode)
        return OCRResult(text="", confidence=0.0, engine=self.mode)


def _make_test_image(tmp_path: Path, name: str = "formula.png", size=(120, 60)) -> Path:
    image_path = tmp_path / name
    Image.new("RGB", size, "white").save(image_path)
    return image_path


# ---------------------------------------------------------------------------
# Unit tests for scoring helpers
# ---------------------------------------------------------------------------

def test_brackets_balanced():
    assert brackets_balanced("(x+1)")
    assert brackets_balanced(r"\frac{1}{2}")
    assert brackets_balanced("[a+b]*(c-d)")
    assert not brackets_balanced("(x+1")
    assert not brackets_balanced("x+1)")
    assert not brackets_balanced(r"\frac{1}{2")  # missing closing brace


def test_score_formula_structure_balanced_vs_unbalanced():
    balanced = score_formula_structure(r"\frac{1}{2}")
    unbalanced = score_formula_structure(r"\frac{1}{2")  # missing closing brace
    assert balanced > 0.5
    assert balanced > unbalanced


def test_score_formula_structure_unknown_latex_command():
    valid = score_formula_structure(r"\frac{x^2+1}{2}")
    has_unknown = score_formula_structure(r"\garbagecommand{x+1}")
    assert valid > has_unknown


def test_normalize_formula_text_strips_cosmetic():
    left = normalize_formula_text(r"\left(x+1\right)")
    right = normalize_formula_text("(x+1)")
    assert left == right

    # \mathrm wrapper: command name removed (braces remain)
    a = normalize_formula_text(r"\mathrm{m}^2")
    b = normalize_formula_text("{m}^2")
    assert a == b


# ---------------------------------------------------------------------------
# Core test: multi-variant consistency picks the correct result
# ---------------------------------------------------------------------------

def test_variant_consistency_picks_majority_correct(tmp_path: Path):
    """Old code would return the first variant's wrong answer; new code returns
    the majority answer from 2/3 agreeing variants.
    """
    image_path = _make_test_image(tmp_path)

    formula = _VariantAwareFormulaOCR({
        "rgb_upscale": r"\frac{l}{2}",   # wrong: '1' misread as 'l'
        "gray_contrast": r"\frac{1}{2}",  # correct
        "binary_sharp": r"\frac{1}{2}",   # correct
    })

    adapter = HybridScienceOCRAdapter(
        general=_GeneralOCR(),
        formula=formula,
    )

    result = adapter._recognize_formula_candidate(image_path, {})

    assert result is not None
    assert result.text == r"\frac{1}{2}", f"expected correct answer, got {result.text}"
    assert result.confidence < 0.85, "dynamic confidence should be lower than hardcoded when variants disagree"
    assert "formula_variant_inconsistent" in result.risk_flags
    assert result.metadata["candidate_count"] == 3
    assert result.metadata["variant_consistency"] < 1.0


def test_variant_consistency_all_agree_high_confidence(tmp_path: Path):
    """When all variants agree, confidence should be high and no inconsistency flag."""
    image_path = _make_test_image(tmp_path)

    formula = _VariantAwareFormulaOCR({
        "rgb_upscale": r"\frac{1}{2}",
        "gray_contrast": r"\frac{1}{2}",
        "binary_sharp": r"\frac{1}{2}",
    })

    adapter = HybridScienceOCRAdapter(
        general=_GeneralOCR(),
        formula=formula,
    )

    result = adapter._recognize_formula_candidate(image_path, {})

    assert result is not None
    assert result.text == r"\frac{1}{2}"
    assert result.confidence >= 0.9, f"all-agree should give high confidence, got {result.confidence}"
    assert "formula_variant_inconsistent" not in result.risk_flags
    assert result.metadata["variant_consistency"] == 1.0


def test_variant_consistency_prefers_balanced_over_unbalanced(tmp_path: Path):
    """Even when 2/3 variants agree on an unbalanced formula, the balanced
    variant gets a structural bonus.  But if 2/3 agree, consistency wins.

    This test uses 3 different results so consistency is 1/3 for each.
    The structurally-best one should win.
    """
    image_path = _make_test_image(tmp_path)

    formula = _VariantAwareFormulaOCR({
        "rgb_upscale": r"\frac{1}{2}",      # balanced, valid
        "gray_contrast": r"\frac{1}{2",     # unbalanced
        "binary_sharp": r"\garbage{x+1}",   # balanced but unknown command
    })

    adapter = HybridScienceOCRAdapter(
        general=_GeneralOCR(),
        formula=formula,
    )

    result = adapter._recognize_formula_candidate(image_path, {})

    assert result is not None
    # All three are different, so consistency is 1/3 for each.
    # The balanced + valid LaTeX one should have highest structural score.
    assert result.text == r"\frac{1}{2}"
    assert "formula_variant_inconsistent" in result.risk_flags


def test_cross_engine_agreement_both_engines_agree(tmp_path: Path):
    """When both primary and fallback engines agree, confidence is very high."""
    image_path = _make_test_image(tmp_path)

    formula_primary = _VariantAwareFormulaOCR({
        "rgb_upscale": r"x^2+y^2=1",
        "gray_contrast": r"x^2+y^2=1",
        "binary_sharp": r"x^2+y^2=1",
    })
    formula_fallback = _VariantAwareFormulaOCR({
        "rgb_upscale": r"x^2+y^2=1",
        "gray_contrast": r"x^2+y^2=1",
        "binary_sharp": r"x^2+y^2=1",
    })

    adapter = HybridScienceOCRAdapter(
        general=_GeneralOCR(),
        formula=formula_primary,
        fallback_formula=formula_fallback,
    )

    result = adapter._recognize_formula_candidate(image_path, {})

    assert result is not None
    assert result.text == r"x^2+y^2=1"
    assert result.confidence >= 0.9
    assert "formula_variant_inconsistent" not in result.risk_flags
    assert result.metadata["candidate_count"] == 6
    assert result.metadata["variant_consistency"] == 1.0


def test_cross_engine_disagreement_lowers_confidence(tmp_path: Path):
    """Primary says 'l', fallback says '1' — confidence drops, risk flag set."""
    image_path = _make_test_image(tmp_path)

    formula_primary = _VariantAwareFormulaOCR({
        "rgb_upscale": r"\frac{l}{2}",
        "gray_contrast": r"\frac{l}{2}",
        "binary_sharp": r"\frac{l}{2}",
    })
    formula_fallback = _VariantAwareFormulaOCR({
        "rgb_upscale": r"\frac{1}{2}",
        "gray_contrast": r"\frac{1}{2}",
        "binary_sharp": r"\frac{1}{2}",
    })

    adapter = HybridScienceOCRAdapter(
        general=_GeneralOCR(),
        formula=formula_primary,
        fallback_formula=formula_fallback,
    )

    result = adapter._recognize_formula_candidate(image_path, {})

    assert result is not None
    # 3 say 'l', 3 say '1' — 50% consistency either way
    assert result.confidence < 0.85
    assert "formula_variant_inconsistent" in result.risk_flags
    assert result.metadata["variant_consistency"] == 0.5


def test_single_candidate_gets_moderate_confidence(tmp_path: Path):
    """Only one variant produces output — no cross-validation, confidence is moderate."""
    image_path = _make_test_image(tmp_path)

    formula = _VariantAwareFormulaOCR({
        "rgb_upscale": r"\frac{1}{2}",
        # other variants produce empty
    })

    adapter = HybridScienceOCRAdapter(
        general=_GeneralOCR(),
        formula=formula,
    )

    result = adapter._recognize_formula_candidate(image_path, {})

    assert result is not None
    assert result.text == r"\frac{1}{2}"
    assert result.confidence < 0.85, "single candidate should not get full hardcoded confidence"
    assert "formula_variant_inconsistent" in result.risk_flags
    assert result.metadata["candidate_count"] == 1
    assert result.metadata["variant_consistency"] == 0.5
