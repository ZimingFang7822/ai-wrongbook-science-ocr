from pathlib import Path

from src.services.document_processing.image_preprocessor import preprocess_image_variants
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.science_postprocess import (
    classify_content_shape,
    infer_subject,
    normalize_formula_text,
    normalize_science_text,
    score_formula_structure,
)


class HybridScienceOCRAdapter(OCRAdapter):
    mode = "hybrid_science"

    def __init__(
        self,
        general: OCRAdapter,
        formula: OCRAdapter | None = None,
        fallback_formula: OCRAdapter | None = None,
        subject_profile: str = "auto",
    ) -> None:
        self.general = general
        self.formula = formula
        self.fallback_formula = fallback_formula
        self.subject_profile = subject_profile
        engines = [general.mode]
        if formula is not None:
            engines.append(formula.mode)
        if fallback_formula is not None and fallback_formula.mode not in engines:
            engines.append(fallback_formula.mode)
        self.mode = "+".join(engines)

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        path = Path(image_path)
        context = context or {}
        subject_hint = str(context.get("subject_hint") or context.get("subject_type") or self.subject_profile or "auto")

        general_result = self.general.recognize(path, {**context, "question_type": "short_answer"})
        shape = classify_content_shape(general_result.text)
        formula_result = self._recognize_formula_candidate(path, {**context, "content_shape_hint": shape})

        # Optimization A: select text base by content shape.
        # Pure formula lines should use the formula engine's output as the
        # text base instead of the general OCR's often-mangled result.
        # Mixed (hybrid) lines keep the general OCR as base and use the
        # formula result only as a hint for superscript/subscript repair.
        has_formula = formula_result is not None and bool(formula_result.text.strip())

        if shape == "formula" and has_formula:
            base_text = formula_result.text
            base_latex = formula_result.latex or formula_result.text
            formula_candidate = ""
            text_source = "formula_engine"
        elif shape == "hybrid" and has_formula:
            base_text = general_result.text
            base_latex = formula_result.latex
            formula_candidate = formula_result.text
            text_source = "general_with_formula_hint"
        else:
            base_text = general_result.text
            base_latex = formula_result.latex if has_formula else None
            formula_candidate = formula_result.text if formula_result is not None else ""
            text_source = "general_only"

        normalization = normalize_science_text(
            base_text,
            subject_hint=subject_hint,
            formula_candidate=formula_candidate,
        )
        confidence = general_result.confidence
        if formula_result is not None:
            confidence = round(min(1.0, max(confidence, formula_result.confidence)), 4)

        alternatives = normalization.alternatives
        if shape == "formula" and has_formula:
            general_text = general_result.text.strip()
            if general_text and general_text not in alternatives:
                alternatives = [general_text] + alternatives

        metadata = {
            **general_result.to_metadata(),
            "hybrid_subject": normalization.subject,
            "formula_candidate": formula_result.text if formula_result is not None else "",
            "subject_profile": self.subject_profile,
            "content_shape": shape,
            "text_source": text_source,
        }
        return OCRResult(
            text=normalization.text,
            confidence=confidence,
            normalized_text=normalization.text,
            latex=base_latex,
            engine=f"{self.mode}:hybrid",
            tokens=normalization.tokens,
            alternatives=alternatives,
            risk_flags=[*general_result.risk_flags, *normalization.risk_flags],
            subject_hints=[normalization.subject, infer_subject(general_result.text, subject_hint)],
            metadata=metadata,
        )

    def _recognize_formula_candidate(self, image_path: Path, context: dict) -> OCRResult | None:
        """Run all formula engines × all preprocessing variants, then pick the
        best candidate by multi-variant consistency + structural validity.

        Previously this method returned the *first* non-empty result, which
        meant variants 2-3 and the fallback engine were wasted.  Now we
        collect every non-empty candidate and score them so that:

        - **Consistency** (0.5 weight): candidates whose normalized text agrees
          with more peers get higher scores.  Six identical results → 1.0;
          a lone outlier → low.
        - **Structural validity** (0.3 weight): bracket balance, LaTeX command
          legality, character sanity.
        - **Engine prior** (0.2 weight): the engine's original (hardcoded)
          confidence, kept as a weak prior.

        The winner's ``confidence`` is replaced by the dynamic score so that
        downstream ``need_human_check`` (threshold 0.75) fires correctly when
        results are inconsistent or structurally suspect.
        """
        engines = [adapter for adapter in (self.formula, self.fallback_formula) if adapter is not None]
        if not engines:
            return None
        last_error: Exception | None = None
        variants = preprocess_image_variants(image_path, image_path.parent / "_hybrid_variants", profile="hybrid")

        # Collect ALL non-empty candidates across engines × variants
        candidates: list[OCRResult] = []
        for adapter in engines:
            for variant in variants:
                try:
                    result = adapter.recognize(variant.path, {**context, "question_type": "hybrid"})
                except RuntimeError as exc:
                    last_error = exc
                    continue
                if result.text.strip():
                    metadata = dict(result.metadata)
                    metadata["preprocess_variant"] = list(variant.operations)
                    candidates.append(OCRResult(
                        text=result.text,
                        confidence=result.confidence,
                        normalized_text=result.normalized_text,
                        latex=result.latex or result.text,
                        engine=result.engine or adapter.mode,
                        tokens=result.tokens,
                        alternatives=result.alternatives,
                        risk_flags=result.risk_flags,
                        subject_hints=result.subject_hints,
                        metadata=metadata,
                    ))

        if not candidates:
            if last_error is not None:
                raise RuntimeError(str(last_error)) from last_error
            return None

        return self._select_best_formula_candidate(candidates)

    def _select_best_formula_candidate(self, candidates: list[OCRResult]) -> OCRResult:
        """Score every candidate and return the one with the highest dynamic confidence."""
        total = len(candidates)
        normalized_texts = [normalize_formula_text(c.text) for c in candidates]

        best: OCRResult | None = None
        best_score = -1.0
        best_consistency = 0.0
        best_structural = 0.0
        best_base = 0.0

        for idx, candidate in enumerate(candidates):
            norm = normalized_texts[idx]

            # Consistency: fraction of candidates with the same normalized text.
            # A lone candidate (total == 1) gets 0.5 – no cross-validation
            # possible, neither confirmed nor refuted.
            agreement = sum(1 for other in normalized_texts if other == norm)
            consistency = 0.5 if total == 1 else agreement / total

            structural = score_formula_structure(candidate.text)
            base = candidate.confidence

            # Dynamic confidence: consistency is the dominant signal (50%),
            # structural validity next (30%), engine prior weakest (20%).
            dynamic = round(
                min(1.0, max(0.3, consistency * 0.5 + structural * 0.3 + base * 0.2)),
                4,
            )

            if dynamic > best_score:
                best = candidate
                best_score = dynamic
                best_consistency = consistency
                best_structural = structural
                best_base = base

        assert best is not None  # candidates is non-empty at this point

        risk_flags = list(best.risk_flags)
        if best_consistency < 1.0:
            risk_flags.append("formula_variant_inconsistent")
        if best_structural < 0.5:
            risk_flags.append("formula_structure_suspect")

        metadata = dict(best.metadata)
        metadata["variant_consistency"] = round(best_consistency, 4)
        metadata["structural_score"] = round(best_structural, 4)
        metadata["candidate_count"] = total
        metadata["dynamic_confidence"] = best_score
        metadata["engine_base_confidence"] = best_base

        return OCRResult(
            text=best.text,
            confidence=best_score,
            normalized_text=best.normalized_text,
            latex=best.latex,
            engine=best.engine,
            tokens=best.tokens,
            alternatives=best.alternatives,
            risk_flags=risk_flags,
            subject_hints=best.subject_hints,
            metadata=metadata,
        )
