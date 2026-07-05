"""Run real formula images through OLD vs NEW strategy and print comparison.

OLD strategy: return the first non-empty formula OCR result (variant 1).
NEW strategy: collect all candidates across engines x variants, score by
              consistency + structure + engine prior, return the best.

Usage:
    python scripts/compare_old_vs_new_ocr.py
"""
from __future__ import annotations

import sys
import os
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))
os.environ.setdefault("OCR_MODE", "local")
os.environ.setdefault("MATH_OCR_MODE", "texteller")
os.environ.setdefault("OCR_FORMULA_FALLBACK_MODE", "hmer")
os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

from src.services.document_processing.image_preprocessor import preprocess_image_variants
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.hybrid_ocr import HybridScienceOCRAdapter
from src.services.ocr.science_postprocess import normalize_formula_text, score_formula_structure


# ---------------------------------------------------------------------------
# OLD strategy: first non-empty wins (original code before optimization)
# ---------------------------------------------------------------------------

def old_strategy_first_non_empty(
    engines: list[OCRAdapter],
    variants: list,
    context: dict,
) -> Optional[OCRResult]:
    for adapter in engines:
        for variant in variants:
            try:
                result = adapter.recognize(variant.path, {**context, "question_type": "hybrid"})
            except RuntimeError:
                continue
            if result.text.strip():
                return result
    return None


# ---------------------------------------------------------------------------
# Collect all candidates (shared by both strategies)
# ---------------------------------------------------------------------------

def collect_all_candidates(
    engines: list[OCRAdapter],
    variants: list,
    context: dict,
) -> list[OCRResult]:
    candidates = []
    for adapter in engines:
        for variant in variants:
            try:
                result = adapter.recognize(variant.path, {**context, "question_type": "hybrid"})
            except RuntimeError:
                continue
            if result.text.strip():
                candidates.append(result)
    return candidates


def new_strategy_best_candidate(candidates: list[OCRResult]) -> Optional[OCRResult]:
    if not candidates:
        return None
    total = len(candidates)
    normalized_texts = [normalize_formula_text(c.text) for c in candidates]

    best = None
    best_score = -1.0
    best_consistency = 0.0
    best_structural = 0.0

    for idx, candidate in enumerate(candidates):
        norm = normalized_texts[idx]
        agreement = sum(1 for other in normalized_texts if other == norm)
        consistency = 0.5 if total == 1 else agreement / total
        structural = score_formula_structure(candidate.text)
        base = candidate.confidence
        dynamic = round(min(1.0, max(0.3, consistency * 0.5 + structural * 0.3 + base * 0.2)), 4)

        if dynamic > best_score:
            best = candidate
            best_score = dynamic
            best_consistency = consistency
            best_structural = structural

    return best


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_formula_images() -> list[Path]:
    base = ROOT / "data" / "demo" / "generated" / "structured_ocr"
    images = []
    for patches_dir in base.rglob("patches"):
        images.extend(sorted(patches_dir.glob("formula_*.png")))
    # deduplicate by filename, keep first occurrence
    seen = set()
    unique = []
    for img in images:
        if img.name not in seen:
            seen.add(img.name)
            unique.append(img)
    return unique


def main():
    from src.services.ocr.formula_ocr import Pix2TexOCRAdapter, PaddleFormulaOCRAdapter

    formula_root = ROOT / "data" / "models" / "ocr" / "formula"

    print("=" * 80)
    print("Loading PaddleFormula/PP-FormulaNet (primary formula engine)...")
    hmer = PaddleFormulaOCRAdapter(cache_dir=formula_root / "paddle_formula")

    print("Loading pix2tex (fallback formula engine)...")
    pix2tex = Pix2TexOCRAdapter(cache_dir=formula_root / "pix2tex")

    engines = [hmer, pix2tex]

    images = find_formula_images()
    # Only run a small sample for speed
    images = images[:6]
    print(f"Running on {len(images)} formula images (sampled for speed)")
    print("=" * 80)
    sys.stdout.flush()

    results = []
    for i, img_path in enumerate(images):
        context = {"question_type": "hybrid"}
        try:
            variants = preprocess_image_variants(
                img_path,
                img_path.parent / "_cmp_variants",
                profile="hybrid",
            )
        except Exception as e:
            print(f"  [{i+1}/{len(images)}] SKIP {img_path.name}: preprocess failed: {e}")
            continue

        t0 = time.time()
        candidates = collect_all_candidates(engines, variants, context)
        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(images)}] {img_path.name} -> {len(candidates)} candidates in {elapsed:.1f}s")
        sys.stdout.flush()

        old_result = candidates[0] if candidates else None
        new_result = new_strategy_best_candidate(candidates)

        # Determine if old and new differ
        old_text = old_result.text.strip() if old_result else "(empty)"
        new_text = new_result.text.strip() if new_result else "(empty)"
        differ = normalize_formula_text(old_text) != normalize_formula_text(new_text)

        # Compute new strategy metrics
        if candidates:
            norms = [normalize_formula_text(c.text) for c in candidates]
            total = len(candidates)
            new_norm = normalize_formula_text(new_text)
            agreement = sum(1 for n in norms if n == new_norm)
            consistency = 0.5 if total == 1 else agreement / total
            structural = score_formula_structure(new_text)
        else:
            total = 0
            consistency = 0
            structural = 0

        results.append({
            "name": img_path.name,
            "old_text": old_text,
            "new_text": new_text,
            "differ": differ,
            "candidates": total,
            "consistency": round(consistency, 3),
            "structural": round(structural, 3),
            "old_conf": old_result.confidence if old_result else 0,
            "new_conf": new_result.confidence if new_result else 0,
            "elapsed": round(elapsed, 2),
        })

    # Print comparison table
    print()
    print("=" * 80)
    print(f"{'#':>3}  {'Image':<40}  {'Cand':>4}  {'Cons':>5}  {'Struct':>6}  {'Differ':>6}  {'Old Conf':>8}  {'New Conf':>8}")
    print("-" * 80)
    for i, r in enumerate(results):
        print(f"{i+1:>3}  {r['name'][:40]:<40}  {r['candidates']:>4}  {r['consistency']:>5}  {r['structural']:>6}  {str(r['differ']):>6}  {r['old_conf']:>8}  {r['new_conf']:>8}")

    # Print detailed diffs
    print()
    print("=" * 80)
    print("DETAILED COMPARISON (only where old and new differ):")
    print("-" * 80)
    diff_count = 0
    for r in results:
        if not r["differ"]:
            continue
        diff_count += 1
        print(f"\n  Image: {r['name']}")
        print(f"  Candidates: {r['candidates']}, Consistency: {r['consistency']}, Structural: {r['structural']}")
        print(f"  OLD [{r['old_conf']}]: {r['old_text'][:120]}")
        print(f"  NEW [{r['new_conf']}]: {r['new_text'][:120]}")

    # Summary
    total_imgs = len(results)
    same_count = total_imgs - diff_count
    print()
    print("=" * 80)
    print("SUMMARY")
    print("-" * 80)
    print(f"  Total images:    {total_imgs}")
    print(f"  Old == New:      {same_count}")
    print(f"  Old != New:      {diff_count}")
    if total_imgs > 0:
        print(f"  Change rate:     {diff_count / total_imgs * 100:.1f}%")

    # Show all candidate texts for images where old != new
    if diff_count > 0:
        print()
        print("=" * 80)
        print("ALL CANDIDATES for differing images:")
        print("-" * 80)
        for i, img_path in enumerate(images):
            if i >= len(results) or not results[i]["differ"]:
                continue
            print(f"\n  Image: {img_path.name}")
            try:
                variants = preprocess_image_variants(
                    img_path,
                    img_path.parent / "_cmp_variants",
                    profile="hybrid",
                )
                for eng_idx, engine in enumerate(engines):
                    eng_name = engine.mode
                    for var_idx, variant in enumerate(variants):
                        try:
                            result = engine.recognize(variant.path, {"question_type": "hybrid"})
                            text = result.text.strip()
                            if text:
                                print(f"    [{eng_name}] v{var_idx+1}: {text[:100]}")
                        except RuntimeError as e:
                            print(f"    [{eng_name}] v{var_idx+1}: ERROR: {e}")
            except Exception as e:
                print(f"    ERROR: {e}")


if __name__ == "__main__":
    main()
