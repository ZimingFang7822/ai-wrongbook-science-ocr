import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from src.config import Settings  # noqa: E402
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource  # noqa: E402
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402


def infer_subject_from_name(name: str) -> str:
    lowered = name.lower()
    if "chem" in lowered or "cz" in lowered or "化" in name:
        return "chemistry"
    if "phy" in lowered or "wl" in lowered or "物" in name:
        return "physics"
    return "math"


def main() -> None:
    scan_root = ROOT / "data" / "demo" / "scans" / "new"
    output_root = ROOT / "data" / "demo" / "generated" / "science_benchmark"
    output_root.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        ocr_mode="local",
        project_root=ROOT,
        math_ocr_mode="texteller",
        ocr_formula_fallback_mode="hmer",
        ocr_subject_profile="auto",
    )
    ocr = build_ocr_adapter(settings)
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle"
    )
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or settings.project_root / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or settings.project_root / "DocLayout-YOLO-main",
        ),
    )
    processor = UnifiedScienceOCRProcessor(
        partition_detector=detector,
        line_source=line_source,
        ocr_adapter=ocr,
        review_confidence=settings.ocr_review_confidence,
        project_root=settings.project_root,
    )

    seed_labels_path = output_root / "seed_labels.jsonl"
    report_path = output_root / "summary.json"
    subject_counts: Counter[str] = Counter()
    element_counts: Counter[str] = Counter()
    total_items = 0

    with seed_labels_path.open("w", encoding="utf-8") as sink:
        for image_path in sorted(scan_root.glob("*")):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            subject_hint = infer_subject_from_name(image_path.name)
            payload = processor.run(
                scan_path=image_path,
                expected_question_nos=[],
                subject_hint=subject_hint,
                save_artifacts=True,
                output_dir=output_root / image_path.stem,
            )
            subject_counts[subject_hint] += 1
            for element in payload.get("elements", []):
                if element.get("content_type") not in {"latex", "mixed_text_formula"}:
                    continue
                total_items += 1
                element_counts[element["content_type"]] += 1
                sink.write(json.dumps({
                    "scan_path": str(image_path),
                    "subject_type": element.get("subject_type") or subject_hint,
                    "content_type": element.get("content_type"),
                    "element_type": element.get("type"),
                    "ocr_text": element.get("ocr_text"),
                    "latex": element.get("latex"),
                    "confidence": element.get("confidence"),
                    "risk_flags": element.get("risk_flags", []),
                    "image_patch": element.get("image_patch"),
                    "metadata": element.get("metadata", {}),
                }, ensure_ascii=False) + "\n")

    report_path.write_text(json.dumps({
        "scan_root": str(scan_root),
        "seed_labels_path": str(seed_labels_path),
        "image_count": sum(subject_counts.values()),
        "subject_counts": dict(subject_counts),
        "element_counts": dict(element_counts),
        "benchmark_item_count": total_items,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote benchmark summary: {report_path}")
    print(f"Wrote seed labels: {seed_labels_path}")


if __name__ == "__main__":
    main()
