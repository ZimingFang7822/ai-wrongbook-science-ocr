"""Run the production structured-OCR pipeline over a fixed image corpus.

The output is intentionally resumable: every completed image has its own
artifact directory, while ``run_report.json`` records execution, output
coverage, routing, and latency.  Qualitative accuracy is evaluated separately
against the original images; an exception-free run alone is not an OCR success.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

# Keep this before Paddle imports on Windows (see ocr_single_image.py).
import torch  # noqa: F401
import torchvision  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
sys.path.insert(0, str(API_ROOT))

from src.config import Settings  # noqa: E402
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource  # noqa: E402
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SUBJECT_DIRS = {"math": "math", "che": "chemistry", "phy": "physics"}


def build_processor(settings: Settings) -> UnifiedScienceOCRProcessor:
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle",
        device=settings.ocr_device,
        enable_hpi=settings.ocr_enable_hpi,
    )
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root
            or settings.project_root / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or settings.project_root / "DocLayout-YOLO-main",
        ),
    )
    return UnifiedScienceOCRProcessor(
        partition_detector=detector,
        line_source=line_source,
        ocr_adapter=build_ocr_adapter(settings),
        review_confidence=settings.ocr_review_confidence,
        project_root=settings.project_root,
    )


def subject_for(image_path: Path, scan_root: Path) -> str:
    try:
        first_part = image_path.relative_to(scan_root).parts[0]
    except ValueError:
        return "unknown"
    return SUBJECT_DIRS.get(first_part, "unknown")


def artifact_json_path(output_dir: Path, image_path: Path) -> Path:
    return output_dir / image_path.stem / f"{image_path.stem}_structured_ocr.json"


def output_coverage(payload: dict) -> dict:
    elements = payload.get("elements", [])
    text_elements = [item for item in elements if (item.get("ocr_text") or item.get("latex"))]
    return {
        "element_count": len(elements),
        "nonempty_text_element_count": len(text_elements),
        "question_count": len(payload.get("question_bboxes", [])),
        "route_mode": payload.get("layout_debug", {}).get("routing", {}).get("route_mode"),
        "has_usable_text": bool(text_elements),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-run the production structured OCR pipeline.")
    parser.add_argument("--scan-root", type=Path, default=ROOT / "data" / "demo" / "scans" / "new")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "demo" / "generated" / "ocr_benchmark")
    parser.add_argument("--resume", action="store_true", help="Skip images with an existing structured-OCR JSON.")
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="Path relative to --scan-root to exclude; can be specified more than once.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Fixed JSON image list. It is created on the first run and reused thereafter.",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N images, for a smoke test.")
    parser.add_argument(
        "--write-manifest-only",
        action="store_true",
        help="Create or validate --manifest, print its item count, then exit without OCR.",
    )
    args = parser.parse_args()

    scan_root = args.scan_root.resolve()
    output_dir = args.output_dir.resolve()
    skipped = {Path(value).as_posix() for value in args.skip}
    manifest_path = args.manifest.resolve() if args.manifest else None
    if manifest_path and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        images = [scan_root / item["relative_path"] for item in manifest["items"]]
        missing = [path for path in images if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Manifest contains missing image(s): {missing[:3]}")
    else:
        images = sorted(path for path in scan_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        images = [path for path in images if path.relative_to(scan_root).as_posix() not in skipped]
        if manifest_path:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps({
                "scan_root": str(scan_root),
                "excluded": sorted(skipped),
                "items": [
                    {
                        "relative_path": path.relative_to(scan_root).as_posix(),
                        "subject_hint": subject_for(path, scan_root),
                    }
                    for path in images
                ],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        raise FileNotFoundError(f"No images found under {scan_root}")
    if args.write_manifest_only:
        if manifest_path is None:
            raise ValueError("--write-manifest-only requires --manifest")
        print(f"Manifest ready: {manifest_path} ({len(images)} images)")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(project_root=ROOT)
    processor = build_processor(settings)
    results: list[dict] = []

    for index, image_path in enumerate(images, start=1):
        image_output = output_dir / image_path.stem
        json_path = artifact_json_path(output_dir, image_path)
        subject_hint = subject_for(image_path, scan_root)
        if args.resume and json_path.exists():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            results.append({
                "scan_path": str(image_path), "subject_hint": subject_hint, "status": "resumed",
                **output_coverage(payload),
            })
            print(f"[{index}/{len(images)}] RESUME {image_path.name}")
            continue

        print(f"[{index}/{len(images)}] RUN {image_path.name} ({subject_hint})", flush=True)
        started = time.perf_counter()
        try:
            payload = processor.run(
                scan_path=image_path,
                expected_question_nos=None,
                subject_hint=subject_hint,
                save_artifacts=True,
                output_dir=image_output,
            )
            results.append({
                "scan_path": str(image_path), "subject_hint": subject_hint, "status": "completed",
                "elapsed_seconds": round(time.perf_counter() - started, 2), **output_coverage(payload),
            })
        except Exception as exc:  # retain failures as benchmark data
            results.append({
                "scan_path": str(image_path), "subject_hint": subject_hint, "status": "failed",
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "error_type": type(exc).__name__, "error": str(exc),
            })
            traceback.print_exc()

        report = make_report(scan_root, settings, results, manifest_path)
        (output_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(json.dumps(make_report(scan_root, settings, results, manifest_path)["statistics"], ensure_ascii=False, indent=2))


def make_report(scan_root: Path, settings: Settings, results: list[dict], manifest_path: Path | None) -> dict:
    completed = [item for item in results if item["status"] in {"completed", "resumed"}]
    usable = [item for item in completed if item.get("has_usable_text")]
    elapsed = sorted(item["elapsed_seconds"] for item in results if "elapsed_seconds" in item)
    routes = Counter(item.get("route_mode") or "unknown" for item in completed)

    def percentile(values: list[float], ratio: float) -> float | None:
        if not values:
            return None
        return round(values[min(len(values) - 1, int((len(values) - 1) * ratio))], 2)

    return {
        "scan_root": str(scan_root),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "settings": {
            "ocr_mode": settings.ocr_mode,
            "ocr_device": settings.ocr_device,
            "math_ocr_mode": settings.math_ocr_mode,
            "formula_fallback": settings.ocr_formula_fallback_mode,
            "review_confidence": settings.ocr_review_confidence,
        },
        "statistics": {
            "image_count": len(results),
            "execution_success_rate": round(len(completed) / len(results), 4) if results else 0.0,
            "usable_text_rate": round(len(usable) / len(results), 4) if results else 0.0,
            "route_counts": dict(routes),
            "latency_p50_seconds": percentile(elapsed, 0.5),
            "latency_p95_seconds": percentile(elapsed, 0.95),
        },
        "per_image_results": results,
    }


if __name__ == "__main__":
    main()
