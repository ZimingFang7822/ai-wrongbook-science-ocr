"""单图完整 OCR 脚本：对指定图片执行完整的 UnifiedScienceOCRProcessor 流水线。

用法：
    python scripts/ocr_single_image.py <image_path>
    python scripts/ocr_single_image.py <image_path> --subject math
    python scripts/ocr_single_image.py <image_path> --output-dir data/demo/generated/single_ocr
    python scripts/ocr_single_image.py <image_path> --force-vl       # 强制走 VL 直通模式
"""

# ── 关键：torch 必须在 paddle 之前导入，否则 Windows 上 shm.dll 加载失败 ──
import torch  # noqa: F401
import torchvision  # noqa: F401

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

# ── 项目路径配置 ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from src.config import Settings  # noqa: E402
from src.services.ocr import routing as ocr_routing  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource  # noqa: E402
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor  # noqa: E402


def build_full_processor(settings: Settings):
    """构建完整的 UnifiedScienceOCRProcessor 处理流水线 (VL-first)。"""
    ocr_adapter = build_ocr_adapter(settings)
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
        ocr_adapter=ocr_adapter,
        review_confidence=settings.ocr_review_confidence,
        project_root=settings.project_root,
    )
    return processor


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(description="Single-image Full-Pipeline OCR")
    parser.add_argument("image", help="Path to the image file")
    parser.add_argument(
        "--subject",
        default="math",
        choices=["math", "chemistry", "physics"],
        help="Subject hint for OCR (default: math)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: data/demo/generated/single_ocr/<stem>)",
    )
    parser.add_argument(
        "--force-vl",
        action="store_true",
        help="Force direct VL page OCR, bypassing structured OCR routing",
    )
    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return

    stem = image_path.stem
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "data" / "demo" / "generated" / "single_ocr" / stem
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force_vl:
        # Monkey-patch 路由函数，强制返回 use_direct_vl_page=True
        _original_decide = ocr_routing.decide_structured_ocr_route_from_image

        def _force_vl_decision(*, general_engine, image_path):
            metrics = ocr_routing._connected_component_metrics(Path(image_path))
            return ocr_routing.StructuredOCRRoutingDecision(
                use_direct_vl_page=True,
                reason="forced_direct_vl",
                metrics=metrics,
            )

        ocr_routing.decide_structured_ocr_route_from_image = _force_vl_decision
        # unified_ocr 模块内部已经 import 了该函数引用，需要同步替换
        from src.services.document_processing import unified_ocr as _unified_ocr_mod
        _unified_ocr_mod.decide_structured_ocr_route_from_image = _force_vl_decision
        print("=" * 64)
        print("Single-Image FULL-PIPELINE OCR  [FORCE VL PAGE MODE]")
        print(f"  Pipeline: PaddleOCR-VL (direct page parsing, NO structured OCR)")
        print(f"  Image   : {image_path}")
        print(f"  Subject : {args.subject}")
        print(f"  Output  : {output_dir}")
        print("=" * 64)
    else:
        print("=" * 64)
        print("Single-Image FULL-PIPELINE OCR")
        print(f"  Pipeline: PaddleOCR-VL -> DocLayout-YOLO -> Partition -> StructuredOCR")
        print(f"  Image   : {image_path}")
        print(f"  Subject : {args.subject}")
        print(f"  Output  : {output_dir}")
        print("=" * 64)

    settings = Settings(
        ocr_mode="vl",
        math_ocr_mode="hmer",
        ocr_formula_fallback_mode="pix2tex",
        project_root=ROOT,
    )

    print("\n[INIT] Building full pipeline...")
    t0 = time.perf_counter()
    try:
        processor = build_full_processor(settings)
    except Exception as exc:
        print(f"[FATAL] Pipeline construction failed: {exc}")
        traceback.print_exc()
        return
    elapsed_init = time.perf_counter() - t0
    print(f"[INIT] Pipeline ready ({elapsed_init:.1f}s)\n")

    print(f"[RUN] Processing {image_path.name}...")
    t1 = time.perf_counter()
    try:
        payload = processor.run(
            scan_path=image_path,
            expected_question_nos=None,
            subject_hint=args.subject,
            save_artifacts=True,
            output_dir=output_dir,
        )
        dt = time.perf_counter() - t1
        elem_count = payload.get("element_count", 0)
        doc_type = payload.get("document_type", "unknown")
        print(f"\n[OK] {elem_count} elements | {doc_type} | {dt:.1f}s")

        # 打印识别出的文本内容
        elements = payload.get("elements", [])
        if elements:
            print(f"\n{'─' * 64}")
            print("OCR Results:")
            print(f"{'─' * 64}")
            for i, elem in enumerate(elements, 1):
                elem_type = elem.get("type", "unknown")
                text = elem.get("ocr_text", "").strip()
                latex = elem.get("latex", "") or ""
                latex = latex.strip() if latex else ""
                bbox = elem.get("bbox", [])
                confidence = elem.get("confidence", "")
                risk_flags = elem.get("risk_flags", [])
                print(f"\n[{i}] type={elem_type} bbox={bbox} conf={confidence}")
                if text:
                    print(f"    text: {text}")
                if latex:
                    print(f"    latex: {latex}")
                if risk_flags:
                    print(f"    risk: {risk_flags}")
        else:
            print("\n[WARN] No elements extracted.")

        # 打印 question_bboxes
        q_bboxes = payload.get("question_bboxes", [])
        if q_bboxes:
            print(f"\n{'─' * 64}")
            print(f"Question BBoxes ({len(q_bboxes)}):")
            for qb in q_bboxes:
                print(f"  Q{qb.get('question_no')}: bbox={qb.get('bbox')}")

        # 打印 layout debug 信息
        layout_debug = payload.get("layout_debug", {})
        if layout_debug:
            print(f"\n{'─' * 64}")
            print("Layout Debug:")
            print(f"  hw_regions: {layout_debug.get('hw_region_count', 0)}")
            print(f"  hw_dense  : {layout_debug.get('hw_dense_count', 0)}")
            print(f"  hw_sparse : {layout_debug.get('hw_sparse_count', 0)}")
            print(f"  enhanced  : {layout_debug.get('enhanced_count', 0)}")

        # artifacts
        artifacts = payload.get("artifacts", {})
        if artifacts:
            print(f"\n{'─' * 64}")
            print("Artifacts:")
            for key, val in artifacts.items():
                print(f"  {key}: {val}")

        print(f"\n{'=' * 64}")
        print(f"DONE! {elem_count} elements in {dt:.1f}s")
        print(f"Output: {output_dir}")
        print(f"{'=' * 64}")

    except Exception as exc:
        dt = time.perf_counter() - t1
        print(f"\n[FAIL] {type(exc).__name__}: {exc} ({dt:.1f}s)")
        traceback.print_exc()


if __name__ == "__main__":
    main()
