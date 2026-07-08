#!/usr/bin/env python3
"""单图完整流程：路由决策 → OCR识别 → HTML重建（带公式渲染）。

走完整的三路路由流程，不跳过任何步骤。
"""

# ── torch 必须在 paddle 之前导入 ──
import torch  # noqa: F401
import torchvision  # noqa: F401

import base64
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from src.config import Settings  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402
from src.services.document_processing.auto_partition import (  # noqa: E402
    HybridPartitionDetector,
    PaddleOCRLineSource,
    OCRLine,
    ANSWER_PREFIXES,
    PROMPT_KEYWORDS,
    OPTION_PATTERNS,
)
from src.services.document_processing.doclayout import (  # noqa: E402
    DIAGRAM_BLOCK_LABELS,
    DocLayoutYoloBlockSource,
    LayoutBlock,
)
from src.services.document_processing.image_preprocessor import detect_content_bbox  # noqa: E402
from src.services.ocr.routing import (  # noqa: E402
    ROUTE_STRUCTURED_OCR,
    ROUTE_WHOLE_VL,
    ROUTE_YOLO_BLOCK_VL,
    classify_line,
    estimate_handwriting_ratio,
    decide_structured_ocr_route,
    decide_structured_ocr_route_from_image,
)

# ── 复用脚本的 HTML 渲染逻辑 ──
sys.path.insert(0, str(ROOT / "scripts"))
from vl_yolo_hybrid_reconstruct import (  # noqa: E402
    render_html,
    detect_student_info_region,
    process_full_page_vl,
    process_yolo_block_vl,
    run_line_ocr,
    detect_layout_blocks,
)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    image_path = Path(r"data\demo\scans\new\phy\adq.jpg").resolve()
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return

    output_dir = ROOT / "data" / "demo" / "generated" / "routing_test" / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crops"

    settings = Settings(
        ocr_mode="paddleocr_vl",
        math_ocr_mode="none",
        ocr_formula_fallback_mode="none",
        ocr_device="gpu:0",
        ocr_vl_engine="paddle",
        project_root=ROOT,
        ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )

    # ── 初始化 ──
    print("[INIT] Building PaddleOCR-VL adapter...")
    t0 = time.perf_counter()
    adapter = build_ocr_adapter(settings)
    vl_adapter = adapter.general
    predictor = vl_adapter._load()
    print(f"[INIT] VL ready ({time.perf_counter() - t0:.1f}s)")

    print("[INIT] Building PaddleOCR line-level OCR...")
    t1 = time.perf_counter()
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or ROOT / "data" / "models" / "ocr" / "paddle",
        device="gpu:0",
    )
    line_source._load()
    print(f"[INIT] Line OCR ready ({time.perf_counter() - t1:.1f}s)")

    print("[INIT] Building partition detector (YOLO)...")
    t2 = time.perf_counter()
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or ROOT / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or ROOT / "DocLayout-YOLO-main",
        ),
    )
    print(f"[INIT] Partition detector ready ({time.perf_counter() - t2:.1f}s)\n")

    print(f"{'=' * 60}")
    print(f"[IMAGE] {image_path.name}")

    # ── Step 1: 预路由（连通组件）──
    print("\n[Step 1] Preliminary routing (connected components)...")
    preliminary = decide_structured_ocr_route_from_image(
        general_engine="paddleocr_vl",
        image_path=image_path,
    )
    print(f"  use_direct_vl_page={preliminary.use_direct_vl_page}")
    print(f"  reason={preliminary.reason}")
    print(f"  route_mode={preliminary.route_mode}")
    print(f"  metrics={preliminary.metrics}")

    # ── Step 2: 行级 OCR ──
    print("\n[Step 2] Line-level OCR...")
    t_line = time.perf_counter()
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    ocr_lines = run_line_ocr(line_source, image_path)
    student_info = detect_student_info_region(ocr_lines, image.size)
    print(f"  {len(ocr_lines)} lines ({time.perf_counter() - t_line:.1f}s)")
    if student_info:
        print(f"  student_info: {student_info}")

    # ── Step 3: 分区 + 行级路由 ──
    print("\n[Step 3] Partition + line-level routing...")
    result = detector.partition(image_path, expected_question_nos=None)
    cb = result.content_bbox
    filtered_lines = []
    for line in ocr_lines:
        cx = (line.x1 + line.x2) / 2
        cy = (line.y1 + line.y2) / 2
        if cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]:
            filtered_lines.append(line)
    layout_blocks = result.debug.get("layout_blocks", [])

    routing = decide_structured_ocr_route(
        general_engine="paddleocr_vl",
        lines=filtered_lines,
        content_bbox=result.content_bbox,
        question_partition_count=len(result.question_partitions),
        anchor_count=int(result.debug.get("anchor_count", 0)),
        layout_blocks=layout_blocks,
        preliminary_route_mode=preliminary.route_mode,
    )

    hw_line = routing.metrics.get("handwriting_line_ratio", 0.0)
    hw_area = routing.metrics.get("handwriting_area_ratio", 0.0)
    fig_count = routing.metrics.get("figure_block_count", 0)
    print(f"  route_mode={routing.route_mode}")
    print(f"  reason={routing.reason}")
    print(f"  total_lines={routing.metrics.get('total_lines', 0)}")
    print(f"  HW line_ratio={hw_line:.4f}  area_ratio={hw_area:.4f}")
    print(f"  figure_blocks={fig_count}")
    print(f"  question_partitions={len(result.question_partitions)}")

    # ── Step 4: 根据路由执行 OCR ──
    print(f"\n[Step 4] Execute OCR (route={routing.route_mode})...")

    if routing.route_mode == ROUTE_WHOLE_VL:
        print("  → Full page VL mode")
        t_vl = time.perf_counter()
        elements = process_full_page_vl(image, predictor, image_path, crops_dir, ocr_lines)
        print(f"  {len(elements)} elements ({time.perf_counter() - t_vl:.1f}s)")
        routing_mode = "full_page_vl"
    elif routing.route_mode == ROUTE_YOLO_BLOCK_VL:
        print("  → YOLO block VL mode")
        t_yolo = time.perf_counter()
        blocks = detect_layout_blocks(image_path)
        print(f"  YOLO: {len(blocks)} blocks ({time.perf_counter() - t_yolo:.1f}s)")
        elements = process_yolo_block_vl(blocks, image, predictor, crops_dir, ocr_lines)
        print(f"  {len(elements)} elements ({time.perf_counter() - t_yolo:.1f}s)")
        routing_mode = "yolo_block_vl"
    else:
        print("  → Structured OCR mode (not implemented for HTML rebuild)")
        print("  Falling back to YOLO block VL for HTML rendering")
        blocks = detect_layout_blocks(image_path)
        elements = process_yolo_block_vl(blocks, image, predictor, crops_dir, ocr_lines)
        routing_mode = "structured_ocr_fallback"

    # 统计
    answer_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "answer")
    prompt_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "prompt")
    fig_count_actual = sum(1 for e in elements if e["type"] == "figure")
    print(f"  prompt={prompt_count}  answer={answer_count}  figure={fig_count_actual}")

    # ── Step 5: 保存 JSON + HTML ──
    print("\n[Step 5] Save outputs...")
    json_path = output_dir / f"{image_path.stem}_structured.json"
    html_path = output_dir / f"{image_path.stem}_reconstructed.html"

    json_path.write_text(json.dumps(elements, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [JSON] {json_path}")

    page_w, page_h = image.size
    render_html(elements, page_w, page_h, html_path, student_info, routing_mode)
    print(f"  [HTML] {html_path}")

    print(f"\nDone! Output in: {output_dir}")


if __name__ == "__main__":
    main()
