#!/usr/bin/env python3
"""调试脚本：输出每张test图的行级OCR分类详情，找出误判原因。"""

# ── torch 必须在 paddle 之前导入 ──
import torch  # noqa: F401
import torchvision  # noqa: F401

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from PIL import Image, ImageOps  # noqa: E402

from src.config import Settings  # noqa: E402
from src.services.document_processing.auto_partition import (  # noqa: E402
    HybridPartitionDetector,
    PaddleOCRLineSource,
    OCRLine,
)
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402
from src.services.ocr.routing import classify_line, estimate_handwriting_ratio  # noqa: E402

TEST_ROOT = ROOT / "data" / "demo" / "scans" / "test"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_test_images():
    results = []
    for folder in ["structure", "wholevl", "yolo+vl"]:
        d = TEST_ROOT / folder
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                results.append((p, folder))
    return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    images = find_test_images()
    print(f"Found {len(images)} test images\n")

    settings = Settings(
        ocr_mode="paddleocr_vl",
        math_ocr_mode="none",
        ocr_formula_fallback_mode="none",
        ocr_device="gpu:0",
        ocr_vl_engine="paddle",
        project_root=ROOT,
        ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )

    print("[INIT] Building PaddleOCR line-level OCR...")
    t0 = time.perf_counter()
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or ROOT / "data" / "models" / "ocr" / "paddle",
        device="gpu:0",
    )
    line_source._load()
    print(f"[INIT] Line OCR ready ({time.perf_counter() - t0:.1f}s)")

    print("[INIT] Building partition detector (YOLO)...")
    t1 = time.perf_counter()
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or ROOT / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or ROOT / "DocLayout-YOLO-main",
        ),
    )
    print(f"[INIT] Partition detector ready ({time.perf_counter() - t1:.1f}s)\n")

    for image_path, folder in images:
        rel = image_path.relative_to(TEST_ROOT)
        print(f"{'=' * 70}")
        print(f"[{folder}] {rel}")

        try:
            result = detector.partition(image_path, expected_question_nos=None)
            cb = result.content_bbox
            raw_lines = line_source.extract_lines(image_path)
            # 过滤行到 content_bbox
            lines = []
            for line in raw_lines:
                cx = (line.x1 + line.x2) / 2
                cy = (line.y1 + line.y2) / 2
                if cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]:
                    lines.append(line)

            hw_line_ratio, hw_area_ratio = estimate_handwriting_ratio(lines)
            print(f"  content_bbox={cb}  total_lines={len(lines)}")
            print(f"  HW line_ratio={hw_line_ratio:.4f}  area_ratio={hw_area_ratio:.4f}")
            print(f"  {'─' * 66}")

            # 输出每行的分类详情
            for i, line in enumerate(lines):
                cls = classify_line(line)
                w = line.x2 - line.x1
                h = line.y2 - line.y1
                text_preview = line.text[:60].replace("\n", " ")
                marker = "  " if cls == "prompt" else ">>"
                print(f"  {marker} [{i:3d}] score={line.score:.3f} w={w:4d} h={h:3d}  {cls:6s}  {text_preview}")

            print()
        except Exception as exc:
            print(f"  [ERROR] {exc}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
