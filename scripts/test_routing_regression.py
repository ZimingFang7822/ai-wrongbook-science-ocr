#!/usr/bin/env python3
"""三路路由回归测试：用 test 文件夹下的图片验证路由分类是否正确。

预期分类（用户已手动分好）：
  - structure/  → 结构化OCR路线（手写极低，纯印刷试卷）
  - wholevl/    → 全图VL路线（手写面积大）
  - yolo+vl/    → YOLO+VL块级路线（混合）

脚本对每张图运行行级OCR + 路由决策，输出实际路由 vs 预期路由的对比。
"""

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

from src.config import Settings  # noqa: E402
from src.services.document_processing.auto_partition import (  # noqa: E402
    HybridPartitionDetector,
    PaddleOCRLineSource,
)
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402
from src.services.document_processing.image_preprocessor import detect_content_bbox  # noqa: E402
from src.services.ocr.routing import (  # noqa: E402
    ROUTE_STRUCTURED_OCR,
    ROUTE_WHOLE_VL,
    ROUTE_YOLO_BLOCK_VL,
    decide_structured_ocr_route,
    decide_structured_ocr_route_from_image,
)

TEST_ROOT = ROOT / "data" / "demo" / "scans" / "test"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 文件夹名 → 预期路由模式
EXPECTED_ROUTES = {
    "structure": ROUTE_STRUCTURED_OCR,
    "wholevl": ROUTE_WHOLE_VL,
    "yolo+vl": ROUTE_YOLO_BLOCK_VL,
}

ROUTE_LABELS = {
    ROUTE_STRUCTURED_OCR: "structured_ocr",
    ROUTE_WHOLE_VL: "whole_vl",
    ROUTE_YOLO_BLOCK_VL: "yolo_block_vl",
}


def find_test_images() -> list[tuple[Path, str, str]]:
    """返回 (image_path, folder_name, expected_route) 列表。"""
    results = []
    for folder_name, expected_route in EXPECTED_ROUTES.items():
        folder = TEST_ROOT / folder_name
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                results.append((p, folder_name, expected_route))
    return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    images = find_test_images()
    if not images:
        print("[ERROR] No test images found under", TEST_ROOT)
        return

    print(f"Found {len(images)} test images\n")

    # ── 初始化行级 OCR ──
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

    # ── 逐图测试 ──
    passed = 0
    failed = 0
    results = []

    for image_path, folder_name, expected_route in images:
        rel = image_path.relative_to(TEST_ROOT)
        print(f"{'─' * 60}")
        print(f"[TEST] {rel}")
        print(f"  Expected: {ROUTE_LABELS[expected_route]}")

        try:
            # 预路由（连通组件，作为后备机制）
            preliminary = decide_structured_ocr_route_from_image(
                general_engine="paddleocr_vl",
                image_path=image_path,
            )

            # 行级 OCR + 分区 + 三路路由
            result = detector.partition(image_path, expected_question_nos=None)
            lines = line_source.extract_lines(image_path)
            # 过滤行到 content_bbox
            cb = result.content_bbox
            filtered = []
            for line in lines:
                cx = (line.x1 + line.x2) / 2
                cy = (line.y1 + line.y2) / 2
                if cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]:
                    filtered.append(line)
            lines = filtered
            layout_blocks = result.debug.get("layout_blocks", [])

            decision = decide_structured_ocr_route(
                general_engine="paddleocr_vl",
                lines=lines,
                content_bbox=result.content_bbox,
                question_partition_count=len(result.question_partitions),
                anchor_count=int(result.debug.get("anchor_count", 0)),
                layout_blocks=layout_blocks,
                preliminary_route_mode=preliminary.route_mode,
            )
            actual_route = decision.route_mode
            metrics = decision.metrics
            reason = decision.reason

            label = ROUTE_LABELS.get(actual_route, actual_route)
            ok = actual_route == expected_route
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1

            hw_line = metrics.get("handwriting_line_ratio", 0.0)
            hw_area = metrics.get("handwriting_area_ratio", 0.0)
            total_lines = metrics.get("total_lines", 0)

            print(f"  Actual:   {label}")
            print(f"  Reason:   {reason}")
            print(f"  Lines={total_lines}  HW_line={hw_line:.4f}  HW_area={hw_area:.4f}")
            print(f"  [{status}]")

            results.append({
                "image": str(rel),
                "folder": folder_name,
                "expected": ROUTE_LABELS[expected_route],
                "actual": label,
                "reason": reason,
                "total_lines": total_lines,
                "hw_line_ratio": hw_line,
                "hw_area_ratio": hw_area,
                "passed": ok,
            })

        except Exception as exc:
            print(f"  [ERROR] {exc}")
            import traceback
            traceback.print_exc()
            failed += 1
            results.append({
                "image": str(rel),
                "folder": folder_name,
                "expected": ROUTE_LABELS[expected_route],
                "actual": "ERROR",
                "reason": str(exc),
                "passed": False,
            })

    # ── 汇总 ──
    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed, {len(images)} total\n")
    print(f"{'Image':<55} {'Expected':<16} {'Actual':<16} {'Result'}")
    print(f"{'─' * 100}")
    for r in results:
        img = r["image"][:52] + "..." if len(r["image"]) > 55 else r["image"]
        status = "PASS" if r["passed"] else "FAIL"
        print(f"{img:<55} {r['expected']:<16} {r['actual']:<16} {status}")

    # 保存 JSON 结果
    import json
    report_path = TEST_ROOT / "_routing_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
