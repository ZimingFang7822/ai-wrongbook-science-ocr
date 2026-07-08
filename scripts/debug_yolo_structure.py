"""Debug: 查看 yolo+vl 失败图的 YOLO 布局块结构。"""
import torch  # noqa: F401
import torchvision  # noqa: F401

import sys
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
from src.services.ocr.routing import decide_structured_ocr_route_from_image  # noqa: E402

TEST_ROOT = ROOT / "data" / "demo" / "scans" / "test"

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    settings = Settings(
        ocr_mode="paddleocr_vl",
        math_ocr_mode="none",
        ocr_formula_fallback_mode="none",
        ocr_device="gpu:0",
        ocr_vl_engine="paddle",
        project_root=ROOT,
        ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )

    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or ROOT / "data" / "models" / "ocr" / "paddle",
        device="gpu:0",
    )
    line_source._load()
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or ROOT / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or ROOT / "DocLayout-YOLO-main",
        ),
    )

    test_images = [
        ("yolo+vl", "adq.jpg"),
        ("yolo+vl", "da.jpg"),
        ("yolo+vl", "qweqwe.jpg"),
        ("wholevl", "1305596cd8f93100c8001c7902bd7803.png"),
        ("wholevl", "20200729122358531.png"),
    ]

    for folder, name in test_images:
        img_path = TEST_ROOT / folder / name
        if not img_path.exists():
            continue
        print(f"{'=' * 70}")
        print(f"[{folder}] {name}")

        # 预路由
        prelim = decide_structured_ocr_route_from_image(
            general_engine="paddleocr_vl",
            image_path=img_path,
        )
        print(f"  Preliminary: use_direct_vl={prelim.use_direct_vl_page} reason={prelim.reason}")
        print(f"  CC metrics: {prelim.metrics}")

        # 分区
        result = detector.partition(img_path, expected_question_nos=None)
        blocks = result.debug.get("layout_blocks", [])
        qparts = result.question_partitions
        print(f"  Content bbox: {result.content_bbox}")
        print(f"  Question partitions: {len(qparts)}")
        print(f"  Anchor count: {result.debug.get('anchor_count', 0)}")
        print(f"  Layout blocks: {len(blocks)}")

        # 分析块类型分布
        label_counts = {}
        for b in blocks:
            lbl = b.get("label", "text")
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
        print(f"  Block labels: {label_counts}")

        # 分析题目分区与作答区域的分布
        for i, qp in enumerate(qparts):
            pr = qp.prompt_region
            ar = qp.answer_region
            pr_h = pr["y2"] - pr["y1"] if pr else 0
            ar_h = ar["y2"] - ar["y1"] if ar else 0
            print(f"    Q{qp.question_no}: prompt_h={pr_h} answer_h={ar_h} ratio={ar_h/max(1,pr_h):.2f}")

        print()

if __name__ == "__main__":
    main()
