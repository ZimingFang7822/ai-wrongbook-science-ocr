"""Check figure block counts for the 2 failing structure images."""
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
from src.services.ocr.routing import (  # noqa: E402
    classify_line,
    estimate_handwriting_ratio,
    decide_structured_ocr_route_from_image,
)

settings = Settings(
    ocr_mode="paddleocr_vl",
    math_ocr_mode="none",
    ocr_formula_fallback_mode="none",
    ocr_device="gpu:0",
    ocr_vl_engine="paddle",
    project_root=ROOT,
    ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
)
ls = PaddleOCRLineSource(cache_dir=settings.ocr_model_root, device="gpu:0")
ls._load()
det = HybridPartitionDetector(
    ocr_source=ls,
    layout_source=DocLayoutYoloBlockSource(
        cache_dir=settings.layout_model_root,
        repo_dir=settings.layout_repo_root,
    ),
)

TR = ROOT / "data" / "demo" / "scans" / "test"
test_images = [
    ("structure", "13.jpg"),
    ("structure", "xzc.jpg"),
    ("yolo+vl", "adq.jpg"),
    ("yolo+vl", "da.jpg"),
    ("yolo+vl", "qweqwe.jpg"),
]

for folder, name in test_images:
    img_path = TR / folder / name
    if not img_path.exists():
        continue
    print(f"{'=' * 70}")
    print(f"[{folder}] {name}")

    prelim = decide_structured_ocr_route_from_image(
        general_engine="paddleocr_vl", image_path=img_path,
    )
    print(f"  Preliminary: {prelim.reason} route={prelim.route_mode}")

    result = det.partition(img_path, expected_question_nos=None)
    blocks = result.debug.get("layout_blocks", [])
    lines = ls.extract_lines(img_path)
    cb = result.content_bbox
    filtered = []
    for line in lines:
        cx = (line.x1 + line.x2) / 2
        cy = (line.y1 + line.y2) / 2
        if cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]:
            filtered.append(line)
    lines = filtered

    hw_line, hw_area = estimate_handwriting_ratio(lines, blocks)
    fig_count = sum(1 for b in blocks if str(b.get("label", "")).startswith(("figure", "table", "chart")))

    # 统计 prompt vs answer 行的特征
    prompt_lines = [l for l in lines if classify_line(l) == "prompt"]
    answer_lines = [l for l in lines if classify_line(l) == "answer"]

    print(f"  total_lines={len(lines)}  HW_line={hw_line:.4f}  HW_area={hw_area:.4f}")
    print(f"  figure_blocks={fig_count}  total_blocks={len(blocks)}")
    print(f"  prompt_lines={len(prompt_lines)}  answer_lines={len(answer_lines)}")

    # 输出 answer 行的详情（这些是导致误判的行）
    if folder == "structure":
        print(f"  --- answer lines (misclassified?) ---")
        for i, line in enumerate(answer_lines):
            text = line.text.strip()[:50]
            w = line.x2 - line.x1
            h = line.y2 - line.y1
            print(f"    score={line.score:.3f} w={w:4d} h={h:3d}  {text}")

    print()
