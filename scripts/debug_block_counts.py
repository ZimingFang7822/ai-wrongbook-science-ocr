"""Quick check: wholevl vs yolo+vl block counts."""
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
    ("wholevl", "1305596cd8f93100c8001c7902bd7803.png"),
    ("wholevl", "20200729122358531.png"),
    ("wholevl", "54eee058a5b4188e8d4a5d816264a227.png"),
    ("wholevl", "9ba675d1e6216d0985eeec53633515c8.png"),
    ("yolo+vl", "adq.jpg"),
    ("yolo+vl", "da.jpg"),
    ("yolo+vl", "qweqwe.jpg"),
]

for folder, name in test_images:
    img_path = TR / folder / name
    if not img_path.exists():
        continue
    result = det.partition(img_path, expected_question_nos=None)
    blocks = result.debug.get("layout_blocks", [])
    label_counts = {}
    for b in blocks:
        lbl = b.get("label", "text")
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
    text_blocks = sum(v for k, v in label_counts.items() if "text" in k or "title" in k)
    print(f"[{folder}] {name}: total_blocks={len(blocks)} text_blocks={text_blocks} qparts={len(result.question_partitions)} labels={label_counts}")
