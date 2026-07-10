"""
Baseline OCR 评估脚本
====================
选定 3~5 张代表图片，跑当前 structured OCR，保存 json / overlay / patches。

产物目录: baseline_outputs/
  ├── <image_stem>/
  │   ├── <image_stem>_structured_ocr.json      # 完整结构化 OCR 结果
  │   ├── <image_stem>_structured_ocr_overlay.png # 彩色区域标注叠加图
  │   ├── patches/                               # 每个元素的裁剪小图
  │   └── _original_scan_preview.png             # 原图预览
  └── baseline_notes.md                          # 典型错误标记（手动/视觉模型评价后生成）

用法:
    python scripts/run_baseline_ocr.py                    # 跑全部 baseline 图片
    python scripts/run_baseline_ocr.py --list              # 列出选定的图片
    python scripts/run_baseline_ocr.py --image data/demo/scans/new/math/xxx.png  # 单张
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

# IMPORTANT: import torch/torchvision BEFORE paddle to avoid DLL conflicts on Windows.
# Paddle's CPU DLLs can shadow torch's CUDA DLLs in the search path.
import torch  # noqa: E402,F401
import torchvision  # noqa: E402,F401

from src.config import Settings  # noqa: E402
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource  # noqa: E402
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402


# ============================================================
# 代表图片选择 —— 覆盖各类典型错误场景
# ============================================================
# 选择标准：
#   - 数学试卷：极限符号(lim)、积分、分式、多行推导 → 覆盖公式拆分/乱码问题
#   - 化学试卷：化学式、反应方程 → 覆盖 Paddle 公式乱码
#   - 物理试卷：物理公式、单位 → 覆盖混合文本公式
#
BASELINE_IMAGES = [
    # 数学 - 主要基准图（含极限、积分、分式、多行推导）
    {
        "path": ROOT / "data" / "demo" / "scans" / "new" / "math" / "20200729122358531.png",
        "subject": "math",
        "description": "数学大题：极限/积分/分式/多行推导，覆盖全部典型错误模式",
        "expected_errors": [
            "lim 和 x→0 被拆",
            "积分上下限被拆",
            "分式横线单独成框",
            "Paddle 把公式识别成乱码",
            "答案区多行推导顺序错",
        ],
    },
    # 数学 - 辅助图（选择题/填空题，公式密集）
    {
        "path": ROOT / "data" / "demo" / "scans" / "new" / "math" / "9ba675d1e6216d0985eeec53633515c8.png",
        "subject": "math",
        "description": "数学选择/填空：公式密集排列，检测公式拆分和识别准确度",
        "expected_errors": [
            "lim 和 x→0 被拆",
            "分式横线单独成框",
            "Paddle 把公式识别成乱码",
        ],
    },
    # 化学 - 化学方程式和离子式
    {
        "path": ROOT / "data" / "demo" / "scans" / "new" / "che" / "11.jpg",
        "subject": "chemistry",
        "description": "化学试卷：化学方程式、离子式、沉淀符号",
        "expected_errors": [
            "Paddle 把公式识别成乱码",
            "下标上标丢失",
        ],
    },
    # 物理 - 物理公式和单位
    {
        "path": ROOT / "data" / "demo" / "scans" / "new" / "phy" / "da.jpg",
        "subject": "physics",
        "description": "物理试卷：物理公式、单位换算、矢量符号",
        "expected_errors": [
            "Paddle 把公式识别成乱码",
            "希腊字母错误",
            "单位与数字被拆",
        ],
    },
    # 数学 - 另一种排版风格
    {
        "path": ROOT / "data" / "demo" / "scans" / "new" / "math" / "54eee058a5b4188e8d4a5d816264a227.png",
        "subject": "math",
        "description": "数学另一种排版：解答题手写答案区",
        "expected_errors": [
            "答案区多行推导顺序错",
            "分式横线单独成框",
            "Paddle 把公式识别成乱码",
        ],
    },
]


def get_baseline_images() -> list[dict]:
    """返回所有可用的 baseline 图片（自动过滤不存在的文件）"""
    available = []
    for item in BASELINE_IMAGES:
        p = Path(item["path"])
        if p.exists():
            available.append({**item, "path": p})
        else:
            print(f"[WARN] Baseline image not found, skipping: {p}")
    return available


def build_processor(settings: Settings):
    """构建完整的 UnifiedScienceOCRProcessor 处理流水线"""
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
    return processor


def save_original_preview(image_path: Path, output_dir: Path) -> Path:
    """保存原图缩略预览"""
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    # 缩放到最大 1200px 宽
    if img.width > 1200:
        ratio = 1200 / img.width
        new_size = (1200, int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    preview_path = output_dir / "_original_scan_preview.png"
    img.save(preview_path)
    return preview_path


def run_single_baseline(
    image_info: dict,
    processor: UnifiedScienceOCRProcessor,
    output_base: Path,
) -> dict:
    """对单张图片跑 structured OCR 并保存全部产物"""
    image_path = image_info["path"]
    subject_hint = image_info["subject"]
    stem = image_path.stem
    output_dir = output_base / stem
    # 清理旧结果（保证 baseline 可复现）
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[BASELINE] Processing: {image_path.name}")
    print(f"  Subject: {subject_hint}")
    print(f"  Description: {image_info['description']}")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}")

    t0 = time.perf_counter()

    # 保存原图预览
    save_original_preview(image_path, output_dir)

    # 跑 structured OCR
    payload = processor.run(
        scan_path=image_path,
        expected_question_nos=[],
        subject_hint=subject_hint,
        save_artifacts=True,
        output_dir=output_dir,
    )

    elapsed = time.perf_counter() - t0

    # 汇总统计
    elements = payload.get("elements", [])
    type_counts = {}
    risk_flag_counts = {}
    low_confidence_count = 0
    for el in elements:
        t = el.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
        for flag in el.get("risk_flags", []):
            risk_flag_counts[flag] = risk_flag_counts.get(flag, 0) + 1
        if el.get("confidence", 1.0) < 0.75:
            low_confidence_count += 1

    summary = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "subject": subject_hint,
        "description": image_info["description"],
        "expected_errors": image_info.get("expected_errors", []),
        "output_dir": str(output_dir),
        "elapsed_seconds": round(elapsed, 2),
        "element_count": len(elements),
        "element_type_counts": type_counts,
        "low_confidence_count": low_confidence_count,
        "risk_flag_summary": risk_flag_counts,
        "artifacts": payload.get("artifacts", {}),
    }

    # 保存单图汇总
    summary_path = output_dir / "_baseline_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  Done in {elapsed:.1f}s | {len(elements)} elements | types: {type_counts}")
    print(f"  Low confidence: {low_confidence_count} | Risk flags: {risk_flag_counts}")

    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(description="Run baseline structured OCR on representative images.")
    parser.add_argument("--list", action="store_true", help="List selected baseline images and exit.")
    parser.add_argument("--image", help="Path to a single additional image to process.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "baseline_outputs"),
        help="Base directory for baseline outputs. Default: baseline_outputs/",
    )
    args = parser.parse_args()

    baseline_images = get_baseline_images()

    if args.list:
        print("\nBaseline Images Selected:")
        print("-" * 60)
        for i, info in enumerate(baseline_images, 1):
            exists = "✓" if info["path"].exists() else "✗ MISSING"
            print(f"  [{i}] {exists} {info['path'].name}")
            print(f"      Subject: {info['subject']} | {info['description']}")
            print(f"      Expected errors: {', '.join(info.get('expected_errors', []))}")
            print()
        print(f"Total: {len(baseline_images)} images")
        return

    # 构建处理器
    settings = Settings(
        ocr_mode="local",
        project_root=ROOT,
        math_ocr_mode="texteller",
        ocr_formula_fallback_mode="hmer",
        ocr_subject_profile="auto",
    )
    processor = build_processor(settings)

    output_base = Path(args.output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    # 处理每张 baseline 图片
    for image_info in baseline_images:
        try:
            summary = run_single_baseline(image_info, processor, output_base)
            all_summaries.append(summary)
        except Exception as exc:
            print(f"[ERROR] Failed to process {image_info['path'].name}: {exc}")
            import traceback
            traceback.print_exc()
            all_summaries.append({
                "image_name": image_info["path"].name,
                "error": str(exc),
            })

    # 处理额外指定的图片
    if args.image:
        extra_path = Path(args.image).resolve()
        if extra_path.exists():
            extra_info = {
                "path": extra_path,
                "subject": "math",
                "description": "(user-specified extra image)",
                "expected_errors": [],
            }
            try:
                summary = run_single_baseline(extra_info, processor, output_base)
                all_summaries.append(summary)
            except Exception as exc:
                print(f"[ERROR] Failed to process {extra_path.name}: {exc}")
                all_summaries.append({"image_name": extra_path.name, "error": str(exc)})
        else:
            print(f"[WARN] Extra image not found: {extra_path}")

    # 写入总报告
    report = {
        "baseline_created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_images": len(baseline_images) + (1 if args.image and Path(args.image).exists() else 0),
        "successful": sum(1 for s in all_summaries if "error" not in s),
        "failed": sum(1 for s in all_summaries if "error" in s),
        "settings": {
            "ocr_mode": settings.ocr_mode,
            "math_ocr_mode": settings.math_ocr_mode,
            "formula_fallback": settings.ocr_formula_fallback_mode,
        },
        "per_image": all_summaries,
    }
    report_path = output_base / "_baseline_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"BASELINE COMPLETE")
    print(f"  Report: {report_path}")
    print(f"  Output dir: {output_base}")
    print(f"  Successful: {report['successful']}/{report['total_images']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
