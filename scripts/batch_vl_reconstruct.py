#!/usr/bin/env python3
"""批量对 new 目录下所有图片跑 VL OCR 并重建 HTML。"""

# ── torch 必须在 paddle 之前导入 ──
import torch  # noqa: F401
import torchvision  # noqa: F401

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

sys.path.insert(0, str(ROOT / "scripts"))

from src.config import Settings  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402
from render_vl_layout_pdf import render_html  # noqa: E402

SCAN_ROOT = ROOT / "data" / "demo" / "scans" / "new"
OUTPUT_ROOT = ROOT / "data" / "demo" / "generated" / "vl_reconstruct"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(root: Path) -> list[Path]:
    """递归查找所有图片，排除文件名含下划线前缀的辅助文件。"""
    results = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.name.startswith("_"):
            continue
        results.append(p)
    return results


def get_subject_hint(image_path: Path) -> str:
    """根据父目录名推断学科。"""
    parent = image_path.parent.name.lower()
    if parent in ("math",):
        return "math"
    if parent in ("che", "chemistry"):
        return "chemistry"
    if parent in ("phy", "physics"):
        return "physics"
    return "auto"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    images = find_images(SCAN_ROOT)
    print(f"Found {len(images)} images to process")
    for i, img in enumerate(images):
        print(f"  [{i+1:2d}/{len(images)}] {img.relative_to(SCAN_ROOT)}")
    print()

    # 构建 VL 适配器（只构建一次，复用）
    settings = Settings(
        ocr_mode="vl",
        math_ocr_mode="none",
        ocr_formula_fallback_mode="none",
        ocr_device="gpu:0",
        ocr_vl_engine="paddle",
        project_root=ROOT,
        ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )
    print("[INIT] Building PaddleOCR-VL adapter...")
    t0 = time.perf_counter()
    adapter = build_ocr_adapter(settings)
    vl_adapter = adapter.general
    predictor = vl_adapter._load()
    print(f"[INIT] Ready ({time.perf_counter() - t0:.1f}s)\n")

    success = 0
    failed = 0

    for i, image_path in enumerate(images):
        rel = image_path.relative_to(SCAN_ROOT)
        stem = image_path.stem
        # 输出目录: vl_reconstruct/<相对路径的父目录>/<stem>/
        out_dir = OUTPUT_ROOT / image_path.parent.relative_to(SCAN_ROOT) / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_json_path = out_dir / f"{stem}_vl_raw.json"
        html_path = out_dir / f"{stem}_reconstructed.html"

        print(f"[{i+1:2d}/{len(images)}] {rel}")

        # 检查是否已有 raw JSON（跳过 VL 推理）
        if raw_json_path.exists():
            print(f"  [SKIP] VL JSON already exists, using cached result")
        else:
            print(f"  [VL] Running PaddleOCR-VL...")
            t1 = time.perf_counter()
            try:
                output = list(predictor.predict(str(image_path)))
                if not output:
                    print(f"  [FAIL] No output")
                    failed += 1
                    continue
                first = output[0]
                raw_result = getattr(first, "json", None)
                if not isinstance(raw_result, dict):
                    print(f"  [FAIL] No JSON payload")
                    failed += 1
                    continue
                raw_json_path.write_text(
                    __import__("json").dumps(raw_result, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                dt = time.perf_counter() - t1
                rows = raw_result.get("res", raw_result).get("parsing_res_list", [])
                print(f"  [VL] {len(rows)} blocks in {dt:.1f}s")
            except Exception as exc:
                print(f"  [FAIL] {type(exc).__name__}: {exc}")
                traceback.print_exc()
                failed += 1
                continue

        # 重建 HTML
        try:
            import json
            raw_result = json.loads(raw_json_path.read_text(encoding="utf-8"))
            render_html(raw_result, html_path)
            print(f"  [HTML] {html_path.relative_to(ROOT)}")
            success += 1
        except Exception as exc:
            print(f"  [FAIL] HTML render: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'=' * 64}")
    print(f"DONE! Success: {success}, Failed: {failed}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    main()
