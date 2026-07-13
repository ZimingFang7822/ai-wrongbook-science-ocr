#!/usr/bin/env python3
"""用已有 JSON 重新渲染 HTML（不需要重新跑 OCR）。"""
import json, sys
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from single_image_pipeline import render_structured_html

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

image_path = ROOT / "data" / "demo" / "scans" / "new" / "che" / "11.jpg"
output_dir = ROOT / "data" / "demo" / "generated" / "routing_test" / "11"

# 读取已有的 payload JSON（processor.run 保存的完整 payload）
payload_path = output_dir / "11_structured_ocr.json"
if not payload_path.exists():
    # fallback 到 elements-only JSON
    elements = json.loads((output_dir / "11_structured.json").read_text(encoding="utf-8"))
    payload = {"elements": elements, "routing_mode": "structured_ocr", "question_bboxes": []}
else:
    payload = json.loads(payload_path.read_text(encoding="utf-8"))

elements = payload.get("elements", payload.get("pages", [{}])[0].get("elements", []))
question_bboxes = payload.get("question_bboxes", [])
routing_mode = payload.get("routing_mode", "structured_ocr")

image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
page_w, page_h = image.size

html_path = output_dir / "11_reconstructed.html"
render_structured_html(elements, page_w, page_h, html_path, question_bboxes, routing_mode)
print(f"[HTML] {html_path}")
print(f"  elements: {len(elements)}")
print(f"  questions: {len(question_bboxes)}")
