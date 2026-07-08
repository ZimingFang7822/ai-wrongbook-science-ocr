#!/usr/bin/env python3
"""调试 VL 报错"""
import torch  # noqa
import torchvision  # noqa
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
sys.path.insert(0, str(API_ROOT))

from src.config import Settings
from src.services.ocr.factory import build_ocr_adapter

settings = Settings(
    ocr_mode="paddleocr_vl",
    math_ocr_mode="none",
    ocr_formula_fallback_mode="none",
    ocr_device="gpu:0",
    ocr_vl_engine="paddle",
    project_root=ROOT,
    ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
)
adapter = build_ocr_adapter(settings)
vl = adapter.general
vl._load()

image_path = Path(r"D:\py\fzm\ai-wrongbook-demo\ai-wrongbook-demo\ai-wrongbook-demo\data\demo\scans\new\1wa.jpg")
try:
    result = vl.predict_page_layout(image_path)
    print(f"SUCCESS: type={type(result)}")
except Exception as e:
    traceback.print_exc()
    print(f"ERROR: {type(e).__name__}: {e}")
