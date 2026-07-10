#!/usr/bin/env python3
"""将 PaddleOCR-VL 原始 JSON 渲染为 HTML（MathJax 渲染公式），保留空间结构和边框。"""

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

BLOCK_COLORS = {
    "display_formula": "#2563eb",
    "formula": "#dc2626",
    "title": "#1f77b4",
    "plain text": "#059669",
    "number": "#d97706",
    "footer": "#6b7280",
    "header": "#0f766e",
}


def escape_html(text):
    return html.escape(text, quote=False)


def is_formula_label(label):
    return label in ("display_formula", "formula", "isolate_formula", "formula_caption")


def build_block_html(row):
    text = str(row.get("block_content", "")).strip()
    bbox = row.get("block_bbox")
    label = row.get("block_label") or "text"
    if not text or not isinstance(bbox, list) or len(bbox) != 4:
        return ""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w = x2 - x1
    h = y2 - y1
    color = BLOCK_COLORS.get(label, "#9ca3af")
    if is_formula_label(label):
        latex = text
        if not latex.strip().startswith("$$") and not latex.strip().startswith("\\("):
            latex = "$$" + latex + "$$"
        content_html = escape_html(latex)
        font_size = "1.1em"
    else:
        content_html = escape_html(text)
        font_size = "0.85em"
    return (
        '    <div class="block" style="'
        f"left:{x1}px;top:{y1}px;width:{w}px;height:{h}px;"
        f'border-color:{color};">'
        f'<div class="block-label" style="background:{color};">{escape_html(label)}</div>'
        f'<div class="block-content" style="font-size:{font_size};">'
        f"{content_html}"
        "</div></div>"
    )


def render_html(raw_result, output_path):
    result = raw_result["res"] if "res" in raw_result else raw_result
    page_w = int(result["width"])
    page_h = int(result["height"])
    rows = sorted(
        result.get("parsing_res_list", []),
        key=lambda item: (
            item.get("block_order") if item.get("block_order") is not None else 999,
            item.get("block_id") if item.get("block_id") is not None else 0,
        ),
    )
    block_divs = "\n".join(build_block_html(r) for r in rows if build_block_html(r))

    html_str = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>VL OCR Reconstruction</title>
<script>
window.MathJax = {
  tex: {
    inlineMath: [['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$']],
    processEscapes: true,
    packages: {'[+]': ['ams', 'amscd', 'mathtools']}
  },
  svg: { fontCache: 'global' },
  startup: {
    ready: () => {
      MathJax.startup.defaultReady();
      MathJax.startup.promise.then(() => {
        document.getElementById('status').style.display = 'none';
      });
    }
  }
};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  background: #e5e7eb;
  font-family: "Microsoft YaHei", "SimHei", "Noto Sans SC", sans-serif;
}
#status {
  position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
  background: #1e293b; color: #93c5fd; padding: 8px 24px;
  border-radius: 8px; font-size: 14px; z-index: 9999;
}
#page {
  position: relative;
  width: __PAGE_W__px;
  height: __PAGE_H__px;
  background: white;
  margin: 20px auto;
  box-shadow: 0 4px 24px rgba(0,0,0,0.15);
}
.block {
  position: absolute;
  border: 1.5px solid;
  overflow: hidden;
}
.block-label {
  position: absolute; top: 0; left: 0;
  color: white; font-size: 10px;
  font-family: "Consolas", monospace;
  padding: 1px 6px;
  border-radius: 0 0 4px 0;
  z-index: 2; line-height: 1.4;
}
.block-content {
  width: 100%; height: 100%;
  display: flex; align-items: center;
  justify-content: flex-start;
  padding: 8px 10px 4px 10px;
  overflow: auto; line-height: 1.3;
  word-break: break-all;
}
@media print {
  body { background: white; }
  #status { display: none !important; }
  #page { margin: 0; box-shadow: none; }
  @page { size: __PAGE_W__px __PAGE_H__px; margin: 0; }
}
</style>
</head>
<body>
<div id="status">MathJax 渲染中…</div>
<div id="page">
__BLOCKS__
</div>
</body>
</html>"""
    html_str = html_str.replace("__PAGE_W__", str(page_w))
    html_str = html_str.replace("__PAGE_H__", str(page_h))
    html_str = html_str.replace("__BLOCKS__", block_divs)
    output_path.write_text(html_str, encoding="utf-8")


def run_from_json(raw_json_path, output_path):
    raw_result = json.loads(raw_json_path.read_text(encoding="utf-8"))
    render_html(raw_result, output_path)


def run(image_path, output_path, raw_json_path):
    from src.config import Settings
    from src.services.ocr.factory import build_ocr_adapter
    settings = Settings(
        ocr_mode="vl", math_ocr_mode="none", ocr_formula_fallback_mode="none",
        ocr_device="gpu:0", ocr_vl_engine="paddle",
        project_root=ROOT, ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )
    adapter = build_ocr_adapter(settings)
    predictor = adapter.general._load()
    output = list(predictor.predict(str(image_path)))
    if not output:
        raise RuntimeError("PaddleOCR-VL returned no pages.")
    first = output[0]
    raw_result = getattr(first, "json", None)
    if not isinstance(raw_result, dict):
        raise RuntimeError("PaddleOCR-VL result did not expose a JSON payload.")
    render_html(raw_result, output_path)
    if raw_json_path is not None:
        raw_json_path.write_text(json.dumps(raw_result, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Render PaddleOCR-VL output to HTML with MathJax.")
    parser.add_argument("image", nargs="?", help="Source image path (skipped if --from-json is used).")
    parser.add_argument("--from-json", help="Read raw VL JSON from file instead of running the model.")
    parser.add_argument("--output", "-o", help="Output HTML path.")
    parser.add_argument("--raw-json", help="Optional path to save raw VL JSON.")
    args = parser.parse_args()
    if args.from_json:
        raw_json_path = Path(args.from_json).resolve()
        if not raw_json_path.exists():
            raise FileNotFoundError(raw_json_path)
        output_path = Path(args.output).resolve() if args.output else raw_json_path.with_suffix(".html")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_from_json(raw_json_path, output_path)
        print("Wrote HTML: " + str(output_path))
        return
    if not args.image:
        parser.error("image is required unless --from-json is used")
    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    output_path = Path(args.output).resolve() if args.output else image_path.with_suffix(".vl_layout.html")
    raw_json_path = Path(args.raw_json).resolve() if args.raw_json else output_path.with_suffix(".raw.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_json_path.parent.mkdir(parents=True, exist_ok=True)
    run(image_path=image_path, output_path=output_path, raw_json_path=raw_json_path)
    print("Wrote HTML: " + str(output_path))
    print("Wrote raw JSON: " + str(raw_json_path))


if __name__ == "__main__":
    main()
