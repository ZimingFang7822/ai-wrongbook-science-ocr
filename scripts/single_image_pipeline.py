#!/usr/bin/env python3
"""单图完整流程：路由决策 → OCR识别 → HTML重建（带公式渲染）。

直接调用 UnifiedScienceOCRProcessor.run()，与 API 生产管道完全一致。
三路路由（whole_vl / yolo_block_vl / structured_ocr）全部走生产代码，不绕路、不 fallback。
"""

# ── torch 必须在 paddle 之前导入，避免 CUDA 初始化冲突 ──
import torch  # noqa: F401
import torchvision  # noqa: F401

import base64
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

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
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402


# ═══════════════════════════════════════════════
#  HTML 渲染（适配结构化 OCR 元素类型）
# ═══════════════════════════════════════════════

ELEMENT_STYLES = {
    "page_header": {"border": "#1f77b4", "bg": "rgba(31,119,180,0.04)", "tag_bg": "#1f77b4", "tag_text": "页眉"},
    "section_title": {"border": "#0f766e", "bg": "", "tag_bg": "#0f766e", "tag_text": "章节标题"},
    "question_no": {"border": "#d97706", "bg": "rgba(217,119,6,0.04)", "tag_bg": "#d97706", "tag_text": "题号"},
    "stem": {"border": "#2563eb", "bg": "", "tag_bg": "#2563eb", "tag_text": "题干"},
    "sub_question": {"border": "#7c3aed", "bg": "", "tag_bg": "#7c3aed", "tag_text": "小题"},
    "option": {"border": "#4f46e5", "bg": "", "tag_bg": "#4f46e5", "tag_text": "选项"},
    "blank": {"border": "#64748b", "bg": "", "tag_bg": "#64748b", "tag_text": "填空"},
    "formula": {"border": "#dc2626", "bg": "", "tag_bg": "#dc2626", "tag_text": "公式"},
    "table": {"border": "#0891b2", "bg": "#f5f5f5", "tag_bg": "#0891b2", "tag_text": "表格"},
    "figure": {"border": "#059669", "bg": "#f5f5f5", "tag_bg": "#059669", "tag_text": "图表"},
    "chart": {"border": "#16a34a", "bg": "#f5f5f5", "tag_bg": "#16a34a", "tag_text": "图"},
    "answer": {"border": "#b91c1c", "bg": "rgba(185,28,28,0.04)", "tag_bg": "#b91c1c", "tag_text": "✍️手写作答"},
    "analysis": {"border": "#9333ea", "bg": "", "tag_bg": "#9333ea", "tag_text": "解析"},
    "marking": {"border": "#ef4444", "bg": "rgba(239,68,68,0.06)", "tag_bg": "#ef4444", "tag_text": "批改"},
    "sidebar": {"border": "#6b7280", "bg": "rgba(107,114,128,0.04)", "tag_bg": "#6b7280", "tag_text": "侧边批注"},
    "page_block": {"border": "#6366f1", "bg": "", "tag_bg": "#6366f1", "tag_text": "文本块"},
}


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _clean_ocr_text(text: str) -> str:
    """清理 OCR 文本中的噪音。"""
    raw = str(text)
    # 去掉行首的 ## / ### 标记（混合行分割残留）
    raw = re.sub(r'^#{1,3}\s*', '', raw)
    # 去掉行尾的 ### 标记
    raw = re.sub(r'\s*#{1,3}$', '', raw)
    # 如果文本是文件路径（VL reocr 残留），替换为占位符
    if raw.startswith("D:\\") or raw.startswith("C:\\") or raw.startswith("/"):
        return "[VL图片识别]"
    # 去掉VL输出中的布局标签行（number/footnote/header等）
    lines = raw.split("\n")
    cleaned = [ln for ln in lines if ln.strip() not in (
        "number", "footnote", "header", "header_image",
        "footer", "footer_image", "aside_text",
    )]
    return "\n".join(cleaned).strip()


def _format_content(content: str) -> str:
    """将文本转为 MathJax 可渲染的 HTML（保留 $...$ 公式）。"""
    raw = str(content)
    parts = []
    last = 0
    for m in re.finditer(r'\$\$.*?\$\$|\$[^$\n]+?\$', raw, re.DOTALL):
        parts.append(_escape_html(raw[last:m.start()]))
        parts.append(m.group())
        last = m.end()
    parts.append(_escape_html(raw[last:]))
    return "".join(parts)


def _try_load_image_b64(element: dict) -> str | None:
    """尝试从 image_patch 字段加载图片并返回 base64。"""
    img_path = element.get("image_patch")
    if not img_path:
        # 检查 metadata 中是否有 b64（wholevl 路径）
        b64 = element.get("metadata", {}).get("b64")
        if b64:
            return b64
        return None
    p = Path(img_path)
    if not p.exists():
        return None
    try:
        with open(p, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode("ascii")
    except Exception:
        return None


def render_structured_html(
    elements: list[dict],
    page_w: int,
    page_h: int,
    output_path: Path,
    question_bboxes: list[dict] | None = None,
    routing_mode: str = "",
) -> None:
    boxes_html = []

    # 题目分区边框
    if question_bboxes:
        for qb in question_bboxes:
            x1, y1, x2, y2 = qb["bbox"]
            boxes_html.append(
                f'<div class="qborder" style="left:{x1}px;top:{y1}px;width:{x2-x1}px;height:{y2-y1}px;">'
                f'<span class="qlabel">{qb["question_id"]}</span></div>'
            )

    for blk in elements:
        x1, y1, x2, y2 = blk.get("bbox", [0, 0, 0, 0])
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue

        etype = blk.get("type", "page_block")
        subtype = blk.get("subtype", "")
        style = ELEMENT_STYLES.get(etype, ELEMENT_STYLES["page_block"])

        # 图片元素
        if etype in ("figure", "chart", "table"):
            b64 = _try_load_image_b64(blk)
            if b64:
                inner = f'<img src="data:image/png;base64,{b64}" style="width:100%;height:100%;object-fit:contain;" alt="{subtype}">'
            else:
                inner = f'<div style="display:flex;align-items:center;justify-content:center;width:100%;height:100%;color:#999;font-size:11px;">[{subtype}]</div>'
            bg = f"background:{style['bg']};" if style["bg"] else ""
            border_width = "2px"
        else:
            # 文本元素
            raw_text = _clean_ocr_text(blk.get("ocr_text", ""))
            if not raw_text:
                raw_text = "(empty)"
            content_html = _format_content(raw_text)
            font_size = "13px" if etype == "answer" else "14px"
            inner = f'<div style="padding:2px 4px;line-height:1.3;word-break:break-all;font-size:{font_size};">{content_html}</div>'
            bg = f"background:{style['bg']};" if style["bg"] else ""
            border_width = "2px" if etype in ("answer", "marking") else "1px"

        # 标签：类型 + subtype
        tag_label = style["tag_text"]
        if subtype and subtype != style["tag_text"]:
            tag_label = f"{tag_label}·{subtype}"

        # source 信息
        source = blk.get("source", "")
        conf = blk.get("confidence", 0)
        conf_info = ""
        if conf and conf > 0:
            conf_info = f' <span style="opacity:0.6;font-weight:normal;">{conf:.2f}</span>'

        boxes_html.append(
            f'<div class="box" style="left:{x1}px;top:{y1}px;width:{w}px;height:{h}px;'
            f'border:{border_width} solid {style["border"]};{bg}overflow:hidden;">'
            f'<span class="tag" style="background:{style["tag_bg"]};">{tag_label}{conf_info}</span>'
            f'{inner}'
            f'</div>'
        )

    # 统计
    type_counts: dict[str, int] = {}
    for e in elements:
        t = e.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    mode_label = {
        "direct_vl_page": "全图VL模式",
        "yolo_block_vl": "YOLO+VL块级模式",
        "structured_ocr": "结构化OCR模式",
    }.get(routing_mode, routing_mode)

    badges = " ".join(
        f'<span class="badge" style="background:{ELEMENT_STYLES.get(t, {}).get("tag_bg", "#999")};">'
        f'{ELEMENT_STYLES.get(t, {}).get("tag_text", t)} {c}</span>'
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1])
    )

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>结构化OCR重建 ({routing_mode})</title>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true
  }},
  svg: {{ fontCache: 'global' }}
}};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" id="MathJax-script" async></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#e0e0e0; padding:20px; }}
.page {{
  position: relative;
  width: {page_w}px;
  height: {page_h}px;
  background: white;
  margin: 0 auto;
  box-shadow: 0 0 12px rgba(0,0,0,0.2);
  transform-origin: top left;
}}
.box {{
  position: absolute;
  overflow: hidden;
}}
.tag {{
  position: absolute;
  top: 0; left: 0;
  font-size: 9px;
  color: white;
  padding: 1px 4px;
  z-index: 10;
  opacity: 0.85;
  pointer-events: none;
  white-space: nowrap;
}}
.qborder {{
  position: absolute;
  border: 2px dashed rgba(99,102,241,0.3);
  pointer-events: none;
  z-index: 5;
}}
.qlabel {{
  position: absolute;
  top: -14px;
  left: 0;
  font-size: 10px;
  color: #6366f1;
  background: white;
  padding: 0 4px;
  border-radius: 2px;
}}
.summary {{
  max-width: {page_w}px;
  margin: 0 auto 16px;
  padding: 12px 20px;
  background: white;
  border-radius: 8px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.1);
  font-size: 14px;
  line-height: 1.8;
}}
.summary .badge {{
  display: inline-block;
  padding: 2px 10px;
  border-radius: 12px;
  color: white;
  font-size: 12px;
  margin-right: 6px;
}}
.summary .mode {{
  display: inline-block;
  padding: 2px 10px;
  border-radius: 12px;
  background: #f3f4f6;
  color: #374151;
  font-size: 12px;
  margin-right: 8px;
  border: 1px solid #d1d5db;
}}
</style>
</head>
<body>
<div class="summary">
  <strong>元素统计：</strong>
  <span class="mode">{mode_label}</span>
  {badges}
</div>
<div class="page" id="page">
{chr(10).join(boxes_html)}
</div>
<script>
function fitPage() {{
  var page = document.getElementById('page');
  var scale = Math.min(
    (window.innerWidth - 40) / {page_w},
    (window.innerHeight - 80) / {page_h},
    1.0
  );
  page.style.transform = 'scale(' + scale + ')';
}}
window.addEventListener('resize', fitPage);
window.addEventListener('load', fitPage);
</script>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    image_path = Path(r"data\demo\scans\new\che\11.jpg").resolve()
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return

    output_dir = ROOT / "data" / "demo" / "generated" / "routing_test" / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 构建 Settings（与 API router 一致）──
    settings = Settings(
        ocr_mode="paddleocr_vl",
        math_ocr_mode="none",
        ocr_formula_fallback_mode="none",
        ocr_device="gpu:0",
        ocr_vl_engine="paddle",
        project_root=ROOT,
        ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )

    # ── 初始化组件（与 routers/ocr.py 完全一致）──
    print("[INIT] Building line OCR source...")
    t0 = time.perf_counter()
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or ROOT / "data" / "models" / "ocr" / "paddle",
        device=settings.ocr_device,
        enable_hpi=settings.ocr_enable_hpi,
    )
    print(f"[INIT] Line OCR source ready ({time.perf_counter() - t0:.1f}s)")

    print("[INIT] Building partition detector...")
    t1 = time.perf_counter()
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or ROOT / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or ROOT / "DocLayout-YOLO-main",
        ),
    )
    print(f"[INIT] Partition detector ready ({time.perf_counter() - t1:.1f}s)")

    print("[INIT] Building OCR adapter...")
    t2 = time.perf_counter()
    ocr_adapter = build_ocr_adapter(settings)
    # 预加载 VL 模型
    if hasattr(ocr_adapter, "general") and hasattr(ocr_adapter.general, "_load"):
        ocr_adapter.general._load()
    print(f"[INIT] OCR adapter ready ({time.perf_counter() - t2:.1f}s)")

    print("[INIT] Building UnifiedScienceOCRProcessor...")
    processor = UnifiedScienceOCRProcessor(
        partition_detector=detector,
        line_source=line_source,
        ocr_adapter=ocr_adapter,
        review_confidence=settings.ocr_review_confidence,
        project_root=settings.project_root,
    )
    print(f"[INIT] Processor ready\n")

    print(f"{'=' * 60}")
    print(f"[IMAGE] {image_path.name}")

    # ── 调用 processor.run()（与 API 生产管道完全一致）──
    print("\n[RUN] processor.run() — full production pipeline...")
    t_run = time.perf_counter()
    payload = processor.run(
        scan_path=image_path,
        expected_question_nos=None,
        subject_hint="chemistry",
        save_artifacts=True,
        output_dir=output_dir,
    )
    elapsed = time.perf_counter() - t_run

    # ── 提取结果 ──
    routing_mode = payload.get("routing_mode", "structured_ocr")
    elements = payload.get("elements", [])
    page_w = payload.get("page_width", 0)
    page_h = payload.get("page_height", 0)
    question_bboxes = payload.get("question_bboxes", [])

    # 如果 page_w/h 为 0，从图片获取
    if not page_w or not page_h:
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        page_w, page_h = image.size

    print(f"\n[RESULT] routing_mode={routing_mode}")
    print(f"  elements: {len(elements)}")
    print(f"  page: {page_w}x{page_h}")
    print(f"  questions: {len(question_bboxes)}")
    if question_bboxes:
        for qb in question_bboxes:
            print(f"    {qb['question_id']}: bbox={qb['bbox']}")

    # 元素统计
    type_counts = payload.get("element_type_counts", {})
    print(f"  type_counts: {type_counts}")

    # 打印每个元素摘要
    for e in elements:
        eid = e.get("element_id", "?")
        typ = e.get("type", "?")
        subtype = e.get("subtype", "")
        text = (e.get("ocr_text") or "")[:120]
        source = e.get("source", "")
        print(f"  {eid:12s} [{typ:12s}] [{subtype:24s}] [{source:20s}] {text}")

    print(f"\n  elapsed: {elapsed:.1f}s")

    # ── 保存 JSON + HTML ──
    print("\n[SAVE] outputs...")
    json_path = output_dir / f"{image_path.stem}_structured.json"
    html_path = output_dir / f"{image_path.stem}_reconstructed.html"

    json_path.write_text(json.dumps(elements, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [JSON] {json_path}")

    # HTML 渲染：用结构化OCR适配的渲染函数
    render_structured_html(elements, page_w, page_h, html_path, question_bboxes, routing_mode)
    print(f"  [HTML] {html_path}")

    print(f"\nDone! Output in: {output_dir}")


if __name__ == "__main__":
    main()
