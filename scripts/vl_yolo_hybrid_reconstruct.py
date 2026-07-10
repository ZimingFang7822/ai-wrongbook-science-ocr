#!/usr/bin/env python3
"""VL + YOLO 混合管线（块级识别）+ 学生作答区域标记 + 结构化输出：

智能路由：
  1. PaddleOCR 行级 OCR → 获取逐行置信度
  2. 估算手写面积比例：
     - 手写面积大（>55%低置信行）→ 全图 VL 模式（跳过 YOLO 分区）
     - 手写面积小 → YOLO 分区 + 块级 VL 模式
  3. 两种模式都保留 YOLO 图表检测 → 裁剪保存
  4. 行级 OCR 置信度分类：印刷体（题目）vs 手写体（学生作答）
  5. HTML 重建 + 结构化 JSON 输出（与 unified_ocr 对齐）
"""

# ── torch 必须在 paddle 之前导入 ──
import torch  # noqa: F401
import torchvision  # noqa: F401

import base64
import json
import re
import sys
import time
import traceback
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from src.config import Settings  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402
from src.services.document_processing.doclayout import (  # noqa: E402
    DIAGRAM_BLOCK_LABELS,
    TEXT_BLOCK_LABELS,
    DocLayoutYoloBlockSource,
    LayoutBlock,
)
from src.services.document_processing.auto_partition import (  # noqa: E402
    PaddleOCRLineSource,
    OCRLine,
    ANSWER_PREFIXES,
    PROMPT_KEYWORDS,
    OPTION_PATTERNS,
    HEADER_KEYWORDS,
)

SCAN_ROOT = ROOT / "data" / "demo" / "scans" / "new"
OUTPUT_ROOT = ROOT / "data" / "demo" / "generated" / "vl_yolo_reconstruct"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ── 手写面积阈值 ──
HANDWRITING_RATIO_THRESHOLD = 0.40  # 低置信度行占比 > 40% → 全图 VL
HANDWRITING_AREA_THRESHOLD = 0.50   # 低置信度行面积占比 > 50% → 全图 VL
LOW_CONFIDENCE_THRESHOLD = 0.85     # 行级 OCR 置信度 < 0.85 → 手写信号


# ═══════════════════════════════════════════════
# 1. 行级 OCR + 手写面积估算
# ═══════════════════════════════════════════════

def run_line_ocr(line_source: PaddleOCRLineSource, image_path: Path) -> list[OCRLine]:
    """运行 PaddleOCR 行级 OCR，获取逐行文本+置信度。"""
    return line_source.extract_lines(image_path)


def classify_line(line: OCRLine) -> str:
    """对单行 OCR 文本进行印刷体/手写体分类。

    复用 classify_text_block 的完整启发式规则，逐行判定。

    Returns:
        "answer" (手写体) | "prompt" (印刷体)
    """
    text = line.text.strip()
    score = line.score

    # ── 强手写信号 ──
    if text.startswith(ANSWER_PREFIXES):
        return "answer"
    if score < LOW_CONFIDENCE_THRESHOLD:
        return "answer"
    if _FORMULA_ONLY_RE.match(text) and score < 0.95:
        return "answer"

    # ── 强印刷信号 ──
    if any(pattern.match(text) for pattern in OPTION_PATTERNS):
        return "prompt"
    if text.endswith(("?", "？")):
        return "prompt"
    if any(kw in text for kw in PROMPT_KEYWORDS):
        return "prompt"

    # ── 弱印刷信号 ──
    punctuation_hits = sum(text.count(mark) for mark in "，。？！：；【】")
    if score >= 0.95 and punctuation_hits > 0:
        return "prompt"
    if score >= 0.93 and len(text) >= 8:
        return "prompt"

    # ── 兜底：中低置信度倾向手写 ──
    if score < 0.92:
        return "answer"
    return "prompt"


def estimate_handwriting_ratio(ocr_lines: list[OCRLine]) -> tuple[float, float]:
    """估算手写比例：返回 (行数比例, 面积比例)。

    基于行级分类（印刷体 vs 手写体）计算比例，
    复用 classify_line 的完整启发式规则，而非仅用低置信度计数。

    行数比例：手写行数 / 总行数
    面积比例：手写行面积 / 总行面积
    """
    if not ocr_lines:
        return 0.0, 0.0
    hw_count = 0
    total_area = 0
    hw_area = 0
    for line in ocr_lines:
        area = max(1, line.width * line.height)
        total_area += area
        if classify_line(line) == "answer":
            hw_count += 1
            hw_area += area
    line_ratio = hw_count / len(ocr_lines)
    area_ratio = hw_area / max(1, total_area)
    return line_ratio, area_ratio


# ═══════════════════════════════════════════════
# 2. YOLO 布局检测
# ═══════════════════════════════════════════════

def detect_layout_blocks(image_path: Path) -> list[LayoutBlock]:
    """用 DocLayout-YOLO 检测全部布局块。"""
    source = DocLayoutYoloBlockSource(device="cpu")
    return source.detect_blocks(image_path)


def detect_figure_blocks_only(image_path: Path) -> list[LayoutBlock]:
    """只检测图表块（用于全图 VL 模式下补充图表裁剪）。"""
    blocks = detect_layout_blocks(image_path)
    return [b for b in blocks if b.label in DIAGRAM_BLOCK_LABELS]


# ═══════════════════════════════════════════════
# 3. 块分类（印刷体 vs 手写体）
# ═══════════════════════════════════════════════

def _line_overlaps_bbox(line: OCRLine, bbox: list[int]) -> bool:
    """判断 OCR 行是否与 bbox 区域重叠。"""
    overlap_w = min(line.x2, bbox[2]) - max(line.x1, bbox[0])
    overlap_h = min(line.y2, bbox[3]) - max(line.y1, bbox[1])
    return overlap_w > 0 and overlap_h > 0


def _line_overlaps_block(line: OCRLine, block: LayoutBlock) -> bool:
    return _line_overlaps_bbox(line, [block.x, block.y, block.x2, block.y2])


_FORMULA_ONLY_RE = re.compile(r"^[=≈+\-*/×÷0-9A-Za-z()._^{}\[\]<>≤≥:：m²\s]+$")


def classify_text_block(
    block_bbox: list[int],
    ocr_lines: list[OCRLine],
) -> tuple[str, float, int]:
    """对文本块进行印刷体/手写体分类。

    Returns:
        (classification, avg_confidence, overlapping_line_count)
        classification: "answer" | "prompt"
    """
    overlapping: list[OCRLine] = []
    for line in ocr_lines:
        if _line_overlaps_bbox(line, block_bbox):
            overlapping.append(line)

    if not overlapping:
        return "prompt", 0.0, 0

    answer_score = 0
    prompt_score = 0
    total_conf = 0.0

    for line in overlapping:
        total_conf += line.score
        text = line.text.strip()

        # ── 强手写信号 ──
        if text.startswith(ANSWER_PREFIXES):
            answer_score += 3
            continue
        if line.score < LOW_CONFIDENCE_THRESHOLD:
            answer_score += 2
            continue
        if _FORMULA_ONLY_RE.match(text) and line.score < 0.95:
            answer_score += 1
            continue

        # ── 强印刷信号 ──
        if any(pattern.match(text) for pattern in OPTION_PATTERNS):
            prompt_score += 3
            continue
        if text.endswith(("?", "？")):
            prompt_score += 3
            continue
        if any(kw in text for kw in PROMPT_KEYWORDS):
            prompt_score += 3
            continue

        # ── 弱印刷信号 ──
        punctuation_hits = sum(text.count(mark) for mark in "，。？！：；【】")
        if line.score >= 0.95 and punctuation_hits > 0:
            prompt_score += 2
            continue
        if line.score >= 0.93 and len(text) >= 8:
            prompt_score += 1
            continue

        if line.score < 0.92:
            answer_score += 1
        else:
            prompt_score += 1

    avg_conf = total_conf / len(overlapping)
    is_answer = answer_score > prompt_score

    if avg_conf < 0.80 and prompt_score == 0:
        is_answer = True

    classification = "answer" if is_answer else "prompt"
    return classification, round(avg_conf, 4), len(overlapping)


def detect_student_info_region(
    ocr_lines: list[OCRLine],
    image_size: tuple[int, int],
) -> dict | None:
    """检测学生信息区域（姓名/班级/学校等）。"""
    _, image_height = image_size
    top_limit = int(image_height * 0.15)
    header_lines = [
        line for line in ocr_lines
        if line.y1 <= top_limit and any(kw in line.text for kw in HEADER_KEYWORDS)
    ]
    if not header_lines:
        return None
    x1 = max(0, min(line.x1 for line in header_lines) - 12)
    y1 = max(0, min(line.y1 for line in header_lines) - 8)
    x2 = min(image_size[0], max(line.x2 for line in header_lines) + 12)
    y2 = min(image_height, max(line.y2 for line in header_lines) + 8)
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


# ═══════════════════════════════════════════════
# 4. 块裁剪 + VL 识别
# ═══════════════════════════════════════════════

def crop_and_save(image: Image.Image, bbox: list[int], crop_path: Path) -> Path:
    """裁剪并保存图块。"""
    crop = image.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(crop_path)
    return crop_path


def vl_recognize_crop(predictor, crop_path: Path) -> str:
    """对裁剪的图块跑 VL 识别，返回拼接文本。"""
    output = list(predictor.predict(str(crop_path)))
    if not output:
        return ""
    first = output[0]
    raw = getattr(first, "json", None)
    if not isinstance(raw, dict):
        return ""
    page_data = raw.get("res", raw)
    rows = page_data.get("parsing_res_list", [])
    texts = []
    for row in rows:
        content = str(row.get("block_content", "")).strip()
        if content:
            texts.append(content)
    return "\n".join(texts)


def vl_recognize_full_page(predictor, image_path: Path) -> list[dict]:
    """全图 VL 识别，返回 parsing_res_list（含 block_content, block_bbox, block_label）。"""
    output = list(predictor.predict(str(image_path)))
    if not output:
        return []
    first = output[0]
    raw = getattr(first, "json", None)
    if not isinstance(raw, dict):
        return []
    page_data = raw.get("res", raw)
    rows = page_data.get("parsing_res_list", [])
    # 按 block_order 排序
    rows = sorted(
        rows,
        key=lambda item: (
            item.get("block_order") if item.get("block_order") is not None else float("inf"),
            item.get("block_id") if item.get("block_id") is not None else 0,
        ),
    )
    return rows


# ═══════════════════════════════════════════════
# 5. 结构化元素构建（与 unified_ocr 对齐）
# ═══════════════════════════════════════════════

def build_structured_element(
    element_id: str,
    bbox: list[int],
    element_type: str,
    subtype: str,
    ocr_text: str,
    confidence: float,
    source: str,
    reading_order: int,
    classification: str = "",
    b64: str | None = None,
    avg_conf: float = 0.0,
    overlap_count: int = 0,
) -> dict:
    """构建与 unified_ocr StructuredElement 对齐的结构化元素。"""
    content_type = "image" if element_type == "figure" else "text"
    return {
        "element_id": element_id,
        "page_id": 1,
        "type": element_type,
        "subtype": subtype,
        "subject_type": "unknown",
        "content_type": content_type,
        "bbox": bbox,
        "reading_order": reading_order,
        "parent_question_id": None,
        "ocr_text": ocr_text,
        "latex": None,
        "confidence": confidence,
        "risk_flags": [],
        "image_patch": None,
        "need_human_check": False,
        "source": source,
        "column_index": None,
        "metadata": {
            "classification": classification,
            "avg_conf": avg_conf,
            "overlap_count": overlap_count,
            "b64": b64,
        },
    }


# ═══════════════════════════════════════════════
# 6. 路径 A：YOLO 分区 + 块级 VL（手写面积小）
# ═══════════════════════════════════════════════

def process_yolo_block_vl(
    blocks: list[LayoutBlock],
    image: Image.Image,
    predictor,
    crops_dir: Path,
    ocr_lines: list[OCRLine],
) -> list[dict]:
    """YOLO 分区 + 块级 VL 识别 + 分类。"""
    crops_dir.mkdir(parents=True, exist_ok=True)
    elements = []

    for i, block in enumerate(blocks):
        bbox = [block.x, block.y, block.x2, block.y2]
        crop_name = f"blk_{i:03d}_{block.label}_{block.x}_{block.y}_{block.x2}_{block.y2}.png"
        crop_path = crops_dir / crop_name
        crop_and_save(image, bbox, crop_path)

        if block.label in DIAGRAM_BLOCK_LABELS:
            b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
            elements.append(build_structured_element(
                element_id=f"P{i+1}",
                bbox=bbox,
                element_type="figure",
                subtype=block.label,
                ocr_text="",
                confidence=round(block.score, 4),
                source="yolo_crop",
                reading_order=i + 1,
                classification="figure",
                b64=b64,
            ))
        else:
            classification, avg_conf, overlap_count = classify_text_block(bbox, ocr_lines)
            text = ""
            try:
                text = vl_recognize_crop(predictor, crop_path)
            except Exception as exc:
                text = f"[VL_ERROR] {exc}"
            elements.append(build_structured_element(
                element_id=f"P{i+1}",
                bbox=bbox,
                element_type="page_block",
                subtype=block.label,
                ocr_text=text,
                confidence=round(block.score, 4),
                source="vl_block",
                reading_order=i + 1,
                classification=classification,
                avg_conf=avg_conf,
                overlap_count=overlap_count,
            ))

    elements.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
    return elements


# ═══════════════════════════════════════════════
# 7. 路径 B：全图 VL + YOLO 图表补充（手写面积大）
# ═══════════════════════════════════════════════

# VL 返回的 block_label 中属于图表的标签
VL_FIGURE_LABELS = {"figure", "table", "chart", "figure_caption", "table_caption", "table_footnote"}


def _bbox_iou(a: list[int], b: list[int]) -> float:
    """计算两个 bbox 的 IoU。"""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1, area_a + area_b - inter)


def process_full_page_vl(
    image: Image.Image,
    predictor,
    image_path: Path,
    crops_dir: Path,
    ocr_lines: list[OCRLine],
) -> list[dict]:
    """全图 VL 识别 + YOLO 图表裁剪 + 分类。"""
    crops_dir.mkdir(parents=True, exist_ok=True)
    elements = []

    # Step 1: 全图 VL 识别
    vl_rows = vl_recognize_full_page(predictor, image_path)

    # Step 2: YOLO 图表检测（补充图表裁剪）
    try:
        yolo_figures = detect_figure_blocks_only(image_path)
    except Exception:
        yolo_figures = []

    # Step 3: 处理 VL 返回的块
    for i, row in enumerate(vl_rows):
        block_content = str(row.get("block_content", "")).strip()
        bbox_raw = row.get("block_bbox")
        block_label = str(row.get("block_label") or "text")

        if not isinstance(bbox_raw, list) or len(bbox_raw) != 4:
            continue
        bbox = [int(v) for v in bbox_raw]

        # 图表块 → 裁剪保存
        if block_label in VL_FIGURE_LABELS and not block_content:
            crop_name = f"vl_fig_{i:03d}_{block_label}_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}.png"
            crop_path = crops_dir / crop_name
            crop_and_save(image, bbox, crop_path)
            b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
            elements.append(build_structured_element(
                element_id=f"P{i+1}",
                bbox=bbox,
                element_type="figure",
                subtype=block_label,
                ocr_text="",
                confidence=0.8,
                source="vl_full_page",
                reading_order=int(row.get("block_order") or i + 1),
                classification="figure",
                b64=b64,
            ))
        else:
            # 文本块 → 分类
            classification, avg_conf, overlap_count = classify_text_block(bbox, ocr_lines)
            elements.append(build_structured_element(
                element_id=f"P{i+1}",
                bbox=bbox,
                element_type="page_block",
                subtype=block_label,
                ocr_text=block_content,
                confidence=0.8,
                source="vl_full_page",
                reading_order=int(row.get("block_order") or i + 1),
                classification=classification,
                avg_conf=avg_conf,
                overlap_count=overlap_count,
            ))

    # Step 4: 补充 YOLO 检测到但 VL 漏掉的图表
    for j, fig in enumerate(yolo_figures):
        fig_bbox = [fig.x, fig.y, fig.x2, fig.y2]
        # 检查是否与已有 VL 图表块重叠
        max_iou = max((_bbox_iou(fig_bbox, e["bbox"]) for e in elements if e["type"] == "figure"), default=0.0)
        if max_iou > 0.3:
            continue  # 已有重叠的图表块，跳过
        crop_name = f"yolo_extra_fig_{j:03d}_{fig.label}_{fig.x}_{fig.y}_{fig.x2}_{fig.y2}.png"
        crop_path = crops_dir / crop_name
        crop_and_save(image, fig_bbox, crop_path)
        b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
        elements.append(build_structured_element(
            element_id=f"YF{j+1}",
            bbox=fig_bbox,
            element_type="figure",
            subtype=fig.label,
            ocr_text="",
            confidence=round(fig.score, 4),
            source="yolo_crop",
            reading_order=len(elements) + 1,
            classification="figure",
            b64=b64,
        ))

    elements.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
    return elements


# ═══════════════════════════════════════════════
# 8. HTML + MathJax 重建
# ═══════════════════════════════════════════════

def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _format_content(content: str) -> str:
    """将 VL 输出的文本转为 MathJax 可渲染的 HTML。"""
    raw = str(content)
    parts = []
    last = 0
    for m in re.finditer(r'\$\$.*?\$\$|\$[^$\n]+?\$', raw, re.DOTALL):
        parts.append(_escape_html(raw[last:m.start()]))
        parts.append(m.group())
        last = m.end()
    parts.append(_escape_html(raw[last:]))
    return "".join(parts)


CLASSIFICATION_STYLES = {
    "answer": {
        "border": "#dc2626",
        "bg": "rgba(220,38,38,0.04)",
        "tag_bg": "#dc2626",
        "tag_text": "✍️手写作答",
    },
    "prompt": {
        "border": "#6366f1",
        "bg": "",
        "tag_bg": "#6366f1",
        "tag_text": "印刷题目",
    },
    "figure": {
        "border": "#059669",
        "bg": "#f5f5f5",
        "tag_bg": "#059669",
        "tag_text": "图表",
    },
    "student_info": {
        "border": "#7c3aed",
        "bg": "rgba(124,58,237,0.04)",
        "tag_bg": "#7c3aed",
        "tag_text": "👤学生信息",
    },
}


def render_html(
    elements: list[dict],
    page_w: int,
    page_h: int,
    output_path: Path,
    student_info_region: dict | None = None,
    routing_mode: str = "",
) -> None:
    boxes_html = []

    # 学生信息区域
    if student_info_region:
        sx, sy = student_info_region["x"], student_info_region["y"]
        sw, sh = student_info_region["w"], student_info_region["h"]
        style = CLASSIFICATION_STYLES["student_info"]
        boxes_html.append(
            f'<div class="box" style="left:{sx}px;top:{sy}px;width:{sw}px;height:{sh}px;'
            f'border:2px dashed {style["border"]};background:{style["bg"]};">'
            f'<span class="tag" style="background:{style["tag_bg"]};">{style["tag_text"]}</span>'
            f'</div>'
        )

    for blk in elements:
        x1, y1, x2, y2 = blk["bbox"]
        w = x2 - x1
        h = y2 - y1
        cls = blk.get("metadata", {}).get("classification", "prompt")
        style = CLASSIFICATION_STYLES.get(cls, CLASSIFICATION_STYLES["prompt"])

        if blk["type"] == "figure":
            b64 = blk.get("metadata", {}).get("b64")
            if b64:
                inner = f'<img src="data:image/png;base64,{b64}" style="width:100%;height:100%;object-fit:contain;" alt="{blk["subtype"]}">'
                bg = f"background:{style['bg']};"
            else:
                inner = f'<div style="display:flex;align-items:center;justify-content:center;width:100%;height:100%;color:#999;font-size:12px;">[{blk["subtype"]}]</div>'
                bg = "background:#f9f9f9;"
        else:
            content_html = _format_content(blk.get("ocr_text", ""))
            if not content_html.strip():
                content_html = '<span style="color:#ccc;font-size:11px;">(empty)</span>'
            inner = f'<div style="padding:2px 4px;line-height:1.3;word-break:break-all;font-size:14px;">{content_html}</div>'
            bg = f"background:{style['bg']};" if style["bg"] else ""

        border_width = "2px" if cls == "answer" else "1px"
        conf_info = ""
        meta = blk.get("metadata", {})
        if cls in ("answer", "prompt") and meta.get("overlap_count", 0) > 0:
            conf_info = f' <span style="opacity:0.7;font-weight:normal;">conf={meta["avg_conf"]:.2f}</span>'

        boxes_html.append(
            f'<div class="box" style="left:{x1}px;top:{y1}px;width:{w}px;height:{h}px;'
            f'border:{border_width} solid {style["border"]};{bg}overflow:hidden;">'
            f'<span class="tag" style="background:{style["tag_bg"]};">{style["tag_text"]}{conf_info}</span>'
            f'{inner}'
            f'</div>'
        )

    answer_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "answer")
    prompt_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "prompt")
    figure_count = sum(1 for e in elements if e["type"] == "figure")

    mode_label = {
        "full_page_vl": "全图VL模式（手写面积大）",
        "yolo_block_vl": "YOLO分区+块级VL模式",
    }.get(routing_mode, routing_mode)

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VL+YOLO Reconstruct (手写分离)</title>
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
  margin-right: 8px;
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
  <strong>分区统计：</strong>
  <span class="mode">{mode_label}</span>
  <span class="badge" style="background:#dc2626;">✍️手写作答 {answer_count}</span>
  <span class="badge" style="background:#6366f1;">印刷题目 {prompt_count}</span>
  <span class="badge" style="background:#059669;">图表 {figure_count}</span>
  {'<span class="badge" style="background:#7c3aed;">👤学生信息</span>' if student_info_region else ''}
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


# ═══════════════════════════════════════════════
# 9. 构建结构化 JSON 输出（与 unified_ocr 对齐）
# ═══════════════════════════════════════════════

def build_structured_output(
    image_path: Path,
    image: Image.Image,
    elements: list[dict],
    student_info_region: dict | None,
    routing_mode: str,
    hw_line_ratio: float,
    hw_area_ratio: float,
    line_count: int,
) -> dict:
    """构建与 unified_ocr 对齐的结构化 JSON 输出。"""
    from collections import Counter
    page_w, page_h = image.size
    type_counts = dict(Counter(e["type"] for e in elements))

    # 清理 metadata 中的 b64（不放入 JSON）
    clean_elements = []
    for e in elements:
        clean_e = dict(e)
        meta = dict(e.get("metadata", {}))
        meta.pop("b64", None)
        clean_e["metadata"] = meta
        clean_elements.append(clean_e)

    payload = {
        "document_type": "vl_yolo_hybrid_ocr",
        "scan_path": str(image_path),
        "subject_type": "unknown",
        "page_count": 1,
        "pages": [{
            "page_id": 1,
            "page_width": page_w,
            "page_height": page_h,
            "content_bbox": [0, 0, page_w, page_h],
            "column_bands": [],
            "question_bboxes": [],
            "elements": clean_elements,
            "element_count": len(clean_elements),
            "element_type_counts": type_counts,
        }],
        "page_id": 1,
        "page_width": page_w,
        "page_height": page_h,
        "content_bbox": [0, 0, page_w, page_h],
        "question_bboxes": [],
        "elements": clean_elements,
        "element_count": len(clean_elements),
        "element_type_counts": type_counts,
        "layout_debug": {
            "routing_mode": routing_mode,
            "handwriting_line_ratio": round(hw_line_ratio, 4),
            "handwriting_area_ratio": round(hw_area_ratio, 4),
            "line_count": line_count,
            "student_info_region": student_info_region,
        },
        "routing_mode": routing_mode,
    }
    return payload


# ═══════════════════════════════════════════════
# 10. 批量处理
# ═══════════════════════════════════════════════

def find_images(root: Path) -> list[Path]:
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


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    images = find_images(SCAN_ROOT)
    print(f"Found {len(images)} images to process\n")

    # 构建 VL 适配器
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
    print(f"[INIT] VL ready ({time.perf_counter() - t0:.1f}s)")

    # 构建行级 OCR
    print("[INIT] Building PaddleOCR line-level OCR...")
    t1 = time.perf_counter()
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or ROOT / "data" / "models" / "ocr" / "paddle",
        device="gpu:0",
    )
    line_source._load()
    print(f"[INIT] Line OCR ready ({time.perf_counter() - t1:.1f}s)")

    print("[INIT] DocLayout-YOLO will load on first use\n")

    success = 0
    failed = 0

    for i, image_path in enumerate(images):
        rel = image_path.relative_to(SCAN_ROOT)
        stem = image_path.stem
        out_dir = OUTPUT_ROOT / image_path.parent.relative_to(SCAN_ROOT) / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        merged_json_path = out_dir / f"{stem}_structured.json"
        html_path = out_dir / f"{stem}_reconstructed.html"
        crops_dir = out_dir / "crops"

        print(f"[{i+1:2d}/{len(images)}] {rel}")

        # Step 1: 行级 OCR（用于手写/印刷分类 + 手写面积估算）
        try:
            t_line = time.perf_counter()
            image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
            ocr_lines = run_line_ocr(line_source, image_path)
            hw_line_ratio, hw_area_ratio = estimate_handwriting_ratio(ocr_lines)
            student_info = detect_student_info_region(ocr_lines, image.size)
            hw_print = sum(1 for l in ocr_lines if classify_line(l) == "prompt")
            hw_answer = len(ocr_lines) - hw_print
            print(f"  [LineOCR] {len(ocr_lines)} lines ({hw_print} printed, {hw_answer} handwritten), line_ratio={hw_line_ratio:.2f}, area_ratio={hw_area_ratio:.2f}" + (f", student_info" if student_info else "") + f" ({time.perf_counter() - t_line:.1f}s)")
        except Exception as exc:
            print(f"  [WARN] LineOCR failed: {type(exc).__name__}: {exc} → skipping classification")
            ocr_lines = []
            hw_line_ratio, hw_area_ratio = 0.0, 0.0
            student_info = None

        # Step 2: 智能路由（行数比例 > 40% 或面积比例 > 50% → 全图 VL）
        use_full_page_vl = (
            hw_line_ratio > HANDWRITING_RATIO_THRESHOLD
            or hw_area_ratio > HANDWRITING_AREA_THRESHOLD
        )

        if use_full_page_vl:
            # ── 路径 B: 全图 VL + YOLO 图表补充 ──
            print(f"  [ROUTE] hw_line_ratio={hw_line_ratio:.2f}, hw_area_ratio={hw_area_ratio:.2f} → FULL PAGE VL")
            try:
                t_vl = time.perf_counter()
                elements = process_full_page_vl(image, predictor, image_path, crops_dir, ocr_lines)
                answer_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "answer")
                prompt_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "prompt")
                fig_count = sum(1 for e in elements if e["type"] == "figure")
                print(f"  [FULL_VL] {prompt_count} prompt + {answer_count} answer + {fig_count} figure ({time.perf_counter() - t_vl:.1f}s)")
                routing_mode = "full_page_vl"
            except Exception as exc:
                print(f"  [FAIL] FULL_VL: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                failed += 1
                continue
        else:
            # ── 路径 A: YOLO 分区 + 块级 VL ──
            print(f"  [ROUTE] hw_line_ratio={hw_line_ratio:.2f}, hw_area_ratio={hw_area_ratio:.2f} → YOLO BLOCK VL")
            try:
                t_yolo = time.perf_counter()
                blocks = detect_layout_blocks(image_path)
                text_count = sum(1 for b in blocks if b.label in TEXT_BLOCK_LABELS)
                fig_count = sum(1 for b in blocks if b.label in DIAGRAM_BLOCK_LABELS)
                print(f"  [YOLO] {len(blocks)} blocks ({text_count} text, {fig_count} figure/table) ({time.perf_counter() - t_yolo:.1f}s)")
            except Exception as exc:
                print(f"  [FAIL] YOLO: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                failed += 1
                continue

            try:
                t_vl = time.perf_counter()
                elements = process_yolo_block_vl(blocks, image, predictor, crops_dir, ocr_lines)
                answer_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "answer")
                prompt_count = sum(1 for e in elements if e.get("metadata", {}).get("classification") == "prompt")
                fig_count = sum(1 for e in elements if e["type"] == "figure")
                print(f"  [BLOCK_VL] {prompt_count} prompt + {answer_count} answer + {fig_count} figure ({time.perf_counter() - t_vl:.1f}s)")
                routing_mode = "yolo_block_vl"
            except Exception as exc:
                print(f"  [FAIL] BLOCK_VL: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                failed += 1
                continue

        # Step 3: 保存结构化 JSON
        try:
            payload = build_structured_output(image_path, image, elements, student_info, routing_mode, hw_line_ratio, hw_area_ratio, len(ocr_lines))
            merged_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

        # Step 4: HTML 重建
        try:
            page_w, page_h = image.size
            render_html(elements, page_w, page_h, html_path, student_info, routing_mode)
            print(f"  [HTML] {html_path.relative_to(ROOT)}")
            success += 1
        except Exception as exc:
            print(f"  [FAIL] HTML: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'=' * 64}")
    print(f"DONE! Success: {success}, Failed: {failed}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=str, default=None, help="只处理单张图片")
    args = parser.parse_args()
    if args.single:
        _single_image = Path(args.single).resolve()
        _orig_find = find_images
        find_images = lambda root: [_single_image]
    main()
