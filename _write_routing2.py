"""Write routing.py with figure block count rule."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

content = r'''import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.services.document_processing.auto_partition import (
    ANSWER_PREFIXES,
    OPTION_PATTERNS,
    PROMPT_KEYWORDS,
    OCRLine,
)

# ── 密集手写笔记页路由阈值 ──
DENSE_LINE_COUNT_THRESHOLD = 90
AVG_LINE_WIDTH_RATIO_THRESHOLD = 0.14
AVG_LINE_AREA_RATIO_THRESHOLD = 0.0045
MAX_QUESTION_PARTITIONS_FOR_DIRECT_VL = 3
MAX_ANCHOR_COUNT_FOR_DIRECT_VL = 3
COMPONENT_COUNT_THRESHOLD = 650
AVG_COMPONENT_AREA_RATIO_THRESHOLD = 0.0002
SMALL_COMPONENT_RATIO_THRESHOLD = 0.88

# ── 行级手写比例路由阈值 ──
HANDWRITING_LINE_RATIO_THRESHOLD = 0.40
HANDWRITING_AREA_RATIO_THRESHOLD = 0.50
LOW_CONFIDENCE_THRESHOLD = 0.85

# ── 手写极低阈值：纯印刷试卷 → 结构化OCR ──
HANDWRITING_LOW_LINE_RATIO = 0.08
HANDWRITING_LOW_AREA_RATIO = 0.05

# ── figure 块数量阈值：>=3 个 figure 块说明有明确分区结构 ──
FIGURE_BLOCK_COUNT_FOR_YOLO_VL = 3

# ── 路由模式常量 ──
ROUTE_WHOLE_VL = "whole_vl"
ROUTE_YOLO_BLOCK_VL = "yolo_block_vl"
ROUTE_STRUCTURED_OCR = "structured_ocr"

_FORMULA_ONLY_RE = re.compile(r"^[=≈+\-*/×÷0-9A-Za-z()._^{}\[\]<>≤≥:：m²\s]+$")
_CHEMICAL_FORMULA_RE = re.compile(r"^[+\-]?([A-Z][a-z]?\d*)+$")


@dataclass(slots=True)
class StructuredOCRRoutingDecision:
    use_direct_vl_page: bool
    reason: str | None
    metrics: dict
    route_mode: str = ""


def classify_line(line: OCRLine) -> str:
    """对单行 OCR 文本进行印刷体/手写体分类。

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

    # ── 强印刷信号（优先于公式判定）──
    if any(pattern.match(text) for pattern in OPTION_PATTERNS):
        return "prompt"
    if text.endswith(("?", "？")):
        return "prompt"
    if any(kw in text for kw in PROMPT_KEYWORDS):
        return "prompt"

    # ── 化学式信号：短化学式标签（如 NH2, HCl, NaNO2, CH3OH）──
    if len(text) <= 12 and _CHEMICAL_FORMULA_RE.match(text) and score >= 0.75:
        return "prompt"

    # ── 公式手写信号 ──
    if _FORMULA_ONLY_RE.match(text) and score < 0.95:
        return "answer"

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


def _line_bbox(line: OCRLine) -> tuple[int, int, int, int]:
    return (line.x1, line.y1, line.x2, line.y2)


def _intersection_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """计算 a 与 b 的交集面积占 a 面积的比例。"""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def _is_figure_block(block: dict) -> bool:
    """判断 YOLO 布局块是否为图表类型。"""
    label = str(block.get("label", "text"))
    return (
        label.startswith("figure")
        or label.startswith("table")
        or label.startswith("chart")
        or label.startswith("isolate")
        or label.startswith("caption")
    )


def _is_figure_label_line(line: OCRLine) -> bool:
    """判断该行是否为图表中的化学式标签（应排除出手写比例）。"""
    text = line.text.strip()
    if len(text) <= 12 and _CHEMICAL_FORMULA_RE.match(text):
        return True
    return False


def _count_figure_blocks(layout_blocks: list[dict] | None) -> int:
    """统计 YOLO 布局块中 figure 类型的数量。"""
    if not layout_blocks:
        return 0
    count = 0
    for blk in layout_blocks:
        label = str(blk.get("label", "text"))
        if label.startswith("figure") or label.startswith("table") or label.startswith("chart"):
            count += 1
    return count


def estimate_handwriting_ratio(
    lines: list[OCRLine],
    layout_blocks: list[dict] | None = None,
) -> tuple[float, float]:
    """估算手写比例：返回 (行数比例, 面积比例)。

    基于行级分类计算比例。如果提供 layout_blocks，则排除与图表块
    高度重叠且为化学式标签的行（图表中的化学式标签不应计入手写比例）。
    """
    if not lines:
        return 0.0, 0.0

    figure_bboxes: list[tuple[int, int, int, int]] = []
    if layout_blocks:
        for blk in layout_blocks:
            if _is_figure_block(blk):
                bbox = blk.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    figure_bboxes.append(tuple(int(v) for v in bbox))

    hw_count = 0
    total_area = 0
    hw_area = 0
    for line in lines:
        area = max(1, line.width * line.height)
        total_area += area
        if classify_line(line) == "answer":
            # 只排除图表块内的化学式标签行，不排除真正的手写行
            if figure_bboxes and _is_figure_label_line(line):
                lb = _line_bbox(line)
                if any(_intersection_ratio(lb, fb) >= 0.7 for fb in figure_bboxes):
                    continue
            hw_count += 1
            hw_area += area
    line_ratio = hw_count / len(lines)
    area_ratio = hw_area / max(1, total_area)
    return line_ratio, area_ratio


def decide_structured_ocr_route_from_image(
    *,
    general_engine: str | None,
    image_path: str | Path,
) -> StructuredOCRRoutingDecision:
    """预路由：基于图像连通组件特征，在行级OCR之前做快速判断。"""
    metrics = _connected_component_metrics(Path(image_path))
    if general_engine != "paddleocr_vl":
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=False, reason=None, metrics=metrics,
            route_mode=ROUTE_STRUCTURED_OCR,
        )
    if (
        metrics["component_count"] >= COMPONENT_COUNT_THRESHOLD
        and metrics["avg_component_area_ratio"] <= AVG_COMPONENT_AREA_RATIO_THRESHOLD
        and metrics["small_component_ratio"] >= SMALL_COMPONENT_RATIO_THRESHOLD
    ):
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=True,
            reason="dense_small_components_direct_vl",
            metrics=metrics,
            route_mode=ROUTE_WHOLE_VL,
        )
    return StructuredOCRRoutingDecision(
        use_direct_vl_page=False, reason=None, metrics=metrics,
        route_mode=ROUTE_STRUCTURED_OCR,
    )


def decide_structured_ocr_route(
    *,
    general_engine: str | None,
    lines: list[OCRLine],
    content_bbox: tuple[int, int, int, int],
    question_partition_count: int,
    anchor_count: int,
    layout_blocks: list[dict] | None = None,
    preliminary_route_mode: str = "",
) -> StructuredOCRRoutingDecision:
    """主路由：三路决策 — 全图VL / YOLO+VL块级 / 结构化OCR。

    路由策略（按优先级）：
    1. 全图VL (whole_vl)：手写比例高（行数>40% 或 面积>50%）→ 全图VL
    2. 结构化OCR (structured_ocr)：手写面积比极低（<5%）→ 结构化分区
    3. 预路由后备：连通组件判定密集手写，但若 YOLO 检测到 >=3 个 figure 块
       说明有明确分区结构 → YOLO+VL块级；否则 → 全图VL
    4. YOLO+VL块级 (yolo_block_vl)：混合情况（默认路径）
    """
    content_width = max(1, int(content_bbox[2] - content_bbox[0]))
    content_height = max(1, int(content_bbox[3] - content_bbox[1]))
    content_area = max(1, content_width * content_height)
    total_lines = len(lines)

    if total_lines == 0:
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=False,
            reason=None,
            metrics={
                "total_lines": 0,
                "avg_line_width_ratio": 0.0,
                "avg_line_area_ratio": 0.0,
                "question_partition_count": question_partition_count,
                "anchor_count": anchor_count,
                "handwriting_line_ratio": 0.0,
                "handwriting_area_ratio": 0.0,
            },
            route_mode=ROUTE_STRUCTURED_OCR,
        )

    avg_line_width_ratio = mean(line.width for line in lines) / content_width
    avg_line_area_ratio = mean(line.width * line.height for line in lines) / content_area

    hw_line_ratio, hw_area_ratio = estimate_handwriting_ratio(lines, layout_blocks)
    figure_block_count = _count_figure_blocks(layout_blocks)

    metrics = {
        "total_lines": total_lines,
        "avg_line_width_ratio": round(avg_line_width_ratio, 4),
        "avg_line_area_ratio": round(avg_line_area_ratio, 5),
        "question_partition_count": question_partition_count,
        "anchor_count": anchor_count,
        "handwriting_line_ratio": round(hw_line_ratio, 4),
        "handwriting_area_ratio": round(hw_area_ratio, 4),
        "figure_block_count": figure_block_count,
    }

    if general_engine != "paddleocr_vl":
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=False, reason=None, metrics=metrics,
            route_mode=ROUTE_STRUCTURED_OCR,
        )

    # ── 策略1：手写比例高 → 全图VL ──
    if (
        hw_line_ratio > HANDWRITING_LINE_RATIO_THRESHOLD
        or hw_area_ratio > HANDWRITING_AREA_RATIO_THRESHOLD
    ):
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=True,
            reason="high_handwriting_ratio_direct_vl",
            metrics=metrics,
            route_mode=ROUTE_WHOLE_VL,
        )

    # ── 策略2：手写面积比极低 → 结构化OCR ──
    if hw_area_ratio < HANDWRITING_LOW_AREA_RATIO:
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=False,
            reason="low_handwriting_ratio_structured_ocr",
            metrics=metrics,
            route_mode=ROUTE_STRUCTURED_OCR,
        )

    # ── 策略3：预路由后备 — 连通组件判定密集手写 ──
    if preliminary_route_mode == ROUTE_WHOLE_VL:
        # 但如果 YOLO 检测到足够的 figure 块，说明有明确分区结构
        # （题目+图表+手写作答），更适合 YOLO+VL 块级识别
        if figure_block_count >= FIGURE_BLOCK_COUNT_FOR_YOLO_VL:
            return StructuredOCRRoutingDecision(
                use_direct_vl_page=False,
                reason="preliminary_overridden_by_figure_blocks",
                metrics=metrics,
                route_mode=ROUTE_YOLO_BLOCK_VL,
            )
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=True,
            reason="preliminary_dense_components_direct_vl",
            metrics=metrics,
            route_mode=ROUTE_WHOLE_VL,
        )

    # ── 策略4：混合情况 → YOLO+VL块级（默认）──
    return StructuredOCRRoutingDecision(
        use_direct_vl_page=False,
        reason="mixed_handwriting_yolo_block_vl",
        metrics=metrics,
        route_mode=ROUTE_YOLO_BLOCK_VL,
    )


def _connected_component_metrics(image_path: Path) -> dict:
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("L")
    array = np.array(image)
    _, binary = cv2.threshold(array, 215, 255, cv2.THRESH_BINARY_INV)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    page_area = max(1, array.shape[0] * array.shape[1])
    kept = 0
    small = 0
    area_ratios: list[float] = []

    for idx in range(1, num_labels):
        x, y, width, height, area = stats[idx]
        if area < 8:
            continue
        kept += 1
        area_ratio = area / page_area
        area_ratios.append(area_ratio)
        if (
            area_ratio <= 0.00015
            and width / array.shape[1] <= 0.08
            and height / array.shape[0] <= 0.05
        ):
            small += 1

    return {
        "component_count": kept,
        "small_component_ratio": round(small / max(1, kept), 4),
        "avg_component_area_ratio": round(float(mean(area_ratios)) if area_ratios else 0.0, 6),
    }
'''

path = r'd:\py\fzm\ai-wrongbook-demo\ai-wrongbook-demo\ai-wrongbook-demo\apps\api\src\services\ocr\routing.py'
with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

# 验证
with open(path, encoding='utf-8') as f:
    written = f.read()
print(f'Written {len(written)} chars, {written.count(chr(10))} lines')
print(f'Has figure_block_count: {"figure_block_count" in written}')
print(f'Has FIGURE_BLOCK_COUNT_FOR_YOLO_VL: {"FIGURE_BLOCK_COUNT_FOR_YOLO_VL" in written}')
print(f'Has preliminary_overridden: {"preliminary_overridden" in written}')
