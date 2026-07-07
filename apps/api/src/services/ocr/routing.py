from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.services.document_processing.auto_partition import OCRLine


# Dense handwritten note pages tend to have many short OCR lines and very
# weak question anchors. Those pages are a poor fit for question-centric
# structured OCR and should fall back to direct VL page parsing.
DENSE_LINE_COUNT_THRESHOLD = 90
AVG_LINE_WIDTH_RATIO_THRESHOLD = 0.14
AVG_LINE_AREA_RATIO_THRESHOLD = 0.0045
MAX_QUESTION_PARTITIONS_FOR_DIRECT_VL = 3
MAX_ANCHOR_COUNT_FOR_DIRECT_VL = 3
COMPONENT_COUNT_THRESHOLD = 650
AVG_COMPONENT_AREA_RATIO_THRESHOLD = 0.0002
SMALL_COMPONENT_RATIO_THRESHOLD = 0.88


@dataclass(slots=True)
class StructuredOCRRoutingDecision:
    use_direct_vl_page: bool
    reason: str | None
    metrics: dict


def decide_structured_ocr_route_from_image(
    *,
    general_engine: str | None,
    image_path: str | Path,
) -> StructuredOCRRoutingDecision:
    metrics = _connected_component_metrics(Path(image_path))
    if general_engine != "paddleocr_vl":
        return StructuredOCRRoutingDecision(use_direct_vl_page=False, reason=None, metrics=metrics)
    if (
        metrics["component_count"] >= COMPONENT_COUNT_THRESHOLD
        and metrics["avg_component_area_ratio"] <= AVG_COMPONENT_AREA_RATIO_THRESHOLD
        and metrics["small_component_ratio"] >= SMALL_COMPONENT_RATIO_THRESHOLD
    ):
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=True,
            reason="dense_small_components_direct_vl",
            metrics=metrics,
        )
    return StructuredOCRRoutingDecision(use_direct_vl_page=False, reason=None, metrics=metrics)


def decide_structured_ocr_route(
    *,
    general_engine: str | None,
    lines: list[OCRLine],
    content_bbox: tuple[int, int, int, int],
    question_partition_count: int,
    anchor_count: int,
) -> StructuredOCRRoutingDecision:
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
            },
        )

    avg_line_width_ratio = mean(line.width for line in lines) / content_width
    avg_line_area_ratio = mean(line.width * line.height for line in lines) / content_area
    metrics = {
        "total_lines": total_lines,
        "avg_line_width_ratio": round(avg_line_width_ratio, 4),
        "avg_line_area_ratio": round(avg_line_area_ratio, 5),
        "question_partition_count": question_partition_count,
        "anchor_count": anchor_count,
    }

    if general_engine != "paddleocr_vl":
        return StructuredOCRRoutingDecision(use_direct_vl_page=False, reason=None, metrics=metrics)

    if (
        total_lines >= DENSE_LINE_COUNT_THRESHOLD
        and avg_line_width_ratio <= AVG_LINE_WIDTH_RATIO_THRESHOLD
        and avg_line_area_ratio <= AVG_LINE_AREA_RATIO_THRESHOLD
        and question_partition_count <= MAX_QUESTION_PARTITIONS_FOR_DIRECT_VL
        and anchor_count <= MAX_ANCHOR_COUNT_FOR_DIRECT_VL
    ):
        return StructuredOCRRoutingDecision(
            use_direct_vl_page=True,
            reason="dense_small_blocks_direct_vl",
            metrics=metrics,
        )

    return StructuredOCRRoutingDecision(use_direct_vl_page=False, reason=None, metrics=metrics)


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
