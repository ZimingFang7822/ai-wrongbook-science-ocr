from PIL import Image, ImageDraw

from src.services.document_processing.auto_partition import OCRLine
from src.services.ocr.routing import (
    ROUTE_STRUCTURED_OCR,
    ROUTE_WHOLE_VL,
    ROUTE_YOLO_BLOCK_VL,
    decide_structured_ocr_route,
    decide_structured_ocr_route_from_image,
)


def _dense_note_lines(count: int = 120) -> list[OCRLine]:
    """Simulate dense handwritten note lines with low OCR confidence."""
    lines = []
    for idx in range(count):
        x1 = 40 + (idx % 6) * 160
        y1 = 20 + idx * 12
        lines.append(OCRLine(
            text=f"line-{idx}",
            score=0.72,
            x1=x1,
            y1=y1,
            x2=x1 + 120,
            y2=y1 + 48,
        ))
    return lines


def _exam_lines(count: int = 37) -> list[OCRLine]:
    lines = []
    for idx in range(count):
        x1 = 60
        y1 = 40 + idx * 28
        lines.append(OCRLine(
            text=f"question-{idx}",
            score=0.97,
            x1=x1,
            y1=y1,
            x2=x1 + 460,
            y2=y1 + 44,
        ))
    return lines


def test_dense_small_blocks_route_to_direct_vl():
    """Dense handwritten notes with low confidence → whole_vl route."""
    decision = decide_structured_ocr_route(
        general_engine="paddleocr_vl",
        lines=_dense_note_lines(),
        content_bbox=(0, 0, 2344, 1658),
        question_partition_count=2,
        anchor_count=2,
    )

    assert decision.route_mode == ROUTE_WHOLE_VL


def test_exam_style_page_keeps_structured_ocr():
    """Pure printed exam with high confidence → structured_ocr route."""
    decision = decide_structured_ocr_route(
        general_engine="paddleocr_vl",
        lines=_exam_lines(),
        content_bbox=(0, 0, 1280, 1564),
        question_partition_count=4,
        anchor_count=4,
    )

    assert decision.route_mode == ROUTE_STRUCTURED_OCR


def test_non_vl_engine_never_routes_to_direct_vl():
    decision = decide_structured_ocr_route(
        general_engine="paddleocr",
        lines=_dense_note_lines(),
        content_bbox=(0, 0, 2344, 1658),
        question_partition_count=2,
        anchor_count=2,
    )

    assert decision.use_direct_vl_page is False
    assert decision.route_mode == ROUTE_STRUCTURED_OCR


def test_dense_small_component_image_routes_to_direct_vl(tmp_path):
    image_path = tmp_path / "dense.png"
    image = Image.new("L", (1600, 1200), 255)
    draw = ImageDraw.Draw(image)
    for idx in range(700):
        x = 10 + (idx % 35) * 44
        y = 10 + (idx // 35) * 28
        draw.rectangle((x, y, x + 6, y + 6), fill=0)
    image.save(image_path)

    decision = decide_structured_ocr_route_from_image(
        general_engine="paddleocr_vl",
        image_path=image_path,
    )

    assert decision.use_direct_vl_page is True
    assert decision.reason == "dense_small_components_direct_vl"


def test_large_component_exam_image_keeps_structured_ocr(tmp_path):
    image_path = tmp_path / "exam.png"
    image = Image.new("L", (1600, 1200), 255)
    draw = ImageDraw.Draw(image)
    for idx in range(40):
        x = 60
        y = 20 + idx * 28
        draw.rectangle((x, y, x + 520, y + 18), fill=0)
    image.save(image_path)

    decision = decide_structured_ocr_route_from_image(
        general_engine="paddleocr_vl",
        image_path=image_path,
    )

    assert decision.use_direct_vl_page is False
