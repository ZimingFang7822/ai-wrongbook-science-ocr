from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src.main import app
from src.routers import ocr as ocr_router
from src.services.document_processing.auto_partition import OCRLine, PartitionResult, QuestionPartition
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor
from src.services.ocr.base import OCRAdapter, OCRResult
from src.services.ocr.paddle_vl_ocr import PaddleOCRVLAdapter


class FakeLineSource:
    def __init__(self, lines: list[OCRLine], **kwargs) -> None:
        self.lines = lines

    def extract_lines(self, image_path: str | Path) -> list[OCRLine]:
        return list(self.lines)


class FakeOCRAdapter(OCRAdapter):
    mode = "fake"

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        question_type = (context or {}).get("question_type")
        if question_type == "formula":
            return OCRResult(text=r"\frac{1}{2}", confidence=0.88, engine="fake-formula")
        if question_type == "hybrid":
            element_type = (context or {}).get("element_type")
            if element_type == "answer":
                return OCRResult(text="答案：更换面积是11940m^2", confidence=0.92, normalized_text="答案：更换面积是11940m^2", engine="fake-hybrid")
            return OCRResult(text="设速度为5m/s^2", confidence=0.91, normalized_text="设速度为5m/s^2", engine="fake-hybrid")
        return OCRResult(text="plain", confidence=0.9, engine="fake-text")


class MixedLineOCRAdapter(OCRAdapter):
    mode = "fake-mixed"

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        with Image.open(image_path) as image:
            width = image.size[0]
        if (context or {}).get("question_type") == "hybrid":
            return OCRResult(text="反应前后原子种类 不变", confidence=0.95, normalized_text="反应前后原子种类 不变", engine="fake-hybrid")
        if width <= 120:
            return OCRResult(text="\u4e0d\u53d8", confidence=0.95, engine="fake-mixed")
        return OCRResult(text="(1)\u8be5\u53cd\u5e94\u524d\u540e\u539f\u5b50\u79cd\u7c7b", confidence=0.97, engine="fake-mixed")


class FakeDirectVLAdapter(PaddleOCRVLAdapter):
    def predict_page_layout(self, image_path):
        return {
            "res": {
                "width": 1000,
                "height": 1400,
                "parsing_res_list": [
                    {"block_label": "text", "block_content": "printed prompt", "block_bbox": [80, 80, 820, 150], "block_id": 1, "block_order": 1},
                    {"block_label": "image", "block_content": "", "block_bbox": [300, 250, 800, 700], "block_id": 2, "block_order": 2},
                ],
            }
        }


def _blank_page(tmp_path: Path, name: str = "page.png", size: tuple[int, int] = (1000, 1400)) -> Path:
    image_path = tmp_path / name
    Image.new("RGB", size, "white").save(image_path)
    return image_path


def _demo_lines() -> list[OCRLine]:
    return [
        OCRLine("\u5b66\u6821\uff1a\u7406\u79d1\u6d4b\u8bd5", 0.99, 120, 40, 360, 82),
        OCRLine("\u4e00\u3001\u9009\u62e9\u9898", 0.98, 120, 110, 300, 150),
        OCRLine("1. known x+1=2", 0.97, 100, 220, 380, 260),
        OCRLine("A. 1", 0.96, 130, 280, 220, 318),
        OCRLine("B. 2", 0.96, 260, 280, 350, 318),
        OCRLine("x^2+y^2=1", 0.91, 130, 340, 320, 378),
        OCRLine("\u7b54\u6848\uff1aB", 0.94, 130, 520, 270, 560),
        OCRLine("\u221a", 0.95, 930, 600, 960, 630),
    ]


def _demo_partition() -> PartitionResult:
    return PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(80, 30, 960, 1320),
        student_id_region={"x": 110, "y": 40, "w": 280, "h": 44},
        question_regions=[{"question_no": 1, "x": 90, "y": 210, "w": 760, "h": 420}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 90, "y": 210, "w": 760, "h": 420},
                prompt_region={"x": 90, "y": 210, "w": 760, "h": 220},
                answer_region={"x": 120, "y": 500, "w": 320, "h": 90},
                diagram_regions=[{"x": 520, "y": 300, "w": 180, "h": 150}],
                debug={},
            )
        ],
        debug={
            "anchor_count": 1,
            "column_bands": [[80, 960]],
            "missing_question_nos": [],
            "layout_blocks": [
                {"label": "title", "score": 0.93, "bbox": [120, 40, 360, 82]},
                {"label": "plain text", "score": 0.81, "bbox": [120, 110, 300, 150]},
                {"label": "figure", "score": 0.82, "bbox": [520, 300, 700, 450]},
            ],
        },
    )


def _mixed_line_page(tmp_path: Path) -> Path:
    image_path = tmp_path / "mixed.png"
    image = Image.new("RGB", (600, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 20), "(1)\u8be5\u53cd\u5e94\u524d\u540e\u539f\u5b50\u79cd\u7c7b", fill="black")
    draw.line((10, 52, 560, 52), fill="black", width=2)
    draw.rectangle((470, 12, 540, 48), outline="red", width=4)
    draw.line((478, 42, 500, 16), fill="red", width=4)
    draw.line((505, 16, 520, 42), fill="red", width=4)
    draw.line((528, 42, 540, 16), fill="red", width=4)
    image.save(image_path)
    return image_path


def _midline_marking_page(tmp_path: Path) -> Path:
    image_path = tmp_path / "midline_marking.png"
    image = Image.new("RGB", (900, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 24), "\u7816\uff0c\u66f4\u6362\u9762\u79ef\u662f\u591a\u5c11\u5e73\u65b9\u7c73\uff1f\u5982\u679c\u7528\u8fb9\u957f", fill="black")
    draw.text((680, 24), "\u81f3\u5c11\u9700\u8981", fill="black")
    draw.rectangle((470, 8, 640, 72), outline="red", width=4)
    draw.line((486, 20, 625, 20), fill="red", width=3)
    draw.line((486, 38, 625, 38), fill="red", width=3)
    draw.line((486, 56, 625, 56), fill="red", width=3)
    image.save(image_path)
    return image_path


def test_unified_science_ocr_processor_outputs_standard_elements(tmp_path: Path):
    image_path = _blank_page(tmp_path)
    lines = _demo_lines()
    partition = _demo_partition()

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )

    result = processor.run(image_path, expected_question_nos=[1], subject_hint="math")

    assert result["document_type"] == "science_exam_ocr"
    assert result["page_count"] == 1
    assert result["question_bboxes"][0]["question_id"] == "Q1"
    assert result["pages"][0]["element_count"] == result["element_count"]
    types = [item["type"] for item in result["elements"]]
    assert "page_header" in types
    assert "section_title" in types
    assert "question_no" in types
    assert "stem" in types
    assert "option" in types
    assert "answer" in types
    assert "figure" in types
    assert "marking" in types
    assert types.count("figure") == 1
    formula_stem = next(
        item
        for item in result["elements"]
        if item["type"] == "stem" and "formula" in item["metadata"].get("semantic_tags", [])
    )
    assert formula_stem["content_type"] == "latex"
    assert formula_stem["latex"] == r"\frac{1}{2}"
    assert formula_stem["parent_question_id"] == "Q1"
    option = next(item for item in result["elements"] if item["type"] == "option")
    assert option["subtype"].startswith("choice_option_")
    assert "json_path" in result["artifacts"]
    assert "overlay_path" in result["artifacts"]


def test_direct_vl_keeps_image_blocks_and_handwritten_annotations(tmp_path: Path):
    image_path = _blank_page(tmp_path)
    handwritten = OCRLine("answer", 0.70, 120, 180, 360, 225)
    processor = UnifiedScienceOCRProcessor(
        partition_detector=None,
        line_source=FakeLineSource([handwritten]),
        ocr_adapter=FakeDirectVLAdapter(),
        project_root=tmp_path,
    )

    result = processor._run_direct_vl_page(
        path=image_path,
        content_bbox=(0, 0, 1000, 1400),
        page_width=1000,
        page_height=1400,
        lines=[handwritten],
        subject_hint="math",
        artifacts_root=tmp_path / "artifacts",
        routing=type("Routing", (), {"metrics": {}, "reason": "test"})(),
    )

    image = next(item for item in result["elements"] if item["type"] == "figure")
    answer = next(item for item in result["elements"] if item["type"] == "answer")
    assert image["image_patch"]
    assert image["ocr_text"] == ""
    assert answer["subtype"] == "handwritten_line"
    assert result["element_type_counts"] == {"page_block": 1, "figure": 1, "answer": 1}


def test_structured_ocr_keeps_figure_when_text_layout_overlaps_it(tmp_path: Path):
    image_path = _blank_page(tmp_path, "text_over_image.png")
    lines = [OCRLine("1. prompt", 0.98, 100, 120, 420, 165)]
    partition = PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(0, 0, 1000, 1400),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 80, "y": 100, "w": 800, "h": 700}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 80, "y": 100, "w": 800, "h": 700},
                prompt_region={"x": 80, "y": 100, "w": 800, "h": 120},
                answer_region={"x": 80, "y": 220, "w": 800, "h": 580},
                diagram_regions=[{"x": 300, "y": 260, "w": 400, "h": 300}],
                debug={},
            )
        ],
        debug={
            "anchor_count": 1,
            "column_bands": [[0, 1000]],
            "missing_question_nos": [],
            "layout_blocks": [
                {"label": "plain text", "score": 0.99, "bbox": [150, 200, 850, 700]},
                {"label": "figure", "score": 0.60, "bbox": [300, 260, 700, 560]},
            ],
        },
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        project_root=tmp_path,
    )
    result = processor.run(image_path, expected_question_nos=[1], subject_hint="math")

    assert any(item["type"] == "figure" for item in result["elements"])


def test_mixed_line_is_split_into_prompt_and_answer(tmp_path: Path):
    image_path = _mixed_line_page(tmp_path)
    lines = [OCRLine("(1)\u8be5\u53cd\u5e94\u524d\u540e\u539f\u5b50\u79cd\u7c7b \u4e0d\u53d8", 0.97, 10, 10, 580, 70)]
    partition = PartitionResult(
        page_width=600,
        page_height=120,
        content_bbox=(0, 0, 600, 120),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 0, "y": 0, "w": 600, "h": 120}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 0, "y": 0, "w": 600, "h": 120},
                prompt_region={"x": 0, "y": 0, "w": 600, "h": 120},
                answer_region={"x": 0, "y": 0, "w": 600, "h": 120},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={"anchor_count": 1, "column_bands": [[0, 600]], "missing_question_nos": [], "layout_blocks": []},
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=MixedLineOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )
    result = processor.run(image_path, expected_question_nos=[1], subject_hint="chemistry")

    q1_items = [item for item in result["elements"] if item["parent_question_id"] == "Q1"]
    assert any(item["type"] in {"stem", "sub_question"} and item["source"] == "mixed_line_split" for item in q1_items)
    assert any(item["type"] == "answer" and item["ocr_text"] == "\u4e0d\u53d8" for item in q1_items)


def test_formula_inside_answer_region_keeps_answer_semantics(tmp_path: Path):
    image_path = _blank_page(tmp_path, "formula_answer.png")
    lines = [
        OCRLine("1. compute area", 0.98, 100, 160, 360, 200),
        OCRLine("12x3=36", 0.94, 120, 280, 280, 318),
        OCRLine("\u7b54\uff1a36", 0.95, 120, 340, 220, 378),
    ]
    partition = PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(0, 0, 1000, 1400),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 80, "y": 140, "w": 500, "h": 320}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 80, "y": 140, "w": 500, "h": 320},
                prompt_region={"x": 80, "y": 140, "w": 500, "h": 90},
                answer_region={"x": 100, "y": 240, "w": 360, "h": 180},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={"anchor_count": 1, "column_bands": [[0, 1000]], "missing_question_nos": [], "layout_blocks": []},
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )

    result = processor.run(image_path, expected_question_nos=[1], subject_hint="math")

    formula_answer = next(item for item in result["elements"] if item["ocr_text"] == r"\frac{1}{2}")
    assert formula_answer["type"] == "answer"
    assert formula_answer["subtype"] == "formula_answer"
    assert formula_answer["content_type"] == "latex"
    assert set(formula_answer["metadata"]["semantic_tags"]) >= {"answer", "formula"}
    text_answer = next(item for item in result["elements"] if item["ocr_text"] == "\u7b54\uff1a36")
    assert text_answer["type"] == "answer"
    assert text_answer["subtype"] == "student_answer"
    assert text_answer["content_type"] == "text"
    assert set(text_answer["metadata"]["semantic_tags"]) >= {"answer", "text"}


def test_mixed_text_formula_answer_is_tagged_hybrid(tmp_path: Path):
    image_path = _blank_page(tmp_path, "hybrid_answer.png")
    lines = [
        OCRLine("1. compute area", 0.98, 100, 160, 360, 200),
        OCRLine("\u7b54\uff1a\u66f4\u6362\u9762\u79ef\u662f11940m2", 0.95, 120, 280, 420, 320),
    ]
    partition = PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(0, 0, 1000, 1400),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 80, "y": 140, "w": 500, "h": 320}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 80, "y": 140, "w": 500, "h": 320},
                prompt_region={"x": 80, "y": 140, "w": 500, "h": 90},
                answer_region={"x": 100, "y": 240, "w": 360, "h": 180},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={"anchor_count": 1, "column_bands": [[0, 1000]], "missing_question_nos": [], "layout_blocks": []},
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )

    result = processor.run(image_path, expected_question_nos=[1], subject_hint="math")

    hybrid_answer = next(item for item in result["elements"] if item["subtype"] == "hybrid_answer")
    assert hybrid_answer["type"] == "answer"
    assert hybrid_answer["subtype"] == "hybrid_answer"
    assert hybrid_answer["content_type"] == "mixed_text_formula"
    assert hybrid_answer["ocr_text"].endswith("11940m^2")
    assert set(hybrid_answer["metadata"]["semantic_tags"]) >= {"answer", "hybrid"}
    assert "hybrid" in hybrid_answer["metadata"]["engine"]


def test_colored_midline_marking_is_not_split_as_inline_answer(tmp_path: Path):
    image_path = _midline_marking_page(tmp_path)
    line_text = (
        "\u7816\uff0c\u66f4\u6362\u9762\u79ef\u662f\u591a\u5c11\u5e73\u65b9\u7c73\uff1f"
        "\u5982\u679c\u7528\u8fb9\u957f\u662f20\u5398\u7c73\u7684\u6b63\u65b9\u5f62\u74f7\u7816\uff0c\u81f3\u5c11\u9700\u8981"
    )
    lines = [OCRLine(line_text, 0.98, 20, 8, 860, 76)]
    partition = PartitionResult(
        page_width=900,
        page_height=120,
        content_bbox=(0, 0, 900, 120),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 3, "x": 0, "y": 0, "w": 900, "h": 120}],
        question_partitions=[
            QuestionPartition(
                question_no=3,
                question_region={"question_no": 3, "x": 0, "y": 0, "w": 900, "h": 120},
                prompt_region={"x": 0, "y": 0, "w": 900, "h": 120},
                answer_region={"x": 0, "y": 0, "w": 900, "h": 120},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={"anchor_count": 1, "column_bands": [[0, 900]], "missing_question_nos": [], "layout_blocks": []},
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=MixedLineOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )

    result = processor.run(image_path, expected_question_nos=[3], subject_hint="math")

    q3_items = [item for item in result["elements"] if item["parent_question_id"] == "Q3"]
    assert not any(item["source"] == "mixed_line_split" and item["type"] == "answer" for item in q3_items)
    assert not any(item["subtype"] == "inline_handwritten_answer" for item in q3_items)


def test_yolo_text_formula_region_is_not_emitted_as_figure(tmp_path: Path):
    image_path = _blank_page(tmp_path, "yolo_formula.png")
    lines = [
        OCRLine("2. solve area", 0.98, 100, 160, 340, 200),
        OCRLine("12x3+5=41", 0.95, 140, 280, 360, 320),
    ]
    partition = PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(0, 0, 1000, 1400),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 2, "x": 80, "y": 140, "w": 500, "h": 280}],
        question_partitions=[
            QuestionPartition(
                question_no=2,
                question_region={"question_no": 2, "x": 80, "y": 140, "w": 500, "h": 280},
                prompt_region={"x": 80, "y": 140, "w": 500, "h": 70},
                answer_region={"x": 100, "y": 240, "w": 360, "h": 120},
                diagram_regions=[{"x": 130, "y": 260, "w": 260, "h": 90}],
                debug={},
            )
        ],
        debug={
            "anchor_count": 1,
            "column_bands": [[0, 1000]],
            "missing_question_nos": [],
            "layout_blocks": [
                {"label": "plain text", "score": 0.9, "bbox": [100, 150, 360, 205]},
                {"label": "isolate_formula", "score": 0.92, "bbox": [130, 260, 390, 350]},
            ],
        },
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )

    result = processor.run(image_path, expected_question_nos=[2], subject_hint="math")

    q2_items = [item for item in result["elements"] if item["parent_question_id"] == "Q2"]
    assert not any(item["type"] == "figure" for item in q2_items)
    formula_answer = next(item for item in q2_items if item["type"] == "answer")
    assert "formula" in formula_answer["metadata"].get("semantic_tags", [])


def test_dense_text_in_yolo_figure_block_is_reclassified_as_text(tmp_path: Path):
    lines = [
        OCRLine("worked answer one", 0.70, 120, 220, 700, 270),
        OCRLine("worked answer two", 0.72, 120, 290, 700, 340),
    ]
    processor = UnifiedScienceOCRProcessor(
        partition_detector=None,
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        project_root=tmp_path,
    )

    assert processor._is_text_like_layout_block([100, 200, 800, 400], lines)


def test_header_lines_are_gated_by_yolo_header_blocks(tmp_path: Path):
    image_path = _blank_page(tmp_path, "header_gate.png")
    lines = [
        OCRLine("学校：理科测试", 0.99, 120, 40, 360, 82),
        OCRLine("无关顶部联系线", 0.98, 700, 40, 900, 80),
        OCRLine("1. known x+1=2", 0.97, 100, 220, 380, 260),
    ]
    partition = PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(0, 0, 1000, 1400),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 90, "y": 210, "w": 760, "h": 220}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 90, "y": 210, "w": 760, "h": 220},
                prompt_region={"x": 90, "y": 210, "w": 760, "h": 120},
                answer_region={"x": 120, "y": 330, "w": 320, "h": 70},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={
            "anchor_count": 1,
            "column_bands": [[0, 1000]],
            "missing_question_nos": [],
            "layout_blocks": [
                {"label": "title", "score": 0.94, "bbox": [110, 35, 370, 88]},
                {"label": "plain text", "score": 0.91, "bbox": [95, 215, 390, 265]},
            ],
        },
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )
    result = processor.run(image_path, expected_question_nos=[1], subject_hint="math")

    header_texts = [item["ocr_text"] for item in result["elements"] if item["type"] == "page_header"]
    assert "学校：理科测试" in header_texts
    assert "无关顶部联系线" not in header_texts


def test_hybrid_stem_uses_mixed_content_type_for_physics_units(tmp_path: Path):
    image_path = _blank_page(tmp_path, "physics_hybrid.png")
    lines = [
        OCRLine("1. compute speed", 0.98, 100, 160, 360, 200),
        OCRLine("设速度为5m/s2", 0.94, 120, 220, 340, 260),
    ]
    partition = PartitionResult(
        page_width=1000,
        page_height=1400,
        content_bbox=(0, 0, 1000, 1400),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 80, "y": 140, "w": 500, "h": 200}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 80, "y": 140, "w": 500, "h": 200},
                prompt_region={"x": 80, "y": 140, "w": 500, "h": 140},
                answer_region={"x": 100, "y": 300, "w": 320, "h": 40},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={"anchor_count": 1, "column_bands": [[0, 1000]], "missing_question_nos": [], "layout_blocks": []},
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        review_confidence=0.75,
        project_root=tmp_path,
    )

    result = processor.run(image_path, expected_question_nos=[1], subject_hint="physics")

    hybrid_stem = next(item for item in result["elements"] if item["subtype"] == "hybrid_prompt")
    assert hybrid_stem["content_type"] == "mixed_text_formula"
    assert hybrid_stem["ocr_text"].endswith("5m/s^2")


def test_yolo_image_block_is_preserved_and_its_text_is_not_emitted(tmp_path: Path):
    image_path = _blank_page(tmp_path, "yolo_image_only.png")
    lines = [
        OCRLine("1. identify the diagram", 0.98, 80, 120, 360, 155),
        OCRLine("text inside image", 0.97, 460, 250, 680, 290),
    ]
    partition = PartitionResult(
        page_width=1000,
        page_height=800,
        content_bbox=(0, 0, 1000, 800),
        student_id_region={"x": 0, "y": 0, "w": 1, "h": 1},
        question_regions=[{"question_no": 1, "x": 60, "y": 100, "w": 760, "h": 420}],
        question_partitions=[
            QuestionPartition(
                question_no=1,
                question_region={"question_no": 1, "x": 60, "y": 100, "w": 760, "h": 420},
                prompt_region={"x": 60, "y": 100, "w": 760, "h": 420},
                answer_region={"x": 60, "y": 500, "w": 760, "h": 80},
                diagram_regions=[],
                debug={},
            )
        ],
        debug={
            "anchor_count": 1,
            "column_bands": [[0, 1000]],
            "missing_question_nos": [],
            "layout_blocks": [
                {"label": "plain text", "score": 0.95, "bbox": [70, 110, 370, 165]},
                {"label": "figure", "score": 0.92, "bbox": [430, 200, 720, 420]},
            ],
        },
    )

    class FakeDetector:
        def partition(self, image_path, expected_question_nos=None):
            return partition

    processor = UnifiedScienceOCRProcessor(
        partition_detector=FakeDetector(),
        line_source=FakeLineSource(lines),
        ocr_adapter=FakeOCRAdapter(),
        project_root=tmp_path,
    )
    result = processor.run(image_path, expected_question_nos=[1], subject_hint="physics")

    figures = [item for item in result["elements"] if item["type"] == "figure"]
    assert len(figures) == 1
    assert figures[0]["parent_question_id"] == "Q1"
    assert figures[0]["image_patch"] and Path(figures[0]["image_patch"]).exists()
    assert not any(item["ocr_text"] == "text inside image" for item in result["elements"])


def test_direct_vl_supplements_yolo_images_and_skips_image_text(tmp_path: Path, monkeypatch):
    image_path = _blank_page(tmp_path, "direct_vl_image.png")
    partition = _demo_partition()
    processor = UnifiedScienceOCRProcessor(
        partition_detector=object(),
        line_source=FakeLineSource([]),
        ocr_adapter=FakeOCRAdapter(),
        project_root=tmp_path,
    )

    class FakePageVL:
        def predict_page_layout(self, path):
            return {
                "res": {
                    "parsing_res_list": [
                        {"block_id": 1, "block_order": 1, "block_label": "text", "block_content": "outside figure", "block_bbox": [100, 220, 380, 260]},
                        {"block_id": 2, "block_order": 2, "block_label": "text", "block_content": "inside figure", "block_bbox": [540, 320, 660, 360]},
                    ]
                }
            }

    monkeypatch.setattr(processor, "_resolve_direct_vl_adapter", lambda: FakePageVL())
    payload = processor._run_direct_vl_page(
        path=image_path,
        result=partition,
        layout_blocks=partition.debug["layout_blocks"],
        subject_hint="math",
        artifacts_root=tmp_path / "direct_artifacts",
        routing=SimpleNamespace(metrics={}, reason="test"),
    )

    assert any(item["ocr_text"] == "outside figure" for item in payload["elements"])
    assert not any(item["ocr_text"] == "inside figure" for item in payload["elements"])
    assert any(item["type"] == "figure" and item["image_patch"] for item in payload["elements"])


def test_structured_ocr_endpoint_returns_standard_json(tmp_path: Path, monkeypatch):
    image_path = _blank_page(tmp_path, "scan.png")
    lines = _demo_lines()
    partition = _demo_partition()

    class RouteLineSource:
        def __init__(self, cache_dir=None, language="ch", **kwargs) -> None:
            self.cache_dir = cache_dir

        def extract_lines(self, image_path: str | Path) -> list[OCRLine]:
            return list(lines)

    class RouteLayoutSource:
        def __init__(self, cache_dir=None, repo_dir=None) -> None:
            self.cache_dir = cache_dir
            self.repo_dir = repo_dir

    class RouteDetector:
        def __init__(self, ocr_source=None, layout_source=None) -> None:
            self.ocr_source = ocr_source
            self.layout_source = layout_source

        def partition(self, image_path, expected_question_nos=None):
            return partition

    monkeypatch.setattr(ocr_router, "PaddleOCRLineSource", RouteLineSource)
    monkeypatch.setattr(ocr_router, "DocLayoutYoloBlockSource", RouteLayoutSource)
    monkeypatch.setattr(ocr_router, "HybridPartitionDetector", RouteDetector)
    monkeypatch.setattr(ocr_router, "build_ocr_adapter", lambda settings: FakeOCRAdapter())
    client = TestClient(app)

    response = client.post(
        "/ocr/structured",
        json={
            "scan_path": str(image_path),
            "question_nos": [1],
            "subject_hint": "math",
            "save_artifacts": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["element_count"] >= 7
    assert payload["pages"][0]["elements"][0]["reading_order"] == 1
    assert any(item["type"] == "question_no" for item in payload["elements"])
    assert any(
        item["type"] == "stem" and "formula" in item["metadata"].get("semantic_tags", [])
        for item in payload["elements"]
    )
    assert any(item["type"] == "marking" for item in payload["elements"])
