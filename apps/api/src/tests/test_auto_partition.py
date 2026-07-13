from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.db import models
from src.db.session import Base, get_db
from src.main import app
from src.routers import assignments as assignments_router
from src.services.document_processing.auto_partition import HybridPartitionDetector, OCRLine, PartitionResult
from src.services.document_processing.doclayout import LayoutBlock


class FakeOCRSource:
    def __init__(self, lines: list[OCRLine]) -> None:
        self.lines = lines

    def extract_lines(self, image_path: str | Path) -> list[OCRLine]:
        return list(self.lines)


def _blank_page(tmp_path: Path, name: str = "page.png", size: tuple[int, int] = (1000, 1400)) -> Path:
    image_path = tmp_path / name
    Image.new("RGB", size, "white").save(image_path)
    return image_path


def test_hybrid_partition_detects_regions_from_question_anchors(tmp_path: Path):
    image_path = _blank_page(tmp_path)
    detector = HybridPartitionDetector(
        ocr_source=FakeOCRSource(
            [
                OCRLine("\u59d3\u540d\uff1a\u5f20\u4e09", 0.99, 120, 60, 360, 100),
                OCRLine("1. first question", 0.98, 90, 220, 420, 260),
                OCRLine("answer 42", 0.97, 120, 300, 360, 340),
                OCRLine("2. second question", 0.98, 92, 560, 420, 600),
                OCRLine("answer 84", 0.97, 125, 660, 360, 700),
            ]
        )
    )

    result = detector.partition(image_path, expected_question_nos=[1, 2])

    assert result.student_id_region["y"] <= 60
    assert [region["question_no"] for region in result.question_regions] == [1, 2]
    assert result.question_regions[0]["y"] < result.question_regions[1]["y"]
    assert result.question_regions[0]["h"] > 100


def test_hybrid_partition_infers_leading_question_when_first_anchor_is_missing(tmp_path: Path):
    image_path = _blank_page(tmp_path)
    detector = HybridPartitionDetector(
        ocr_source=FakeOCRSource(
            [
                OCRLine("\u59d3\u540d\uff1a\u5f20\u4e09", 0.99, 120, 60, 360, 100),
                OCRLine("\u7b2c\u4e00\u9898\u8ba1\u7b97\u8fc7\u7a0b", 0.95, 110, 220, 420, 260),
                OCRLine("1+1=2", 0.96, 110, 280, 260, 320),
                OCRLine("2. second question", 0.98, 92, 620, 420, 660),
                OCRLine("answer 84", 0.97, 125, 700, 360, 740),
            ]
        )
    )

    result = detector.partition(image_path, expected_question_nos=[1, 2])

    assert [region["question_no"] for region in result.question_regions] == [1, 2]
    assert result.debug["anchors"][0]["synthetic"] is True
    assert result.question_regions[0]["y"] < result.question_regions[1]["y"]


def test_hybrid_partition_infers_q1_without_expected_numbers(tmp_path: Path):
    image_path = _blank_page(tmp_path)
    detector = HybridPartitionDetector(
        ocr_source=FakeOCRSource(
            [
                OCRLine("\u59d3\u540d\uff1a\u5f20\u4e09", 0.99, 120, 60, 360, 100),
                OCRLine("\u957f\u65b9\u4f53\u7684\u8868\u9762\u79ef", 0.98, 260, 140, 620, 182),
                OCRLine("\u5546\u573a\u91cc\u4e2d\u592e\u7a7a\u8c03\u7684\u901a\u98ce\u7ba1\u662f\u957f\u65b9\u4f53\u5f62\u72b6", 0.97, 90, 220, 760, 260),
                OCRLine("\u5236\u4f5c\u4e00\u8282\u901a\u98ce\u7ba1\u81f3\u5c11\u7528\u94c1\u677f\u591a\u5c11\u5e73\u65b9\u7c73\uff1f", 0.97, 92, 276, 780, 318),
                OCRLine("1.2x0.4x4", 0.94, 180, 340, 420, 378),
                OCRLine("2. second question", 0.98, 92, 620, 420, 660),
                OCRLine("answer 84", 0.97, 125, 700, 360, 740),
            ]
        )
    )

    result = detector.partition(image_path)

    assert [region["question_no"] for region in result.question_regions][:2] == [1, 2]
    assert result.debug["anchors"][0]["source"] == "synthetic_prefix_inferred"


def test_layout_filter_discards_near_identical_text_figure_duplicate():
    detector = HybridPartitionDetector(ocr_source=FakeOCRSource([]))
    blocks = [
        LayoutBlock("plain text", 0.91, 100, 200, 600, 180),
        LayoutBlock("figure", 0.21, 100, 200, 600, 180),
    ]

    filtered = detector._filter_layout_blocks(blocks, (1000, 1400), (0, 0, 1000, 1400))

    assert len(filtered) == 1
    assert filtered[0].label == "plain text"


def test_layout_filter_keeps_sparse_text_on_a_real_figure_as_an_image():
    detector = HybridPartitionDetector(ocr_source=FakeOCRSource([]))
    blocks = [
        LayoutBlock("plain text", 0.91, 100, 200, 600, 400),
        LayoutBlock("figure", 0.60, 100, 200, 600, 400),
    ]
    lines = [OCRLine("x", 0.99, 360, 280, 390, 320)]

    filtered = detector._filter_layout_blocks(blocks, (1000, 1400), (0, 0, 1000, 1400), lines)

    assert len(filtered) == 1
    assert filtered[0].label == "figure"


def test_auto_partition_endpoint_can_save_template(tmp_path: Path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(engine)
    db: Session = TestingSession()
    assignment = models.Assignment(title="Demo", subject="math", grade_level="G5", class_name="Class 1")
    db.add(assignment)
    db.flush()
    db.add(
        models.Question(
            assignment_id=assignment.id,
            question_no=1,
            question_type="short_answer",
            prompt_text="Q1",
            standard_answer="42",
            knowledge_point="calc",
            difficulty="medium",
            max_score=1,
        )
    )
    db.commit()

    scan_path = _blank_page(tmp_path, "scan.png")

    class FakeLineSource:
        def __init__(self, cache_dir=None) -> None:
            self.cache_dir = cache_dir

    class FakeLayoutSource:
        def __init__(self, cache_dir=None, repo_dir=None) -> None:
            self.cache_dir = cache_dir
            self.repo_dir = repo_dir

    class FakeDetector:
        def __init__(self, ocr_source=None, layout_source=None) -> None:
            self.ocr_source = ocr_source
            self.layout_source = layout_source

        def partition(self, image_path, expected_question_nos=None):
            return PartitionResult(
                page_width=1000,
                page_height=1400,
                content_bbox=(80, 40, 920, 1320),
                student_id_region={"x": 100, "y": 60, "w": 320, "h": 72},
                question_regions=[{"question_no": 1, "x": 90, "y": 220, "w": 780, "h": 260}],
                debug={
                    "line_count": 1,
                    "anchor_count": 1,
                    "anchors": [],
                    "column_bands": [[80, 920]],
                    "missing_question_nos": [],
                },
            )

        def save_debug_artifacts(self, image_path, result, output_dir):
            return {
                "overlay_path": str(Path(output_dir) / "overlay.png"),
                "json_path": str(Path(output_dir) / "result.json"),
            }

    def override_get_db():
        try:
            yield db
        finally:
            pass

    monkeypatch.setattr(assignments_router, "PaddleOCRLineSource", FakeLineSource)
    monkeypatch.setattr(assignments_router, "DocLayoutYoloBlockSource", FakeLayoutSource)
    monkeypatch.setattr(assignments_router, "HybridPartitionDetector", FakeDetector)
    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    response = client.post(
        f"/assignments/{assignment.id}/template/auto-partition",
        json={"scan_path": str(scan_path), "save": True},
    )

    app.dependency_overrides.clear()
    db.expire_all()
    refreshed = db.get(models.Assignment, assignment.id)
    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    assert refreshed.template is not None
    assert refreshed.template.question_regions[0]["question_no"] == 1
