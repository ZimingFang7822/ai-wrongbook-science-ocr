from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.db import models
from src.db.session import Base, get_db
from src.main import app
from src.routers import submissions as submissions_router
from src.services.ocr.base import OCRAdapter, OCRResult


class LegacyOCRAdapter(OCRAdapter):
    mode = "legacy-fake"

    def recognize(self, image_path, context: dict | None = None) -> OCRResult:
        return OCRResult(text="legacy answer", confidence=0.61)


def _blank_page(tmp_path: Path, name: str = "page.png", size: tuple[int, int] = (1000, 1400)) -> Path:
    image_path = tmp_path / name
    Image.new("RGB", size, "white").save(image_path)
    return image_path


def _setup_submission(db: Session, scan_path: Path) -> tuple[int, int]:
    student = models.Student(student_code="S001", display_name="Alice", class_name="Class 1")
    assignment = models.Assignment(title="Demo", subject="math", grade_level="G5", class_name="Class 1")
    db.add_all([student, assignment])
    db.flush()
    db.add_all(
        [
            models.Question(
                assignment_id=assignment.id,
                question_no=1,
                question_type="short_answer",
                prompt_text="Q1",
                standard_answer="A1",
                knowledge_point="kp1",
                difficulty="medium",
                max_score=1,
            ),
            models.Question(
                assignment_id=assignment.id,
                question_no=2,
                question_type="short_answer",
                prompt_text="Q2",
                standard_answer="A2",
                knowledge_point="kp2",
                difficulty="medium",
                max_score=1,
            ),
        ]
    )
    db.add(
        models.PageTemplate(
            assignment_id=assignment.id,
            page_width=1000,
            page_height=1400,
            student_id_region={"x": 10, "y": 10, "w": 100, "h": 40},
            question_regions=[
                {"question_no": 1, "x": 100, "y": 200, "w": 300, "h": 120},
                {"question_no": 2, "x": 100, "y": 400, "w": 300, "h": 120},
            ],
        )
    )
    submission = models.Submission(
        assignment_id=assignment.id,
        student_id=student.id,
        scan_file_path=str(scan_path),
        status="uploaded",
    )
    db.add(submission)
    db.commit()
    return assignment.id, submission.id


def test_recognize_submission_prefers_structured_answers(tmp_path: Path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(engine)
    db: Session = TestingSession()
    _, submission_id = _setup_submission(db, _blank_page(tmp_path, "scan.png"))

    class DummyLineSource:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class DummyLayoutSource:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class DummyDetector:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class StructuredProcessor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, *args, **kwargs):
            return {
                "question_bboxes": [
                    {"question_id": "Q1", "question_no": 1},
                    {"question_id": "Q2", "question_no": 2},
                ],
                "elements": [
                    {"parent_question_id": "Q1", "type": "answer", "ocr_text": "第一行", "confidence": 0.91, "need_human_check": False, "reading_order": 1, "bbox": [0, 0, 10, 10]},
                    {"parent_question_id": "Q1", "type": "answer", "ocr_text": "第二行", "confidence": 0.89, "need_human_check": False, "reading_order": 2, "bbox": [0, 12, 10, 22]},
                    {"parent_question_id": "Q2", "type": "answer", "ocr_text": "Q2答案", "confidence": 0.83, "need_human_check": True, "reading_order": 3, "bbox": [0, 24, 10, 34]},
                ],
            }

    def override_get_db():
        try:
            yield db
        finally:
            pass

    monkeypatch.setattr(submissions_router, "PaddleOCRLineSource", DummyLineSource)
    monkeypatch.setattr(submissions_router, "DocLayoutYoloBlockSource", DummyLayoutSource)
    monkeypatch.setattr(submissions_router, "HybridPartitionDetector", DummyDetector)
    monkeypatch.setattr(submissions_router, "UnifiedScienceOCRProcessor", StructuredProcessor)
    monkeypatch.setattr(submissions_router, "build_ocr_adapter", lambda settings: LegacyOCRAdapter())
    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    response = client.post(f"/submissions/{submission_id}/recognize")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    payload = response.json()
    assert payload["ocr_pipeline"] == "structured_preferred"
    results = db.query(models.GradingResult).filter_by(submission_id=submission_id).order_by(models.GradingResult.question_id).all()
    assert results[0].recognized_answer == "第一行\n第二行"
    assert results[0].confidence == 0.9
    assert results[1].recognized_answer == "Q2答案"
    assert results[1].needs_review is True


def test_recognize_submission_falls_back_to_legacy_ocr(tmp_path: Path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(engine)
    db: Session = TestingSession()
    _, submission_id = _setup_submission(db, _blank_page(tmp_path, "scan_fallback.png"))

    class DummyLineSource:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class DummyLayoutSource:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class DummyDetector:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class EmptyStructuredProcessor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, *args, **kwargs):
            return {"question_bboxes": [{"question_id": "Q1", "question_no": 1}], "elements": []}

    def override_get_db():
        try:
            yield db
        finally:
            pass

    monkeypatch.setattr(submissions_router, "PaddleOCRLineSource", DummyLineSource)
    monkeypatch.setattr(submissions_router, "DocLayoutYoloBlockSource", DummyLayoutSource)
    monkeypatch.setattr(submissions_router, "HybridPartitionDetector", DummyDetector)
    monkeypatch.setattr(submissions_router, "UnifiedScienceOCRProcessor", EmptyStructuredProcessor)
    monkeypatch.setattr(submissions_router, "build_ocr_adapter", lambda settings: LegacyOCRAdapter())
    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    response = client.post(f"/submissions/{submission_id}/recognize")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    results = db.query(models.GradingResult).filter_by(submission_id=submission_id).order_by(models.GradingResult.question_id).all()
    assert results[0].recognized_answer == "legacy answer"
    assert results[1].recognized_answer == "legacy answer"
