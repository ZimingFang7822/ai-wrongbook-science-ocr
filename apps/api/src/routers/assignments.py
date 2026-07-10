from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db import models
from src.db.session import get_db
from src.schemas import AssignmentCreate, AutoPartitionRequest, QuestionCreate, TemplateCreate
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource
from src.services.document_processing.template_mapper import TemplateMapper, TemplateValidationError

router = APIRouter(prefix="/assignments", tags=["assignments"])


def assignment_payload(assignment: models.Assignment) -> dict:
    return {
        "id": assignment.id,
        "title": assignment.title,
        "subject": assignment.subject,
        "grade_level": assignment.grade_level,
        "class_name": assignment.class_name,
        "created_at": assignment.created_at.isoformat(),
        "question_count": len(assignment.questions),
        "submission_count": len(assignment.submissions),
    }


@router.get("")
def list_assignments(db: Session = Depends(get_db)):
    assignments = db.query(models.Assignment).order_by(models.Assignment.id.desc()).all()
    return [assignment_payload(item) for item in assignments]


@router.post("")
def create_assignment(payload: AssignmentCreate, db: Session = Depends(get_db)):
    assignment = models.Assignment(**payload.model_dump())
    db.add(assignment)
    db.commit()
    db.refresh(assignment)
    return assignment_payload(assignment)


@router.get("/{assignment_id}")
def get_assignment(assignment_id: int, db: Session = Depends(get_db)):
    assignment = db.get(models.Assignment, assignment_id)
    if assignment is None:
        raise HTTPException(status_code=404, detail="assignment not found")
    data = assignment_payload(assignment)
    data["questions"] = [
        {
            "id": q.id,
            "question_no": q.question_no,
            "question_type": q.question_type,
            "prompt_text": q.prompt_text,
            "standard_answer": q.standard_answer,
            "knowledge_point": q.knowledge_point,
            "difficulty": q.difficulty,
            "max_score": q.max_score,
        }
        for q in sorted(assignment.questions, key=lambda item: item.question_no)
    ]
    data["template"] = None if assignment.template is None else {
        "page_width": assignment.template.page_width,
        "page_height": assignment.template.page_height,
        "student_id_region": assignment.template.student_id_region,
        "question_regions": assignment.template.question_regions,
    }
    return data


@router.post("/{assignment_id}/questions")
def add_questions(assignment_id: int, payload: list[QuestionCreate], db: Session = Depends(get_db)):
    assignment = db.get(models.Assignment, assignment_id)
    if assignment is None:
        raise HTTPException(status_code=404, detail="assignment not found")
    seen = set()
    objective_types = {"multiple_choice", "fill_blank", "math_final_answer"}
    for item in payload:
        if item.question_no in seen:
            raise HTTPException(status_code=400, detail="duplicate question number in request")
        seen.add(item.question_no)
        if item.question_type in objective_types and not item.standard_answer.strip():
            raise HTTPException(status_code=400, detail="standard answer is required")
        db.add(models.Question(assignment_id=assignment_id, **item.model_dump()))
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail="duplicate question number") from exc
    return {"created": len(payload)}


@router.post("/{assignment_id}/template")
def save_template(assignment_id: int, payload: TemplateCreate, db: Session = Depends(get_db)):
    assignment = db.get(models.Assignment, assignment_id)
    if assignment is None:
        raise HTTPException(status_code=404, detail="assignment not found")
    student_region = payload.student_id_region.model_dump()
    question_regions = [item.model_dump() for item in payload.question_regions]
    mapper = TemplateMapper(payload.page_width, payload.page_height, student_region, question_regions)
    try:
        mapper.validate()
    except TemplateValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    template = assignment.template or models.PageTemplate(assignment_id=assignment_id)
    template.page_width = payload.page_width
    template.page_height = payload.page_height
    template.student_id_region = student_region
    template.question_regions = question_regions
    db.add(template)
    db.commit()
    return {"status": "saved", "question_region_count": len(question_regions)}


@router.post("/{assignment_id}/template/auto-partition")
def auto_partition_template(assignment_id: int, payload: AutoPartitionRequest, db: Session = Depends(get_db)):
    assignment = db.get(models.Assignment, assignment_id)
    if assignment is None:
        raise HTTPException(status_code=404, detail="assignment not found")
    question_numbers = [question.question_no for question in sorted(assignment.questions, key=lambda item: item.question_no)]
    if not question_numbers:
        raise HTTPException(status_code=400, detail="assignment has no questions")

    scan_path = _resolve_scan_path(payload.scan_path)
    settings = get_settings()
    cache_dir = settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle"
    layout_cache_dir = settings.layout_model_root or settings.project_root / "data" / "models" / "layout" / "doclayout_yolo"
    layout_repo_dir = settings.layout_repo_root or settings.project_root / "DocLayout-YOLO-main"
    detector = HybridPartitionDetector(
        ocr_source=PaddleOCRLineSource(
            cache_dir=cache_dir,
            device=settings.ocr_device,
            enable_hpi=settings.ocr_enable_hpi,
        ),
        layout_source=DocLayoutYoloBlockSource(cache_dir=layout_cache_dir, repo_dir=layout_repo_dir),
    )
    try:
        result = detector.partition(scan_path, expected_question_nos=question_numbers)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"scan file not found: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    mapper = TemplateMapper(
        page_width=result.page_width,
        page_height=result.page_height,
        student_id_region=result.student_id_region,
        question_regions=result.question_regions,
    )
    try:
        mapper.validate()
    except TemplateValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    debug_dir = settings.project_root / "data" / "demo" / "generated" / "partitions" / f"assignment_{assignment_id}"
    artifacts = detector.save_debug_artifacts(scan_path, result, debug_dir)

    if payload.save:
        template = assignment.template or models.PageTemplate(assignment_id=assignment_id)
        template.page_width = result.page_width
        template.page_height = result.page_height
        template.student_id_region = result.student_id_region
        template.question_regions = result.question_regions
        db.add(template)
        db.commit()

    response = result.to_dict()
    response["status"] = "saved" if payload.save else "preview"
    response["scan_path"] = str(scan_path)
    response["artifacts"] = artifacts
    return response


def _resolve_scan_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return get_settings().project_root / path
