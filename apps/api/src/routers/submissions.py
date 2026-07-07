import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db import models
from src.db.session import get_db
from src.schemas import TeacherOverrideRequest
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource
from src.services.document_processing.image_preprocessor import preprocess_image
from src.services.document_processing.region_cropper import save_crop
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor
from src.services.grading.rules import grade_answer
from src.services.ocr.factory import FORMULA_QUESTION_TYPES, build_ocr_adapter

router = APIRouter(tags=["submissions"])


def _data_root() -> Path:
    return get_settings().project_root / "data" / "demo"


def _result_payload(result: models.GradingResult) -> dict:
    return {
        "id": result.id,
        "submission_id": result.submission_id,
        "question_id": result.question_id,
        "question_no": result.question.question_no,
        "recognized_answer": result.recognized_answer,
        "is_correct": result.is_correct,
        "score": result.score,
        "confidence": result.confidence,
        "grading_reason": result.grading_reason,
        "needs_review": result.needs_review,
        "teacher_override": result.teacher_override,
    }


@router.get("/assignments/{assignment_id}/submissions")
def list_submissions(assignment_id: int, db: Session = Depends(get_db)):
    submissions = db.query(models.Submission).filter_by(assignment_id=assignment_id).all()
    return [
        {
            "id": item.id,
            "student_id": item.student_id,
            "student_code": item.student.student_code,
            "student_name": item.student.display_name,
            "status": item.status,
            "scan_file_path": item.scan_file_path,
            "review_needed": any(result.needs_review for result in item.grading_results),
        }
        for item in submissions
    ]


@router.post("/assignments/{assignment_id}/submissions")
async def upload_submission(assignment_id: int, student_code: str, scan_file: UploadFile = File(...), db: Session = Depends(get_db)):
    assignment = db.get(models.Assignment, assignment_id)
    student = db.query(models.Student).filter_by(student_code=student_code).one_or_none()
    if assignment is None or student is None:
        raise HTTPException(status_code=404, detail="assignment or student not found")
    suffix = Path(scan_file.filename or "scan.png").suffix or ".png"
    output = _data_root() / "scans" / f"submission_{assignment_id}_{student.student_code}{suffix}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(await scan_file.read())
    submission = models.Submission(assignment_id=assignment_id, student_id=student.id, scan_file_path=str(output), status="uploaded")
    db.add(submission)
    db.commit()
    db.refresh(submission)
    return {"id": submission.id, "status": submission.status}


@router.get("/submissions/{submission_id}")
def get_submission(submission_id: int, db: Session = Depends(get_db)):
    submission = db.get(models.Submission, submission_id)
    if submission is None:
        raise HTTPException(status_code=404, detail="submission not found")
    return {
        "id": submission.id,
        "status": submission.status,
        "student": {"id": submission.student.id, "student_code": submission.student.student_code, "display_name": submission.student.display_name},
        "assignment_id": submission.assignment_id,
        "results": [_result_payload(result) for result in sorted(submission.grading_results, key=lambda item: item.question.question_no)],
    }


def _expected_answers(scan_path: str) -> dict:
    sidecar = Path(scan_path).with_suffix(Path(scan_path).suffix + ".json")
    if sidecar.exists():
        return json.loads(sidecar.read_text())
    return {}


@router.post("/submissions/{submission_id}/recognize")
def recognize_submission(submission_id: int, db: Session = Depends(get_db)):
    submission = db.get(models.Submission, submission_id)
    if submission is None:
        raise HTTPException(status_code=404, detail="submission not found")
    settings = get_settings()
    expected = _expected_answers(submission.scan_file_path)
    try:
        ocr = build_ocr_adapter(settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    crop_dir = _data_root() / "generated" / "crops" / f"submission_{submission.id}"
    preprocess_dir = _data_root() / "generated" / "preprocessed" / f"submission_{submission.id}"
    structured_output_dir = _data_root() / "generated" / "structured_ocr" / f"submission_{submission.id}"
    structured_answers = _recognize_structured_answers(submission, settings, ocr, structured_output_dir)
    template = submission.assignment.template
    for question in submission.assignment.questions:
        region = None
        if template is not None:
            region = next((item for item in template.question_regions if int(item["question_no"]) == question.question_no), None)
        crop_path = None
        if region is not None:
            crop_path = crop_dir / f"q{question.question_no}.png"
            save_crop(submission.scan_file_path, region, crop_path)

        result = db.query(models.GradingResult).filter_by(submission_id=submission.id, question_id=question.id).one_or_none()
        if result is None:
            result = models.GradingResult(submission_id=submission.id, question_id=question.id)
        structured_answer = structured_answers.get(question.question_no)
        if structured_answer is not None and structured_answer["text"].strip():
            result.recognized_answer = structured_answer["text"]
            result.confidence = structured_answer["confidence"]
            result.needs_review = structured_answer["needs_review"]
        else:
            if region is None or crop_path is None:
                continue
            ocr_result = _recognize_legacy_question(
                submission=submission,
                question=question,
                settings=settings,
                ocr=ocr,
                expected=expected,
                crop_path=crop_path,
                preprocess_dir=preprocess_dir,
            )
            result.recognized_answer = ocr_result.text
            result.confidence = ocr_result.confidence
            result.needs_review = ocr_result.confidence < settings.ocr_review_confidence
        result.answer_crop_path = str(crop_path) if crop_path is not None else None
        db.add(result)
    submission.status = "recognized"
    db.commit()
    return {"status": "recognized", "ocr_mode": ocr.mode, "ocr_pipeline": "structured_preferred"}


def _recognize_structured_answers(
    submission: models.Submission,
    settings,
    ocr,
    output_dir: Path,
) -> dict[int, dict]:
    question_numbers = [question.question_no for question in sorted(submission.assignment.questions, key=lambda item: item.question_no)]
    if not question_numbers:
        return {}
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle",
        device=settings.ocr_device,
        enable_hpi=settings.ocr_enable_hpi,
    )
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or settings.project_root / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or settings.project_root / "DocLayout-YOLO-main",
        ),
    )
    processor = UnifiedScienceOCRProcessor(
        partition_detector=detector,
        line_source=line_source,
        ocr_adapter=ocr,
        review_confidence=settings.ocr_review_confidence,
        project_root=settings.project_root,
    )
    payload = processor.run(
        scan_path=submission.scan_file_path,
        expected_question_nos=question_numbers,
        subject_hint=submission.assignment.subject,
        save_artifacts=True,
        output_dir=output_dir,
    )
    grouped: dict[int, dict] = {}
    for question in payload.get("question_bboxes", []):
        question_no = int(question["question_no"])
        question_id = question["question_id"]
        items = [
            element
            for element in payload.get("elements", [])
            if element.get("parent_question_id") == question_id and element.get("type") == "answer"
        ]
        items.sort(key=lambda item: (int(item.get("reading_order", 0)), item["bbox"][1], item["bbox"][0]))
        if not items:
            continue
        confidences = [float(item.get("confidence", 0.0)) for item in items]
        grouped[question_no] = {
            "text": "\n".join(item.get("ocr_text", "").strip() for item in items if item.get("ocr_text", "").strip()),
            "confidence": round(sum(confidences) / max(1, len(confidences)), 4),
            "needs_review": any(bool(item.get("need_human_check")) for item in items),
        }
    return grouped


def _recognize_legacy_question(
    submission: models.Submission,
    question: models.Question,
    settings,
    ocr,
    expected: dict,
    crop_path: Path,
    preprocess_dir: Path,
):
    question_type = question.question_type.lower()
    preprocess_profile = "formula" if question_type in FORMULA_QUESTION_TYPES else "text"
    ocr_input = preprocess_image(
        crop_path,
        preprocess_dir / f"q{question.question_no}.png",
        mode=settings.ocr_preprocess_mode,
        profile=preprocess_profile,
    ).path
    context = {
        "question_no": question.question_no,
        "question_type": question.question_type,
        "knowledge_point": question.knowledge_point,
        "expected_text": expected.get(str(question.question_no), ""),
    }
    try:
        return ocr.recognize(ocr_input, context)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _upsert_wrongbook(db: Session, submission: models.Submission, result: models.GradingResult) -> None:
    existing = db.query(models.WrongbookItem).filter_by(grading_result_id=result.id).one_or_none()
    final_correct = bool(result.teacher_override.get("is_correct")) if result.teacher_override else result.is_correct
    if final_correct:
        if existing:
            db.delete(existing)
        return
    item = existing or models.WrongbookItem(
        student_id=submission.student_id,
        assignment_id=submission.assignment_id,
        question_id=result.question_id,
        grading_result_id=result.id,
    )
    item.question_crop_path = result.answer_crop_path
    item.answer_crop_path = result.answer_crop_path
    item.standard_answer = result.question.standard_answer
    item.recognized_answer = result.recognized_answer
    item.knowledge_point = result.question.knowledge_point
    item.error_type = "answer_mismatch"
    item.explanation = f"Review {result.question.knowledge_point} and compare with the standard answer."
    item.practice_question = f"Try a similar problem for {result.question.knowledge_point}."
    db.add(item)


@router.post("/submissions/{submission_id}/grade")
def grade_submission(submission_id: int, db: Session = Depends(get_db)):
    submission = db.get(models.Submission, submission_id)
    if submission is None:
        raise HTTPException(status_code=404, detail="submission not found")
    settings = get_settings()
    for result in submission.grading_results:
        grade = grade_answer(result.recognized_answer, result.question.standard_answer, result.question.question_type, result.question.max_score)
        result.is_correct = grade.is_correct
        result.score = grade.score
        result.confidence = min(result.confidence, grade.confidence)
        result.grading_reason = grade.reason
        result.needs_review = grade.needs_review or result.confidence < settings.ocr_review_confidence
        db.add(result)
        _upsert_wrongbook(db, submission, result)
    submission.status = "graded"
    db.commit()
    return {"status": "graded", "grading_mode": get_settings().grading_mode}


@router.patch("/grading-results/{grading_result_id}")
def update_grading_result(grading_result_id: int, payload: TeacherOverrideRequest, db: Session = Depends(get_db)):
    result = db.get(models.GradingResult, grading_result_id)
    if result is None:
        raise HTTPException(status_code=404, detail="grading result not found")
    override = payload.teacher_override.model_dump()
    result.teacher_override = override
    result.is_correct = override["is_correct"]
    result.score = override["score"]
    result.grading_reason = override.get("comment", "teacher override")
    result.needs_review = False
    result.submission.status = "reviewed"
    _upsert_wrongbook(db, result.submission, result)
    db.commit()
    db.refresh(result)
    return _result_payload(result)
