from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db import models
from src.db.session import get_db
from src.services.pdf.wrongbook_pdf import generate_wrongbook_pdf

router = APIRouter(tags=["wrongbooks"])


def wrongbook_items(student_id: int, assignment_id: int, db: Session) -> list[dict]:
    rows = db.query(models.WrongbookItem).filter_by(student_id=student_id, assignment_id=assignment_id).all()
    return [
        {
            "id": item.id,
            "question_no": item.grading_result.question.question_no,
            "prompt_text": item.grading_result.question.prompt_text,
            "knowledge_point": item.knowledge_point,
            "recognized_answer": item.recognized_answer,
            "standard_answer": item.standard_answer,
            "explanation": item.explanation,
            "practice_question": item.practice_question,
        }
        for item in rows
    ]


@router.get("/students/{student_id}/assignments/{assignment_id}/wrongbook")
def wrongbook_preview(student_id: int, assignment_id: int, db: Session = Depends(get_db)):
    student = db.get(models.Student, student_id)
    assignment = db.get(models.Assignment, assignment_id)
    if student is None or assignment is None:
        raise HTTPException(status_code=404, detail="student or assignment not found")
    return {
        "student": {"id": student.id, "student_code": student.student_code, "display_name": student.display_name},
        "assignment": {"id": assignment.id, "title": assignment.title},
        "items": wrongbook_items(student_id, assignment_id, db),
    }


@router.get("/students/{student_id}/assignments/{assignment_id}/wrongbook.pdf")
def download_wrongbook(student_id: int, assignment_id: int, db: Session = Depends(get_db)):
    student = db.get(models.Student, student_id)
    assignment = db.get(models.Assignment, assignment_id)
    if student is None or assignment is None:
        raise HTTPException(status_code=404, detail="student or assignment not found")
    items = wrongbook_items(student_id, assignment_id, db)
    output = get_settings().project_root / "data" / "demo" / "exports" / f"wrongbook_{student.student_code}_{assignment_id}.pdf"
    generate_wrongbook_pdf(output, {"student_code": student.student_code, "display_name": student.display_name}, {"title": assignment.title}, items)
    return FileResponse(Path(output), media_type="application/pdf", filename=Path(output).name)
