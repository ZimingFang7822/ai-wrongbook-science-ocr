from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.db import models
from src.db.session import get_db
from src.services.analytics.class_analytics import build_class_analytics

router = APIRouter(tags=["analytics"])


@router.get("/assignments/{assignment_id}/analytics")
def assignment_analytics(assignment_id: int, db: Session = Depends(get_db)):
    assignment = db.get(models.Assignment, assignment_id)
    if assignment is None:
        raise HTTPException(status_code=404, detail="assignment not found")
    students = db.query(models.Student).filter_by(class_name=assignment.class_name).all()
    questions = [
        {"id": q.id, "question_no": q.question_no, "knowledge_point": q.knowledge_point, "max_score": q.max_score}
        for q in assignment.questions
    ]
    results = []
    for submission in assignment.submissions:
        for result in submission.grading_results:
            results.append({
                "student_id": submission.student_id,
                "question_id": result.question_id,
                "is_correct": result.is_correct,
                "score": result.score,
            })
    return build_class_analytics(assignment.id, assignment.class_name, [{"id": s.id} for s in students], questions, results)
