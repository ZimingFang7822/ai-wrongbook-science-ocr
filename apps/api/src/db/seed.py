from sqlalchemy.orm import Session

from src.db import models


def create_demo_students(db: Session, class_name: str = "Class 1", count: int = 20) -> list[models.Student]:
    students = []
    for idx in range(1, count + 1):
        code = f"S{idx:03d}"
        student = db.query(models.Student).filter_by(student_code=code).one_or_none()
        if student is None:
            student = models.Student(student_code=code, display_name=f"Student_{idx:03d}", class_name=class_name)
            db.add(student)
        students.append(student)
    db.flush()
    return students
