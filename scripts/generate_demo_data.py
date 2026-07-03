import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from src.db import models  # noqa: E402
from src.db.seed import create_demo_students  # noqa: E402
from src.db.session import Base, SessionLocal, engine  # noqa: E402
from src.services.grading.rules import grade_answer  # noqa: E402

PAGE_WIDTH = 1240
PAGE_HEIGHT = 1754
CLASS_NAME = "Class 1"

QUESTIONS = [
    (1, "multiple_choice", "1. 3/4 + 1/4 = ?  A. 1/2  B. 1  C. 2", "B", "fraction addition"),
    (2, "fill_blank", "2. 0.6 = ____ / 10", "6", "decimal conversion"),
    (3, "math_final_answer", "3. 12 x 8 = ____", "96", "multiplication"),
    (4, "multiple_choice", "4. Which angle is acute? A. 120  B. 90  C. 45", "C", "geometry angles"),
    (5, "fill_blank", "5. 5 + x = 12, x = ____", "7", "simple equation"),
    (6, "math_final_answer", "6. 2.5 + 3.75 = ____", "6.25", "decimal addition"),
    (7, "multiple_choice", "7. 15% equals A. 0.15  B. 1.5  C. 15", "A", "percent conversion"),
    (8, "fill_blank", "8. Area of 6 by 4 rectangle = ____", "24", "area"),
    (9, "short_answer", "9. Explain why 2/4 equals 1/2.", "same value after simplifying by 2", "equivalent fractions"),
    (10, "math_final_answer", "10. 100 - 37 = ____", "63", "subtraction"),
]

WRONG_OPTIONS = {
    1: "A",
    2: "5",
    3: "86",
    4: "B",
    5: "6",
    6: "6.15",
    7: "B",
    8: "20",
    9: "because they look similar",
    10: "73",
}


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def question_regions() -> list[dict]:
    regions = []
    y = 260
    for number in range(1, 11):
        regions.append({"question_no": number, "x": 80, "y": y, "w": 1080, "h": 120})
        y += 135
    return regions


def answer_for(student_index: int, question_no: int, standard: str) -> str:
    if (student_index + question_no) % 4 == 0 or (question_no in {6, 9} and student_index % 3 == 0):
        return WRONG_OPTIONS[question_no]
    return standard


def draw_scan(student: models.Student, student_index: int, assignment: models.Assignment, scan_path: Path) -> dict[str, str]:
    image = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), "#fbfbf7")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, PAGE_WIDTH - 1, PAGE_HEIGHT - 1), outline="#dddddd", width=4)
    draw.text((80, 78), f"Student ID: {student.student_code}   Name: {student.display_name}", fill="#111111", font=font(34))
    draw.text((80, 150), assignment.title, fill="#333333", font=font(42))
    answers = {}
    for q_no, q_type, prompt, standard, kp in QUESTIONS:
        region = question_regions()[q_no - 1]
        y = region["y"]
        draw.rounded_rectangle((region["x"], y, region["x"] + region["w"], y + region["h"]), radius=10, outline="#d2d6dc", width=2)
        draw.text((region["x"] + 20, y + 16), prompt, fill="#222222", font=font(25))
        answer = answer_for(student_index, q_no, standard)
        answers[str(q_no)] = answer
        draw.text((region["x"] + 720, y + 65), f"Ans: {answer}", fill="#1f4f99", font=font(30))
    scan_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(scan_path)
    scan_path.with_suffix(scan_path.suffix + ".json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return answers


def ensure_wrongbook_item(db, submission, result):
    if result.is_correct:
        return
    item = models.WrongbookItem(
        student_id=submission.student_id,
        assignment_id=submission.assignment_id,
        question_id=result.question_id,
        grading_result_id=result.id,
        question_crop_path=result.answer_crop_path,
        answer_crop_path=result.answer_crop_path,
        standard_answer=result.question.standard_answer,
        recognized_answer=result.recognized_answer,
        knowledge_point=result.question.knowledge_point,
        error_type="answer_mismatch",
        explanation=f"Review {result.question.knowledge_point} and compare your answer with the standard answer.",
        practice_question=f"Create and solve one more problem about {result.question.knowledge_point}.",
    )
    db.add(item)


def main() -> None:
    random.seed(7)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    data_root = ROOT / "data" / "demo"
    for folder in [data_root / "scans", data_root / "generated", data_root / "exports", data_root / "templates"]:
        folder.mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    try:
        students = create_demo_students(db, CLASS_NAME, 20)
        assignment = models.Assignment(title="Demo Math Worksheet 01", subject="math", grade_level="grade_6", class_name=CLASS_NAME)
        db.add(assignment)
        db.flush()
        question_models = []
        for q_no, q_type, prompt, standard, kp in QUESTIONS:
            question = models.Question(
                assignment_id=assignment.id,
                question_no=q_no,
                question_type=q_type,
                prompt_text=prompt,
                standard_answer=standard,
                knowledge_point=kp,
                difficulty="medium",
                max_score=1,
            )
            db.add(question)
            question_models.append(question)
        db.flush()
        template = models.PageTemplate(
            assignment_id=assignment.id,
            page_width=PAGE_WIDTH,
            page_height=PAGE_HEIGHT,
            student_id_region={"x": 70, "y": 70, "w": 680, "h": 90},
            question_regions=question_regions(),
        )
        db.add(template)
        (data_root / "templates" / "demo_math_template.json").write_text(
            json.dumps({"page_width": PAGE_WIDTH, "page_height": PAGE_HEIGHT, "student_id_region": template.student_id_region, "question_regions": template.question_regions}, indent=2),
            encoding="utf-8",
        )
        db.flush()
        for idx, student in enumerate(students, 1):
            scan_path = data_root / "scans" / f"{student.student_code}_demo_math.png"
            answers = draw_scan(student, idx, assignment, scan_path)
            submission = models.Submission(assignment_id=assignment.id, student_id=student.id, scan_file_path=str(scan_path), status="graded")
            db.add(submission)
            db.flush()
            for question in question_models:
                recognized = answers[str(question.question_no)]
                grade = grade_answer(recognized, question.standard_answer, question.question_type, question.max_score)
                crop_path = data_root / "generated" / "crops" / f"submission_{submission.id}" / f"q{question.question_no}.png"
                result = models.GradingResult(
                    submission_id=submission.id,
                    question_id=question.id,
                    recognized_answer=recognized,
                    is_correct=grade.is_correct,
                    score=grade.score,
                    confidence=grade.confidence,
                    grading_reason=grade.reason,
                    needs_review=grade.needs_review,
                    answer_crop_path=str(crop_path),
                )
                db.add(result)
                db.flush()
                ensure_wrongbook_item(db, submission, result)
        db.commit()
        print(f"Generated {len(students)} students, assignment_id={assignment.id}, scans={len(students)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
