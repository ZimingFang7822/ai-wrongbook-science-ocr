from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _paragraph(text: str, style):
    escaped = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(escaped, style)


def generate_wrongbook_pdf(output_path: str | Path, student: dict, assignment: dict, items: list[dict]) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, title="AI Wrongbook")
    styles = getSampleStyleSheet()
    student_name = student.get("display_name", "")
    student_code = student.get("student_code", "")
    assignment_title = assignment.get("title", "")
    story = [
        _paragraph("AI Wrongbook - Personalized Redo Sheet", styles["Title"]),
        _paragraph(f"Student: {student_name} ({student_code})", styles["Normal"]),
        _paragraph(f"Assignment: {assignment_title}", styles["Normal"]),
        Spacer(1, 16),
    ]
    if not items:
        story.append(_paragraph("No wrong questions. Great work.", styles["Normal"]))
    for idx, item in enumerate(items, 1):
        question_no = item.get("question_no")
        prompt_text = item.get("prompt_text", "")
        knowledge_point = item.get("knowledge_point")
        recognized_answer = item.get("recognized_answer")
        standard_answer = item.get("standard_answer")
        explanation = item.get("explanation")
        practice_question = item.get("practice_question")
        story.extend([
            _paragraph(f"{idx}. Q{question_no}: {prompt_text}", styles["Heading2"]),
            _paragraph(f"Knowledge Point: {knowledge_point}", styles["Normal"]),
            _paragraph(f"Student Answer: {recognized_answer}", styles["Normal"]),
            _paragraph(f"Standard Answer: {standard_answer}", styles["Normal"]),
            _paragraph(f"Explanation: {explanation}", styles["Normal"]),
            _paragraph(f"Similar Practice: {practice_question}", styles["Normal"]),
            Spacer(1, 12),
        ])
    doc.build(story)
    return str(output)
