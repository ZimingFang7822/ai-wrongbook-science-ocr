from pathlib import Path

from pypdf import PdfReader

from src.services.pdf.wrongbook_pdf import generate_wrongbook_pdf


def test_generate_wrongbook_pdf(tmp_path: Path):
    output = tmp_path / "wrongbook.pdf"
    generate_wrongbook_pdf(
        output,
        student={"student_code": "S001", "display_name": "Student_001"},
        assignment={"title": "Demo Math Worksheet 01"},
        items=[
            {
                "question_no": 3,
                "prompt_text": "1/2 + 1/4 = ?",
                "knowledge_point": "fraction addition",
                "recognized_answer": "2/6",
                "standard_answer": "3/4",
                "explanation": "Use a common denominator.",
                "practice_question": "1/3 + 1/6 = ?",
            }
        ],
    )

    assert output.exists()
    assert output.stat().st_size > 0
    reader = PdfReader(str(output))
    assert len(reader.pages) >= 1
    text = "".join(page.extract_text() or "" for page in reader.pages)
    assert "S001" in text
    assert "Demo Math Worksheet 01" in text
