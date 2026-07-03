from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.session import Base


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(120))
    class_name: Mapped[str] = mapped_column(String(120), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    submissions = relationship("Submission", back_populates="student")


class Assignment(Base):
    __tablename__ = "assignments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    subject: Mapped[str] = mapped_column(String(60))
    grade_level: Mapped[str] = mapped_column(String(60))
    class_name: Mapped[str] = mapped_column(String(120), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    questions = relationship("Question", back_populates="assignment", cascade="all, delete-orphan")
    template = relationship("PageTemplate", back_populates="assignment", uselist=False, cascade="all, delete-orphan")
    submissions = relationship("Submission", back_populates="assignment", cascade="all, delete-orphan")


class Question(Base):
    __tablename__ = "questions"
    __table_args__ = (UniqueConstraint("assignment_id", "question_no", name="uq_assignment_question_no"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"), index=True)
    question_no: Mapped[int] = mapped_column(Integer)
    question_type: Mapped[str] = mapped_column(String(40))
    prompt_text: Mapped[str] = mapped_column(Text)
    standard_answer: Mapped[str] = mapped_column(Text)
    knowledge_point: Mapped[str] = mapped_column(String(160))
    difficulty: Mapped[str] = mapped_column(String(40))
    max_score: Mapped[float] = mapped_column(Float, default=1.0)

    assignment = relationship("Assignment", back_populates="questions")
    grading_results = relationship("GradingResult", back_populates="question")


class PageTemplate(Base):
    __tablename__ = "page_templates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"), unique=True, index=True)
    page_width: Mapped[int] = mapped_column(Integer)
    page_height: Mapped[int] = mapped_column(Integer)
    student_id_region: Mapped[dict] = mapped_column(JSON)
    question_regions: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    assignment = relationship("Assignment", back_populates="template")


class Submission(Base):
    __tablename__ = "submissions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"), index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"), index=True)
    scan_file_path: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(40), default="uploaded")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    assignment = relationship("Assignment", back_populates="submissions")
    student = relationship("Student", back_populates="submissions")
    grading_results = relationship("GradingResult", back_populates="submission", cascade="all, delete-orphan")


class GradingResult(Base):
    __tablename__ = "grading_results"
    __table_args__ = (UniqueConstraint("submission_id", "question_id", name="uq_submission_question"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("submissions.id"), index=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id"), index=True)
    recognized_answer: Mapped[str] = mapped_column(Text, default="")
    is_correct: Mapped[bool] = mapped_column(Boolean, default=False)
    score: Mapped[float] = mapped_column(Float, default=0)
    confidence: Mapped[float] = mapped_column(Float, default=1)
    grading_reason: Mapped[str] = mapped_column(Text, default="")
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    teacher_override: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    answer_crop_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    submission = relationship("Submission", back_populates="grading_results")
    question = relationship("Question", back_populates="grading_results")
    wrongbook_item = relationship("WrongbookItem", back_populates="grading_result", uselist=False)


class WrongbookItem(Base):
    __tablename__ = "wrongbook_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"), index=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"), index=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id"), index=True)
    grading_result_id: Mapped[int] = mapped_column(ForeignKey("grading_results.id"), unique=True, index=True)
    question_crop_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    answer_crop_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    standard_answer: Mapped[str] = mapped_column(Text)
    recognized_answer: Mapped[str] = mapped_column(Text)
    knowledge_point: Mapped[str] = mapped_column(String(160))
    error_type: Mapped[str] = mapped_column(String(80), default="answer_mismatch")
    explanation: Mapped[str] = mapped_column(Text, default="Review the standard method and redo the problem carefully.")
    practice_question: Mapped[str] = mapped_column(Text, default="Try a similar problem with the same knowledge point.")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    grading_result = relationship("GradingResult", back_populates="wrongbook_item")
