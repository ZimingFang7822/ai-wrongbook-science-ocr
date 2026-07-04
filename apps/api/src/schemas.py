from pydantic import BaseModel, Field


class AssignmentCreate(BaseModel):
    title: str
    subject: str
    grade_level: str
    class_name: str


class QuestionCreate(BaseModel):
    question_no: int
    question_type: str
    prompt_text: str
    standard_answer: str
    knowledge_point: str
    difficulty: str = "medium"
    max_score: float = 1


class Region(BaseModel):
    x: int
    y: int
    w: int
    h: int


class QuestionRegion(Region):
    question_no: int


class TemplateCreate(BaseModel):
    page_width: int
    page_height: int
    student_id_region: Region
    question_regions: list[QuestionRegion] = Field(default_factory=list)


class AutoPartitionRequest(BaseModel):
    scan_path: str
    save: bool = False


class TeacherOverride(BaseModel):
    is_correct: bool
    score: float
    comment: str = ""


class TeacherOverrideRequest(BaseModel):
    teacher_override: TeacherOverride


class StructuredOCRRequest(BaseModel):
    scan_path: str
    question_nos: list[int] = Field(default_factory=list)
    subject_hint: str = "unknown"
    save_artifacts: bool = True
    output_dir: str | None = None
