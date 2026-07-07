from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    _PROJECT_ROOT = Path(__file__).resolve().parents[3]

    database_url: str = "sqlite:///./wrongbook.db"
    ocr_mode: str = "mock"
    math_ocr_mode: str = "texteller"
    ocr_formula_fallback_mode: str = "hmer"
    ocr_subject_profile: str = "auto"
    ocr_preprocess_mode: str = "auto"
    ocr_device: str | None = None
    ocr_enable_hpi: bool | None = None
    ocr_vl_engine: str | None = None
    ocr_vl_model_name: str | None = None
    ocr_model_root: Path | None = None
    formula_model_root: Path | None = None
    layout_model_root: Path | None = None
    layout_repo_root: Path | None = None
    ocr_review_confidence: float = 0.75
    grading_mode: str = "mock"
    project_root: Path = _PROJECT_ROOT

    model_config = SettingsConfigDict(env_file=str(_PROJECT_ROOT / ".env"), extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
