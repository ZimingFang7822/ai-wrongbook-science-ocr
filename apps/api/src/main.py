from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_settings
from src.db import models  # noqa: F401
from src.db.session import Base, engine
from src.routers import analytics, assignments, ocr, submissions, wrongbooks

Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI Wrongbook Demo API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(assignments.router)
app.include_router(submissions.router)
app.include_router(analytics.router)
app.include_router(wrongbooks.router)
app.include_router(ocr.router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/meta")
def meta():
    settings = get_settings()
    return {
        "ocr_mode": settings.ocr_mode,
        "math_ocr_mode": settings.math_ocr_mode,
        "ocr_formula_fallback_mode": settings.ocr_formula_fallback_mode,
        "ocr_subject_profile": settings.ocr_subject_profile,
        "ocr_preprocess_mode": settings.ocr_preprocess_mode,
        "ocr_device": settings.ocr_device,
        "ocr_enable_hpi": settings.ocr_enable_hpi,
        "ocr_vl_engine": settings.ocr_vl_engine,
        "ocr_vl_model_name": settings.ocr_vl_model_name,
        "ocr_model_root": str(settings.ocr_model_root) if settings.ocr_model_root else None,
        "formula_model_root": str(settings.formula_model_root) if settings.formula_model_root else None,
        "ocr_review_confidence": settings.ocr_review_confidence,
        "grading_mode": settings.grading_mode,
    }
