from pathlib import Path

from fastapi import APIRouter, HTTPException

from src.config import get_settings
from src.schemas import StructuredOCRRequest
from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource
from src.services.document_processing.unified_ocr import UnifiedScienceOCRProcessor
from src.services.ocr.factory import build_ocr_adapter

router = APIRouter(prefix="/ocr", tags=["ocr"])


@router.post("/structured")
def structured_ocr(payload: StructuredOCRRequest):
    scan_path = _resolve_scan_path(payload.scan_path)
    if not scan_path.exists():
        raise HTTPException(status_code=404, detail=f"scan file not found: {scan_path}")

    settings = get_settings()
    line_source = PaddleOCRLineSource(
        cache_dir=settings.ocr_model_root or settings.project_root / "data" / "models" / "ocr" / "paddle",
        device=settings.ocr_device,
        enable_hpi=settings.ocr_enable_hpi,
    )
    detector = HybridPartitionDetector(
        ocr_source=line_source,
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=settings.layout_model_root or settings.project_root / "data" / "models" / "layout" / "doclayout_yolo",
            repo_dir=settings.layout_repo_root or settings.project_root / "DocLayout-YOLO-main",
        ),
    )
    try:
        ocr_adapter = build_ocr_adapter(settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    processor = UnifiedScienceOCRProcessor(
        partition_detector=detector,
        line_source=line_source,
        ocr_adapter=ocr_adapter,
        review_confidence=settings.ocr_review_confidence,
        project_root=settings.project_root,
    )
    try:
        return processor.run(
            scan_path=scan_path,
            expected_question_nos=payload.question_nos or None,
            subject_hint=payload.subject_hint,
            save_artifacts=payload.save_artifacts,
            output_dir=payload.output_dir,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _resolve_scan_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return get_settings().project_root / path
