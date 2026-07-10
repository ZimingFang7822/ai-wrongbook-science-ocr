import os
from pathlib import Path

from src.services.ocr.base import OCRAdapter, OCRResult, OCRToken
from src.services.ocr.paddle_runtime import build_paddle_runtime_kwargs
from src.services.ocr.science_postprocess import infer_subject, normalize_science_text


class PaddleOCRAdapter(OCRAdapter):
    mode = "paddleocr"

    def __init__(
        self,
        language: str = "ch",
        cache_dir: str | Path | None = None,
        device: str | None = None,
        enable_hpi: bool | None = None,
    ) -> None:
        self.language = language
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.device = device
        self.enable_hpi = enable_hpi
        self._ocr = None

    def _load(self):
        if self._ocr is not None:
            return self._ocr
        self._prepare_cache_dir()
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed. Install the local OCR extra or run "
                "`pip install paddleocr`, then set OCR_MODE=local."
            ) from exc

        try:
            kwargs = build_paddle_runtime_kwargs(self.device, self.enable_hpi)
            self._ocr = PaddleOCR(
                lang=self.language,
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                **kwargs,
            )
        except TypeError:
            self._ocr = PaddleOCR(lang=self.language)
        return self._ocr

    def _prepare_cache_dir(self) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.cache_dir / "paddlex")
        os.environ["HOME"] = str(self.cache_dir)
        os.environ["USERPROFILE"] = str(self.cache_dir)

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        ocr = self._load()
        output = ocr.predict(str(path))
        text_scores = _extract_text_scores(output)
        if not text_scores:
            return OCRResult(text="", confidence=0, engine=self.mode)
        text = " ".join(item[0] for item in text_scores if item[0]).strip()
        confidence = sum(item[1] for item in text_scores) / len(text_scores)
        context = context or {}
        subject_hint = str(context.get("subject_hint") or context.get("subject_type") or "auto")
        normalization = normalize_science_text(text, subject_hint=subject_hint)
        tokens = [
            OCRToken(
                text=item[0],
                kind="raw_text",
                normalized=item[0],
                confidence=round(float(item[1]), 4),
            )
            for item in text_scores
            if item[0]
        ]
        return OCRResult(
            text=text,
            confidence=round(float(confidence), 4),
            normalized_text=normalization.text,
            engine=self.mode,
            tokens=tokens if tokens else normalization.tokens,
            alternatives=normalization.alternatives,
            risk_flags=normalization.risk_flags,
            subject_hints=[infer_subject(text, subject_hint)],
            metadata={
                "backend": self.mode,
                "segment_count": len(text_scores),
                "device": self.device or "auto",
            },
        )


def _extract_text_scores(output) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []

    def visit(value) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            texts = value.get("rec_texts")
            scores = value.get("rec_scores")
            if isinstance(texts, list):
                for idx, text in enumerate(texts):
                    score = scores[idx] if isinstance(scores, list) and idx < len(scores) else 1
                    items.append((str(text), _score(score)))
                return
            if "text" in value:
                items.append((str(value["text"]), _score(value.get("score", value.get("confidence", 1)))))
                return
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple)):
            if len(value) >= 2 and isinstance(value[1], (list, tuple)) and len(value[1]) >= 2:
                text, score = value[1][0], value[1][1]
                if isinstance(text, str):
                    items.append((text, _score(score)))
                    return
            for child in value:
                visit(child)

    visit(output)
    return items


def _score(value) -> float:
    try:
        return max(0, min(1, float(value)))
    except (TypeError, ValueError):
        return 1
