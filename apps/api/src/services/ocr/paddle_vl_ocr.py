import os
import re
from pathlib import Path

from src.services.ocr.base import OCRAdapter, OCRResult, OCRToken
from src.services.ocr.paddle_runtime import build_paddle_runtime_kwargs
from src.services.ocr.science_postprocess import infer_subject, normalize_science_text


class PaddleOCRVLAdapter(OCRAdapter):
    mode = "paddleocr_vl"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        device: str | None = None,
        enable_hpi: bool | None = None,
        engine: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.device = device
        self.enable_hpi = enable_hpi
        self.engine = engine
        self.model_name = model_name
        self._ocr = None

    def _load(self):
        if self._ocr is not None:
            return self._ocr
        self._prepare_cache_dir()
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR-VL is not installed. Upgrade paddleocr and install the local OCR extra "
                "before setting OCR_MODE=vl."
            ) from exc

        kwargs = build_paddle_runtime_kwargs(self.device, self.enable_hpi)
        if self.engine:
            kwargs["engine"] = self.engine
        if self.model_name:
            kwargs["model_name"] = self.model_name
        try:
            self._ocr = PaddleOCRVL(**kwargs)
        except TypeError:
            fallback_kwargs = {key: value for key, value in kwargs.items() if key in {"device", "engine"}}
            self._ocr = PaddleOCRVL(**fallback_kwargs)
        return self._ocr

    def _prepare_cache_dir(self) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.cache_dir / "paddlex")
        os.environ["PADDLE_HOME"] = str(self.cache_dir / "paddle")
        os.environ["HOME"] = str(self.cache_dir)
        os.environ["USERPROFILE"] = str(self.cache_dir)

    def predict_page_layout(self, image_path: str | Path) -> dict:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        output = list(self._load().predict(str(path)))
        if not output:
            return {}
        first = output[0]
        raw = getattr(first, "json", None)
        return raw if isinstance(raw, dict) else {}

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)

        output = list(self._load().predict(str(path)))
        texts = _extract_vl_texts(output)
        if not texts:
            return OCRResult(
                text="",
                confidence=0,
                engine=self.mode,
                risk_flags=["empty_result"],
                metadata={"backend": self.mode, "device": self.device or "auto"},
            )

        text = "\n".join(texts).strip()
        context = context or {}
        subject_hint = str(context.get("subject_hint") or context.get("subject_type") or "auto")
        normalization = normalize_science_text(text, subject_hint=subject_hint)
        confidence = _estimate_confidence(output)
        tokens = [
            OCRToken(text=item, kind="structured_text", normalized=item, confidence=confidence)
            for item in texts
            if item
        ]
        return OCRResult(
            text=text,
            confidence=confidence,
            normalized_text=normalization.text,
            engine=self.mode,
            tokens=tokens if tokens else normalization.tokens,
            alternatives=normalization.alternatives,
            risk_flags=normalization.risk_flags,
            subject_hints=[infer_subject(text, subject_hint)],
            metadata={
                "backend": self.mode,
                "device": self.device or "auto",
                "engine": self.engine or "default",
                "model_name": self.model_name or "default",
                "segment_count": len(texts),
            },
        )


def _extract_vl_texts(output) -> list[str]:
    primary = _extract_vl_primary_text(output)
    if primary:
        return primary

    fallback = _extract_vl_block_contents(output)
    if fallback:
        return fallback

    seen: set[str] = set()
    items: list[str] = []

    def add(text: str) -> None:
        normalized = _normalize_vl_text(text)
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        items.append(normalized)

    def visit(value) -> None:
        if value is None:
            return
        if isinstance(value, str):
            add(value)
            return
        if isinstance(value, dict):
            if "markdown" in value and isinstance(value["markdown"], dict):
                markdown_text = value["markdown"].get("text")
                if isinstance(markdown_text, str):
                    add(markdown_text)
            if "prunedResult" in value and isinstance(value["prunedResult"], str):
                add(value["prunedResult"])
            texts = value.get("rec_texts")
            if isinstance(texts, list):
                for text in texts:
                    if isinstance(text, str):
                        add(text)
            if "text" in value and isinstance(value["text"], str):
                add(value["text"])
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple, set)):
            for child in value:
                visit(child)
            return
        json_payload = getattr(value, "json", None)
        if json_payload is not None:
            visit(json_payload)
        res_payload = getattr(value, "res", None)
        if res_payload is not None:
            visit(res_payload)
        markdown_payload = getattr(value, "markdown", None)
        if markdown_payload is not None:
            visit(markdown_payload)
        if hasattr(value, "__dict__"):
            visit(vars(value))

    visit(output)
    return items


def _extract_vl_primary_text(output) -> list[str]:
    candidate = _collect_primary_candidate(output)
    if not candidate:
        return []
    cleaned = _normalize_vl_text(candidate)
    return [cleaned] if cleaned else []


def _collect_primary_candidate(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        markdown_attr = getattr(value, "markdown", None)
        if markdown_attr is not None:
            candidate = _collect_primary_candidate(markdown_attr)
            if candidate:
                return candidate
        json_attr = getattr(value, "json", None)
        if json_attr is not None and json_attr is not value:
            candidate = _collect_primary_candidate(json_attr)
            if candidate:
                return candidate
        markdown = value.get("markdown")
        if isinstance(markdown, dict):
            for key in ("markdown_texts", "text"):
                text = markdown.get(key)
                if isinstance(text, str):
                    return text
        for key in ("markdown_texts", "prunedResult", "pruned_result", "text"):
            text = value.get(key)
            if isinstance(text, str):
                return text
        for child in value.values():
            child_candidate = _collect_primary_candidate(child)
            if child_candidate:
                return child_candidate
        return None
    if isinstance(value, (list, tuple)):
        for child in value:
            child_candidate = _collect_primary_candidate(child)
            if child_candidate:
                return child_candidate
        return None
    markdown_payload = getattr(value, "markdown", None)
    if markdown_payload is not None:
        candidate = _collect_primary_candidate(markdown_payload)
        if candidate:
            return candidate
    json_payload = getattr(value, "json", None)
    if json_payload is not None:
        candidate = _collect_primary_candidate(json_payload)
        if candidate:
            return candidate
    if hasattr(value, "__dict__"):
        return _collect_primary_candidate(vars(value))
    return None


def _extract_vl_block_contents(output) -> list[str]:
    rows = _collect_parsing_rows(output)
    if not rows:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for row in rows:
        text = _normalize_vl_text(row)
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(text)
    return items


def _collect_parsing_rows(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        parsing_rows = value.get("parsing_res_list")
        if isinstance(parsing_rows, list):
            items = [
                row.get("block_content")
                for row in parsing_rows
                if isinstance(row, dict) and isinstance(row.get("block_content"), str)
            ]
            if items:
                return items
        for child in value.values():
            rows = _collect_parsing_rows(child)
            if rows:
                return rows
        return []
    if isinstance(value, (list, tuple)):
        for child in value:
            rows = _collect_parsing_rows(child)
            if rows:
                return rows
        return []
    json_payload = getattr(value, "json", None)
    if json_payload is not None:
        rows = _collect_parsing_rows(json_payload)
        if rows:
            return rows
    if hasattr(value, "__dict__"):
        return _collect_parsing_rows(vars(value))
    return []


def _normalize_vl_text(text: str) -> str:
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n[ \t]+", "\n", normalized)
    return normalized.strip()


def _estimate_confidence(output) -> float:
    scores: list[float] = []

    def visit(value) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            for key in ("score", "scores", "confidence", "confidences", "rec_scores"):
                candidate = value.get(key)
                if isinstance(candidate, (int, float)):
                    scores.append(_score(candidate))
                elif isinstance(candidate, list):
                    for item in candidate:
                        if isinstance(item, (int, float)):
                            scores.append(_score(item))
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple, set)):
            for child in value:
                visit(child)
            return
        json_payload = getattr(value, "json", None)
        if json_payload is not None:
            visit(json_payload)
        if hasattr(value, "__dict__"):
            visit(vars(value))

    visit(output)
    if not scores:
        return 0.8
    return round(sum(scores) / len(scores), 4)


def _score(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0
