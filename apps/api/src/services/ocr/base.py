from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class OCRToken:
    text: str
    kind: str = "text"
    normalized: str | None = None
    confidence: float | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "kind": self.kind,
            "normalized": self.normalized if self.normalized is not None else self.text,
            "confidence": self.confidence,
        }


@dataclass(slots=True)
class OCRResult:
    text: str
    confidence: float
    normalized_text: str | None = None
    latex: str | None = None
    engine: str | None = None
    tokens: list[OCRToken] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    subject_hints: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.normalized_text is None:
            self.normalized_text = self.text
        if self.engine is None:
            self.engine = "unknown"

    def resolved_text(self) -> str:
        return (self.normalized_text or self.text or "").strip()

    def to_metadata(self) -> dict:
        payload = dict(self.metadata)
        payload.update({
            "engine": self.engine,
            "alternatives": list(self.alternatives),
            "risk_flags": list(self.risk_flags),
            "subject_hints": list(self.subject_hints),
            "tokens": [token.to_dict() for token in self.tokens],
        })
        if self.latex:
            payload["latex"] = self.latex
        if self.normalized_text:
            payload["normalized_text"] = self.normalized_text
        return payload


class OCRAdapter:
    mode = "base"

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        raise NotImplementedError
