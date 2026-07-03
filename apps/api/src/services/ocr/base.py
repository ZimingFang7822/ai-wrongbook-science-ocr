from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class OCRResult:
    text: str
    confidence: float


class OCRAdapter:
    mode = "base"

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        raise NotImplementedError
