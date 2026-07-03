from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


DOC_LAYOUT_REPO_ID = "juliozhao/DocLayout-YOLO-DocStructBench"
DOC_LAYOUT_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.pt"
TEXT_BLOCK_LABELS = {"title", "plain text", "isolate_formula", "formula_caption"}
DIAGRAM_BLOCK_LABELS = {"figure", "figure_caption", "table", "table_caption", "table_footnote"}


@dataclass(slots=True)
class LayoutBlock:
    label: str
    score: float
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def center_x(self) -> float:
        return self.x + self.w / 2

    @property
    def center_y(self) -> float:
        return self.y + self.h / 2

    def to_region(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


class LayoutBlockSource(Protocol):
    def detect_blocks(self, image_path: str | Path) -> list[LayoutBlock]:
        ...


class DocLayoutYoloBlockSource:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        repo_dir: str | Path | None = None,
        conf: float = 0.15,
        imgsz: int = 1024,
        device: str | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[5]
        self.cache_dir = Path(cache_dir) if cache_dir is not None else project_root / "data" / "models" / "layout" / "doclayout_yolo"
        self.repo_dir = Path(repo_dir) if repo_dir is not None else project_root / "DocLayout-YOLO-main"
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self._model = None

    def detect_blocks(self, image_path: str | Path) -> list[LayoutBlock]:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        result = self._load_model().predict(
            str(path),
            imgsz=self.imgsz,
            conf=self.conf,
            device=self._resolve_device(),
            verbose=False,
        )[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        names = result.names or {}
        layout_blocks: list[LayoutBlock] = []
        for idx in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[idx].tolist()
            class_id = int(boxes.cls[idx].item())
            label = str(names.get(class_id, class_id))
            region = LayoutBlock(
                label=label,
                score=float(boxes.conf[idx].item()),
                x=max(0, int(round(x1))),
                y=max(0, int(round(y1))),
                w=max(0, int(round(x2 - x1))),
                h=max(0, int(round(y2 - y1))),
            )
            if region.w <= 0 or region.h <= 0:
                continue
            if label == "abandon":
                continue
            layout_blocks.append(region)
        layout_blocks.sort(key=lambda item: (item.y, item.x))
        return layout_blocks

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.repo_dir.exists():
            raise RuntimeError(f"DocLayout-YOLO repo not found: {self.repo_dir}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        try:
            from huggingface_hub import hf_hub_download
            from doclayout_yolo import YOLOv10
        except ImportError as exc:
            raise RuntimeError(
                "DocLayout-YOLO dependencies are not available. Install torch, huggingface_hub and the local repo dependencies first."
            ) from exc
        weight_path = hf_hub_download(
            repo_id=DOC_LAYOUT_REPO_ID,
            filename=DOC_LAYOUT_FILENAME,
            local_dir=str(self.cache_dir),
        )
        self._model = YOLOv10(weight_path)
        return self._model

    def _resolve_device(self) -> str:
        if self.device:
            return self.device
        try:
            import torch
        except ImportError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
