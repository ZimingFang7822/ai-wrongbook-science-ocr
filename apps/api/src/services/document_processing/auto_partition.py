import json
import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.services.document_processing.image_preprocessor import detect_content_bbox
from src.services.ocr.paddle_runtime import build_paddle_runtime_kwargs
from src.services.document_processing.doclayout import (
    DIAGRAM_BLOCK_LABELS,
    TEXT_BLOCK_LABELS,
    LayoutBlock,
    LayoutBlockSource,
)


HEADER_KEYWORDS = ("姓名", "班级", "学校", "座位", "准考证", "考号", "日期", "等级")
PROMPT_KEYWORDS = ("下列", "根据", "如图", "求", "判断", "填空", "选择", "回答", "化学方程式", "面积", "多少")
ANSWER_PREFIXES = ("答", "解", "证明", "设", "由", "所以", "故", "则", "得", "即", "answer", "ans")
OPTION_PATTERNS = (
    re.compile(r"^\s*[A-D][\.\u3001]"),
    re.compile(r"^\s*\([A-D]\)"),
)
ANCHOR_PATTERNS = (
    re.compile(r"^\s*第?\s*(\d{1,3})\s*[\.\u3001．:：](?!\d)\s*"),
    re.compile(r"^\s*(\d{1,3})\s*题"),
    re.compile(r"^\s*(\d{1,3})\s*\(\d+分\)"),
    re.compile(r"^\s*(\d{1,3})\s*\.\s*\(\d+分\)"),
    re.compile(r"^\s*例\s*(\d{1,3})[\.\u3001．:]"),
)
WEAK_ANCHOR_PATTERNS = (
    re.compile(r"^\s*[\(（]\s*(\d{1,3})\s*[\)）]"),
    re.compile(r"^\s*[\(（]\s*([一二三四五六七八九十]+)\s*[\)）]"),
)
CHINESE_NUMERALS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


@dataclass(slots=True)
class OCRLine:
    text: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass(slots=True)
class AnchorCandidate:
    question_no: int
    line: OCRLine
    strength: int
    source: str
    synthetic: bool = False
    column_index: int = 0

    @property
    def x1(self) -> int:
        return self.line.x1

    @property
    def y1(self) -> int:
        return self.line.y1

    @property
    def y2(self) -> int:
        return self.line.y2


@dataclass(slots=True)
class QuestionPartition:
    question_no: int
    question_region: dict
    prompt_region: dict
    answer_region: dict
    diagram_regions: list[dict]
    debug: dict

    def to_dict(self) -> dict:
        return {
            "question_no": self.question_no,
            "question_region": self.question_region,
            "prompt_region": self.prompt_region,
            "answer_region": self.answer_region,
            "diagram_regions": self.diagram_regions,
            "debug": self.debug,
        }


@dataclass(slots=True)
class PartitionResult:
    page_width: int
    page_height: int
    content_bbox: tuple[int, int, int, int]
    student_id_region: dict
    question_regions: list[dict]
    question_partitions: list[QuestionPartition] = field(default_factory=list)
    debug: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "page_width": self.page_width,
            "page_height": self.page_height,
            "content_bbox": list(self.content_bbox),
            "student_id_region": self.student_id_region,
            "question_regions": self.question_regions,
            "question_partitions": [item.to_dict() for item in self.question_partitions],
            "debug": self.debug,
        }


class OCRLineSource(Protocol):
    def extract_lines(self, image_path: str | Path) -> list[OCRLine]:
        ...


class PaddleOCRLineSource:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        language: str = "ch",
        device: str | None = None,
        enable_hpi: bool | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.language = language
        self.device = device
        self.enable_hpi = enable_hpi
        self._ocr = None

    def extract_lines(self, image_path: str | Path) -> list[OCRLine]:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        output = list(self._load().predict(str(path)))
        if not output:
            return []
        return _extract_lines_from_prediction(output[0].json.get("res", {}))

    def _load(self):
        if self._ocr is not None:
            return self._ocr
        self._prepare_cache_dir()
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed. Install the local OCR extra or run "
                "`pip install paddleocr`, then retry auto partition."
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
        os.environ.setdefault("FLAGS_enable_pir_api", "0")
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.cache_dir / "paddlex")
        os.environ["PADDLE_HOME"] = str(self.cache_dir / "paddle")
        os.environ["HOME"] = str(self.cache_dir)
        os.environ["USERPROFILE"] = str(self.cache_dir)


class HybridPartitionDetector:
    def __init__(
        self,
        ocr_source: OCRLineSource | None = None,
        layout_source: LayoutBlockSource | None = None,
    ) -> None:
        self.ocr_source = ocr_source or PaddleOCRLineSource()
        self.layout_source = layout_source

    def partition(
        self,
        image_path: str | Path,
        expected_question_nos: list[int] | None = None,
    ) -> PartitionResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        content_bbox = detect_content_bbox(image, padding=18) or (0, 0, image.width, image.height)
        lines = self._filter_lines(self.ocr_source.extract_lines(path), image.size, content_bbox)
        layout_blocks = self._filter_layout_blocks(
            self.layout_source.detect_blocks(path) if self.layout_source is not None else [],
            image.size,
            content_bbox,
            lines,
        )
        student_region = self._detect_student_region(lines, image.size, content_bbox)
        anchors = self._select_anchors(lines, content_bbox, expected_question_nos)
        anchors = self._inject_gap_based_anchors(lines, anchors, expected_question_nos or [], student_region, content_bbox)
        anchors = self._infer_prefix_anchor_without_expected(
            anchors,
            lines,
            expected_question_nos or [],
            student_region,
            content_bbox,
        )
        column_bands = self._build_column_bands(anchors, content_bbox)
        anchors = self._assign_columns(anchors, column_bands)
        anchors = self._inject_prefix_anchor(anchors, lines, expected_question_nos or [], student_region, content_bbox)
        anchors = self._assign_columns(anchors, column_bands)

        partitions = self._build_question_partitions(
            image=image,
            lines=lines,
            anchors=anchors,
            expected_question_nos=expected_question_nos or [],
            student_region=student_region,
            content_bbox=content_bbox,
            column_bands=column_bands,
            layout_blocks=layout_blocks,
        )
        question_regions = [item.answer_region for item in partitions]
        debug = {
            "line_count": len(lines),
            "layout_block_count": len(layout_blocks),
            "anchor_count": len(anchors),
            "anchors": [
                {
                    "question_no": anchor.question_no,
                    "text": anchor.line.text,
                    "bbox": [anchor.line.x1, anchor.line.y1, anchor.line.x2, anchor.line.y2],
                    "source": anchor.source,
                    "synthetic": anchor.synthetic,
                    "column_index": anchor.column_index,
                }
                for anchor in anchors
            ],
            "layout_blocks": [
                {
                    "label": block.label,
                    "score": round(block.score, 4),
                    "bbox": [block.x, block.y, block.x2, block.y2],
                }
                for block in layout_blocks
            ],
            "column_bands": [list(item) for item in column_bands],
            "missing_question_nos": [
                question_no
                for question_no in expected_question_nos or []
                if question_no not in {int(region["question_no"]) for region in question_regions}
            ],
        }
        return PartitionResult(
            page_width=image.width,
            page_height=image.height,
            content_bbox=content_bbox,
            student_id_region=student_region,
            question_regions=question_regions,
            question_partitions=partitions,
            debug=debug,
        )

    def save_debug_artifacts(
        self,
        image_path: str | Path,
        result: PartitionResult,
        output_dir: str | Path,
    ) -> dict:
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        base_name = Path(image_path).stem
        overlay_path = output_root / f"{base_name}_partition_overlay.png"
        json_path = output_root / f"{base_name}_partition.json"
        self._save_overlay(image_path, result, overlay_path)
        json_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return {"overlay_path": str(overlay_path), "json_path": str(json_path)}

    def _filter_lines(
        self,
        lines: list[OCRLine],
        image_size: tuple[int, int],
        content_bbox: tuple[int, int, int, int],
    ) -> list[OCRLine]:
        width, height = image_size
        left, top, right, bottom = content_bbox
        filtered: list[OCRLine] = []
        for line in lines:
            if line.width <= 0 or line.height <= 0:
                continue
            if line.width >= width * 0.98 and line.height >= height * 0.2:
                continue
            if line.score < 0.2:
                continue
            overlap_w = min(line.x2, right) - max(line.x1, left)
            overlap_h = min(line.y2, bottom) - max(line.y1, top)
            if overlap_w <= 0 or overlap_h <= 0:
                continue
            filtered.append(line)
        filtered.sort(key=lambda item: (item.y1, item.x1))
        return filtered

    def _filter_layout_blocks(
        self,
        blocks: list[LayoutBlock],
        image_size: tuple[int, int],
        content_bbox: tuple[int, int, int, int],
        lines: list[OCRLine] | None = None,
    ) -> list[LayoutBlock]:
        width, height = image_size
        left, top, right, bottom = content_bbox
        filtered: list[LayoutBlock] = []
        for block in blocks:
            if block.w <= 0 or block.h <= 0:
                continue
            if block.w >= width * 0.99 and block.h >= height * 0.18:
                continue
            overlap_w = min(block.x2, right) - max(block.x, left)
            overlap_h = min(block.y2, bottom) - max(block.y, top)
            if overlap_w <= 0 or overlap_h <= 0:
                continue
            filtered.append(block)
        return self._deduplicate_layout_blocks(filtered, lines or [])

    def _deduplicate_layout_blocks(
        self,
        blocks: list[LayoutBlock],
        lines: list[OCRLine],
    ) -> list[LayoutBlock]:
        """Drop mutually-exclusive layout predictions for the same region.

        DocLayout-YOLO sometimes emits a low-confidence ``figure`` box exactly
        on top of a text/formula box.  Rendering both makes the OCR text and
        cropped image overlap, and sends the same region through OCR twice.
        A caption *inside* a figure is valid, so only near-identical boxes are
        collapsed here.
        """
        text_labels = TEXT_BLOCK_LABELS
        text_priority = {
            "isolate_formula": 4,
            "formula_caption": 3,
            "title": 2,
            "plain text": 1,
        }

        def area(block: LayoutBlock) -> int:
            return max(1, block.w * block.h)

        def overlap_ratio(first: LayoutBlock, second: LayoutBlock) -> float:
            left = max(first.x, second.x)
            top = max(first.y, second.y)
            right = min(first.x2, second.x2)
            bottom = min(first.y2, second.y2)
            if right <= left or bottom <= top:
                return 0.0
            return (right - left) * (bottom - top) / min(area(first), area(second))

        def is_text_dense(block: LayoutBlock) -> bool:
            covered_area = 0
            line_count = 0
            for line in lines:
                left = max(block.x, line.x1)
                top = max(block.y, line.y1)
                right = min(block.x2, line.x2)
                bottom = min(block.y2, line.y2)
                if right <= left or bottom <= top:
                    continue
                intersection = (right - left) * (bottom - top)
                line_area = max(1, line.width * line.height)
                if intersection / line_area < 0.55:
                    continue
                covered_area += intersection
                line_count += 1
            return line_count >= 2 and covered_area / area(block) >= 0.12

        # Consider the most confident and most specific text boxes first so
        # the result is independent of the detector's output order.
        ranked = sorted(
            blocks,
            key=lambda item: (
                item.label in text_labels,
                text_priority.get(item.label, 0),
                item.score,
                area(item),
            ),
            reverse=True,
        )
        kept: list[LayoutBlock] = []
        for block in ranked:
            conflicting = next(
                (
                    existing
                    for existing in kept
                    if overlap_ratio(block, existing) >= 0.88
                    and (
                        block.label == existing.label
                        or (block.label in text_labels and existing.label in text_labels)
                        or (block.label in text_labels) != (existing.label in text_labels)
                    )
                ),
                None,
            )
            if conflicting is None:
                kept.append(block)
            elif (
                block.label not in text_labels
                and conflicting.label in text_labels
                and lines
                and not is_text_dense(block)
            ):
                # A few labels may sit on a real diagram, but sparse text
                # must never make the structured path replace the image with
                # OCR text.  Dense text remains a genuine false figure.
                kept.remove(conflicting)
                kept.append(block)
        kept.sort(key=lambda item: (item.y, item.x))
        return kept

    def _detect_student_region(
        self,
        lines: list[OCRLine],
        image_size: tuple[int, int],
        content_bbox: tuple[int, int, int, int],
    ) -> dict:
        _, image_height = image_size
        left, top, right, bottom = content_bbox
        top_limit = top + int((bottom - top) * 0.2)
        header_lines = [line for line in lines if line.y1 <= top_limit and any(keyword in line.text for keyword in HEADER_KEYWORDS)]
        if header_lines:
            return _expand_bbox(_bbox_from_lines(header_lines), content_bbox, x_pad=18, y_pad=14)
        fallback_height = max(72, int((bottom - top) * 0.08))
        return {"x": left, "y": top, "w": right - left, "h": min(fallback_height, image_height - top)}

    def _select_anchors(
        self,
        lines: list[OCRLine],
        content_bbox: tuple[int, int, int, int],
        expected_question_nos: list[int] | None,
    ) -> list[AnchorCandidate]:
        left, _, right, _ = content_bbox
        content_width = max(1, right - left)
        expected_set = {int(item) for item in expected_question_nos or []}
        strong: list[AnchorCandidate] = []
        weak: list[AnchorCandidate] = []
        for line in lines:
            parsed = self._parse_anchor(line.text, strong_only=True)
            if parsed is not None:
                question_no, source = parsed
                if expected_set and question_no not in expected_set and question_no not in range(min(expected_set), max(expected_set) + 3):
                    continue
                if line.x1 > left + int(content_width * 0.92):
                    continue
                strong.append(AnchorCandidate(question_no, line, strength=2, source=source))
                continue
            parsed = self._parse_anchor(line.text, strong_only=False)
            if parsed is None:
                continue
            question_no, source = parsed
            if expected_set and question_no not in expected_set:
                continue
            if line.x1 > left + int(content_width * 0.25):
                continue
            weak.append(AnchorCandidate(question_no, line, strength=1, source=source))
        selected = strong or weak
        if expected_set and len({item.question_no for item in selected}) < min(len(expected_set), 2):
            selected.extend(item for item in weak if item.question_no not in {row.question_no for row in selected})
        return self._dedupe_anchors(selected)

    def _parse_anchor(self, text: str, strong_only: bool) -> tuple[int, str] | None:
        stripped = text.strip()
        for pattern in ANCHOR_PATTERNS:
            match = pattern.match(stripped)
            if match:
                return int(match.group(1)), pattern.pattern
        if strong_only:
            return None
        for pattern in WEAK_ANCHOR_PATTERNS:
            match = pattern.match(stripped)
            if match:
                parsed = _parse_question_number(match.group(1))
                if parsed is not None:
                    return parsed, pattern.pattern
        return None

    def _dedupe_anchors(self, anchors: list[AnchorCandidate]) -> list[AnchorCandidate]:
        best_by_question: dict[int, AnchorCandidate] = {}
        for anchor in sorted(anchors, key=lambda item: (item.question_no, -item.strength, item.y1, item.x1)):
            existing = best_by_question.get(anchor.question_no)
            if existing is None:
                best_by_question[anchor.question_no] = anchor
                continue
            old_bias = existing.x1 + existing.y1 * 0.01
            new_bias = anchor.x1 + anchor.y1 * 0.01
            if anchor.strength > existing.strength or new_bias < old_bias:
                best_by_question[anchor.question_no] = anchor
        return sorted(best_by_question.values(), key=lambda item: (item.y1, item.x1, item.question_no))

    def _inject_gap_based_anchors(
        self,
        lines: list[OCRLine],
        anchors: list[AnchorCandidate],
        expected_question_nos: list[int],
        student_region: dict,
        content_bbox: tuple[int, int, int, int],
    ) -> list[AnchorCandidate]:
        if not expected_question_nos:
            return anchors
        detected = {item.question_no for item in anchors}
        missing = [question_no for question_no in expected_question_nos if question_no not in detected]
        if not missing:
            return anchors
        block_lines = [
            line
            for line in lines
            if line.y1 >= student_region["y"] + student_region["h"]
            and self._is_prompt_like_line(line, max(1, content_bbox[2] - content_bbox[0]))
        ]
        blocks = self._build_prompt_blocks(block_lines)
        if not blocks:
            return anchors
        anchor_ys = [item.y1 for item in anchors]
        synthetic: list[AnchorCandidate] = []
        for block in blocks:
            block_top = block[1]
            if any(abs(block_top - y_value) <= 40 for y_value in anchor_ys):
                continue
            if not missing:
                break
            question_no = missing.pop(0)
            line = OCRLine(
                text=f"{question_no}.",
                score=1,
                x1=block[0],
                y1=block[1],
                x2=min(block[0] + 160, block[2]),
                y2=min(block[1] + 36, block[3]),
            )
            synthetic.append(AnchorCandidate(question_no, line, strength=0, source="prompt_gap_block", synthetic=True))
        return self._dedupe_anchors(anchors + synthetic)

    def _inject_prefix_anchor(
        self,
        anchors: list[AnchorCandidate],
        lines: list[OCRLine],
        expected_question_nos: list[int],
        student_region: dict,
        content_bbox: tuple[int, int, int, int],
    ) -> list[AnchorCandidate]:
        if not expected_question_nos or not anchors:
            return anchors
        first_expected = min(expected_question_nos)
        first_anchor = min(anchors, key=lambda item: (item.y1, item.x1))
        if first_anchor.question_no <= first_expected:
            return anchors
        prefix_missing = [question_no for question_no in expected_question_nos if question_no < first_anchor.question_no]
        if not prefix_missing:
            return anchors
        region_top = max(content_bbox[1], student_region["y"] + student_region["h"] + 12)
        prefix_lines = [
            line
            for line in lines
            if line.y2 >= region_top and line.y1 < first_anchor.y1 and line.center_x <= first_anchor.line.center_x + 80
        ]
        if prefix_lines:
            synthetic_line = OCRLine(
                text=f"{prefix_missing[0]}.",
                score=1,
                x1=min(line.x1 for line in prefix_lines),
                y1=min(line.y1 for line in prefix_lines),
                x2=max(line.x2 for line in prefix_lines),
                y2=min(first_anchor.y1 - 18, max(line.y2 for line in prefix_lines)),
            )
        else:
            synthetic_line = OCRLine(
                text=f"{prefix_missing[0]}.",
                score=1,
                x1=content_bbox[0],
                y1=region_top,
                x2=content_bbox[0] + 140,
                y2=min(first_anchor.y1 - 18, region_top + 36),
            )
        synthetic = AnchorCandidate(
            question_no=prefix_missing[0],
            line=synthetic_line,
            strength=0,
            source="synthetic_prefix",
            synthetic=True,
            column_index=first_anchor.column_index,
        )
        return self._dedupe_anchors(anchors + [synthetic])

    def _infer_prefix_anchor_without_expected(
        self,
        anchors: list[AnchorCandidate],
        lines: list[OCRLine],
        expected_question_nos: list[int],
        student_region: dict,
        content_bbox: tuple[int, int, int, int],
    ) -> list[AnchorCandidate]:
        if expected_question_nos or not anchors:
            return anchors
        first_anchor = min(anchors, key=lambda item: (item.y1, item.x1))
        if first_anchor.question_no <= 1:
            return anchors
        region_top = max(content_bbox[1], student_region["y"] + student_region["h"] + 48)
        prefix_lines = [
            line
            for line in lines
            if line.y2 >= region_top
            and line.y1 < first_anchor.y1 - 12
            and line.x1 <= first_anchor.line.x1 + 120
        ]
        if len(prefix_lines) < 2:
            return anchors
        content_width = max(1, content_bbox[2] - content_bbox[0])
        candidate_lines = [
            line
            for line in prefix_lines
            if self._is_prompt_like_line(line, content_width)
            or self._is_answer_like_line(line, content_width)
            or len(line.text.strip()) >= 8
            or line.width >= content_width * 0.3
        ]
        if len(candidate_lines) < 2:
            return anchors
        blocks = self._build_prompt_blocks(candidate_lines)
        if not blocks:
            return anchors
        block = blocks[0]
        if block[3] - block[1] < 64:
            return anchors
        synthetic_line = OCRLine(
            text=f"{first_anchor.question_no - 1}.",
            score=1,
            x1=min(block[0], first_anchor.x1),
            y1=block[1],
            x2=min(block[2], max(block[0] + 140, first_anchor.x1 + 120)),
            y2=min(block[3], first_anchor.y1 - 18),
        )
        if synthetic_line.y2 <= synthetic_line.y1:
            return anchors
        synthetic = AnchorCandidate(
            question_no=first_anchor.question_no - 1,
            line=synthetic_line,
            strength=0,
            source="synthetic_prefix_inferred",
            synthetic=True,
        )
        return self._dedupe_anchors(anchors + [synthetic])

    def _build_column_bands(
        self,
        anchors: list[AnchorCandidate],
        content_bbox: tuple[int, int, int, int],
    ) -> list[tuple[int, int]]:
        left, _, right, _ = content_bbox
        if not anchors:
            return [(left, right)]
        content_width = max(1, right - left)
        clusters: list[list[AnchorCandidate]] = []
        for anchor in sorted(anchors, key=lambda item: item.x1):
            if not clusters:
                clusters.append([anchor])
                continue
            center_x = sum(item.x1 for item in clusters[-1]) / len(clusters[-1])
            if abs(anchor.x1 - center_x) <= content_width * 0.18:
                clusters[-1].append(anchor)
            else:
                clusters.append([anchor])
        bands: list[tuple[int, int]] = []
        for idx, cluster in enumerate(clusters):
            band_left = max(left, min(item.x1 for item in cluster) - 24)
            band_right = min(right, max(item.line.x2 for item in cluster) + int(content_width * 0.18))
            if idx < len(clusters) - 1:
                next_left = min(item.x1 for item in clusters[idx + 1]) - 18
                band_right = min(band_right, int((band_right + next_left) / 2))
            if bands:
                band_left = max(band_left, bands[-1][1] + 1)
            bands.append((band_left, max(band_left + 1, band_right)))
        if bands[-1][1] < right:
            bands[-1] = (bands[-1][0], right)
        return bands

    def _assign_columns(
        self,
        anchors: list[AnchorCandidate],
        column_bands: list[tuple[int, int]],
    ) -> list[AnchorCandidate]:
        for anchor in anchors:
            for idx, (left, right) in enumerate(column_bands):
                if left <= anchor.line.center_x <= right:
                    anchor.column_index = idx
                    break
        return anchors

    def _build_question_partitions(
        self,
        image: Image.Image,
        lines: list[OCRLine],
        anchors: list[AnchorCandidate],
        expected_question_nos: list[int],
        student_region: dict,
        content_bbox: tuple[int, int, int, int],
        column_bands: list[tuple[int, int]],
        layout_blocks: list[LayoutBlock],
    ) -> list[QuestionPartition]:
        if not anchors:
            return []
        expected_set = {int(item) for item in expected_question_nos}
        by_column: dict[int, list[AnchorCandidate]] = {}
        for anchor in anchors:
            by_column.setdefault(anchor.column_index, []).append(anchor)
        for items in by_column.values():
            items.sort(key=lambda item: item.y1)

        partitions: list[QuestionPartition] = []
        for anchor in sorted(anchors, key=lambda item: (item.question_no, item.y1, item.x1)):
            if expected_set and anchor.question_no not in expected_set:
                continue
            region = self._question_scope_for_anchor(
                anchor,
                by_column[anchor.column_index],
                lines,
                content_bbox,
                column_bands[anchor.column_index],
                student_region,
                layout_blocks,
            )
            scope_layout_blocks = self._layout_blocks_in_region(layout_blocks, region)
            scope_lines = [
                line
                for line in lines
                if line.center_x >= region["x"]
                and line.center_x <= region["x"] + region["w"]
                and line.y2 >= region["y"]
                and line.y1 <= region["y"] + region["h"]
            ]
            prompt_lines, answer_lines = self._split_prompt_and_answer_lines(scope_lines, anchor, region, scope_layout_blocks)
            prompt_block_regions, answer_block_regions = self._classify_layout_text_regions(
                scope_layout_blocks,
                prompt_lines,
                answer_lines,
                anchor,
                region,
            )
            diagram_regions, answer_components = self._detect_non_text_regions(
                image,
                region,
                scope_lines,
                prompt_lines,
                answer_lines,
                scope_layout_blocks,
            )
            prompt_region = self._build_prompt_region(prompt_lines, prompt_block_regions, anchor, region)
            answer_region = self._build_answer_region(
                answer_lines,
                answer_components,
                answer_block_regions,
                diagram_regions,
                prompt_region,
                region,
            )
            if answer_region["w"] <= 0 or answer_region["h"] <= 0:
                answer_region = dict(region)
            partitions.append(
                QuestionPartition(
                    question_no=anchor.question_no,
                    question_region=region,
                    prompt_region=prompt_region,
                    answer_region=answer_region,
                    diagram_regions=diagram_regions,
                    debug={
                        "prompt_line_count": len(prompt_lines),
                        "answer_line_count": len(answer_lines),
                        "prompt_block_count": len(prompt_block_regions),
                        "answer_block_count": len(answer_block_regions),
                        "diagram_count": len(diagram_regions),
                        "answer_component_count": len(answer_components),
                    },
                )
            )
        partitions.sort(key=lambda item: item.question_no)
        return partitions

    def _question_scope_for_anchor(
        self,
        anchor: AnchorCandidate,
        column_anchors: list[AnchorCandidate],
        lines: list[OCRLine],
        content_bbox: tuple[int, int, int, int],
        column_band: tuple[int, int],
        student_region: dict,
        layout_blocks: list[LayoutBlock],
    ) -> dict:
        _, content_top, _, content_bottom = content_bbox
        column_left, column_right = column_band
        next_anchor = next((item for item in column_anchors if item.y1 > anchor.y1), None)
        start_y = anchor.y1 - max(12, int(anchor.line.height * 0.35))
        if anchor.synthetic:
            start_y = max(student_region["y"] + student_region["h"] + 12, start_y)
        else:
            start_y = max(content_top, start_y)
        if next_anchor is None:
            end_y = content_bottom
        else:
            end_y = max(start_y + 64, next_anchor.y1 - max(28, int((next_anchor.y1 - anchor.y2) * 0.55)))
        region_lines = [
            line
            for line in lines
            if line.center_x >= column_left and line.center_x <= column_right and line.y2 >= start_y and line.y1 <= end_y
        ]
        region_blocks = [
            block
            for block in layout_blocks
            if block.center_x >= column_left and block.center_x <= column_right and block.y2 >= start_y and block.y <= end_y
        ]
        if region_lines:
            x1 = max(column_left, min(line.x1 for line in region_lines) - 18)
            x2 = min(column_right, max(line.x2 for line in region_lines) + 18)
            y2 = min(end_y, max(line.y2 for line in region_lines) + 14)
        else:
            x1 = max(column_left, anchor.x1 - 18)
            x2 = min(column_right, anchor.line.x2 + 220)
            y2 = min(content_bottom, end_y)
        if region_blocks:
            x1 = max(column_left, min(x1, min(block.x for block in region_blocks) - 18))
            x2 = min(column_right, max(x2, max(block.x2 for block in region_blocks) + 18))
            y2 = min(content_bottom, max(y2, max(block.y2 for block in region_blocks) + 18))
        return {"question_no": anchor.question_no, "x": x1, "y": start_y, "w": x2 - x1, "h": max(60, y2 - start_y)}

    def _split_prompt_and_answer_lines(
        self,
        scope_lines: list[OCRLine],
        anchor: AnchorCandidate,
        region: dict,
        scope_layout_blocks: list[LayoutBlock],
    ) -> tuple[list[OCRLine], list[OCRLine]]:
        if not scope_lines:
            return [anchor.line], []
        scope_width = max(1, region["w"])
        scope_height = max(1, region["h"])
        sorted_lines = sorted(scope_lines, key=lambda item: (item.y1, item.x1))
        prompt_lines: list[OCRLine] = []
        answer_lines: list[OCRLine] = []
        prompt_closed = False
        top_zone = region["y"] + int(scope_height * 0.28)
        answer_zone = region["y"] + int(scope_height * 0.4)
        diagram_regions = [
            block.to_region()
            for block in scope_layout_blocks
            if block.label in DIAGRAM_BLOCK_LABELS and block.score >= 0.2
        ]
        for line in sorted_lines:
            if line.y1 < anchor.y1 - 10:
                continue
            answer_like = self._is_answer_like_line(line, scope_width)
            prompt_like = self._is_prompt_like_line(line, scope_width)
            line_region = _region_from_bbox((line.x1, line.y1, line.x2, line.y2))
            in_diagram = any(_iou(line_region, diagram) > 0.1 for diagram in diagram_regions)
            if line is anchor.line:
                prompt_lines.append(line)
                continue
            if in_diagram:
                continue
            if answer_like and not prompt_like:
                prompt_closed = True
                answer_lines.append(line)
                continue
            if line.y1 >= answer_zone and line.score < 0.97:
                prompt_closed = True
                answer_lines.append(line)
                continue
            if not prompt_closed and (prompt_like or line.y1 <= top_zone):
                prompt_lines.append(line)
                continue
            prompt_closed = True
            answer_lines.append(line)
        if not prompt_lines:
            prompt_lines = [anchor.line]
        return prompt_lines, answer_lines

    def _layout_blocks_in_region(
        self,
        layout_blocks: list[LayoutBlock],
        region: dict,
    ) -> list[LayoutBlock]:
        return [
            block
            for block in layout_blocks
            if block.x2 >= region["x"]
            and block.x <= region["x"] + region["w"]
            and block.y2 >= region["y"]
            and block.y <= region["y"] + region["h"]
        ]

    def _classify_layout_text_regions(
        self,
        scope_layout_blocks: list[LayoutBlock],
        prompt_lines: list[OCRLine],
        answer_lines: list[OCRLine],
        anchor: AnchorCandidate,
        region: dict,
    ) -> tuple[list[dict], list[dict]]:
        prompt_regions: list[dict] = []
        answer_regions: list[dict] = []
        prompt_top_limit = anchor.y1 + max(110, int(region["h"] * 0.24))
        for block in scope_layout_blocks:
            if block.label not in TEXT_BLOCK_LABELS:
                continue
            block_region = _clip_region(block.to_region(), region)
            if block_region["w"] <= 0 or block_region["h"] <= 0:
                continue
            prompt_overlap = any(_line_overlaps_region(line, block_region, min_ratio=0.12) for line in prompt_lines)
            answer_overlap = any(_line_overlaps_region(line, block_region, min_ratio=0.08) for line in answer_lines)
            if answer_overlap:
                answer_regions.append(block_region)
                continue
            if prompt_overlap:
                prompt_regions.append(block_region)
                continue
            if block.y <= prompt_top_limit and block.label != "isolate_formula":
                prompt_regions.append(block_region)
            else:
                answer_regions.append(block_region)
        return _merge_regions(prompt_regions, pad=10), _merge_regions(answer_regions, pad=10)

    def _build_prompt_region(
        self,
        prompt_lines: list[OCRLine],
        prompt_block_regions: list[dict],
        anchor: AnchorCandidate,
        question_region: dict,
    ) -> dict:
        prompt_regions = list(prompt_block_regions)
        if prompt_lines:
            prompt_regions.append(_region_from_bbox(_bbox_from_lines(prompt_lines)))
        else:
            prompt_regions.append(_region_from_bbox((anchor.x1, anchor.y1, anchor.line.x2, anchor.y2)))
        merged = _merge_regions(prompt_regions, pad=10)
        return _clip_region(_union_regions(merged), question_region)

    def _is_prompt_like_line(self, line: OCRLine, scope_width: int) -> bool:
        text = line.text.strip()
        if not text:
            return False
        if any(pattern.match(text) for pattern in OPTION_PATTERNS):
            return True
        if text.endswith(("?", "？")):
            return True
        if any(keyword in text for keyword in PROMPT_KEYWORDS):
            return True
        punctuation_hits = sum(text.count(mark) for mark in "，。？！：；【】")
        if line.score >= 0.95 and punctuation_hits > 0:
            return True
        if line.score >= 0.96 and line.width >= scope_width * 0.48 and len(text) >= 10:
            return True
        if line.score >= 0.92 and line.width >= scope_width * 0.7 and len(text) >= 14:
            return True
        return False

    def _is_answer_like_line(self, line: OCRLine, scope_width: int) -> bool:
        text = line.text.strip()
        if not text:
            return False
        if any(pattern.match(text) for pattern in OPTION_PATTERNS):
            return False
        if text.startswith(ANSWER_PREFIXES):
            return True
        if line.score < 0.9:
            return True
        if self._formula_density(text) >= 0.4 and line.width < scope_width * 0.92:
            return True
        if re.fullmatch(r"[=≈+\-*/×÷0-9A-Za-z()._^{}\[\]<>≤≥:：m²\s]+", text):
            return True
        return False

    def _formula_density(self, text: str) -> float:
        if not text:
            return 0.0
        formula_chars = set("=≈+-*/×÷()[]{}<>≤≥^_:.0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        hits = sum(1 for char in text if char in formula_chars)
        return hits / len(text)

    def _detect_non_text_regions(
        self,
        image: Image.Image,
        region: dict,
        scope_lines: list[OCRLine],
        prompt_lines: list[OCRLine],
        answer_lines: list[OCRLine],
        scope_layout_blocks: list[LayoutBlock],
    ) -> tuple[list[dict], list[dict]]:
        layout_diagrams: list[dict] = []
        answer_components: list[dict] = []
        for block in scope_layout_blocks:
            if block.label not in DIAGRAM_BLOCK_LABELS or block.score < 0.2:
                continue
            block_region = _clip_region(block.to_region(), region)
            if self._is_text_dense_region(block_region, scope_lines):
                answer_components.append(block_region)
                continue
            layout_diagrams.append(block_region)
        layout_text_regions = [
            _clip_region(block.to_region(), region)
            for block in scope_layout_blocks
            if block.label in TEXT_BLOCK_LABELS and block.score >= 0.15
        ]
        crop = image.crop((region["x"], region["y"], region["x"] + region["w"], region["y"] + region["h"]))
        rgb_pixels = np.array(crop)
        grayscale = ImageOps.grayscale(crop)
        pixels = np.array(grayscale)
        dark_mask = pixels < 225
        remove_mask = np.zeros_like(dark_mask, dtype=bool)
        for line in scope_lines:
            x1 = max(0, line.x1 - region["x"] - 3)
            y1 = max(0, line.y1 - region["y"] - 2)
            x2 = min(region["w"], line.x2 - region["x"] + 3)
            y2 = min(region["h"], line.y2 - region["y"] + 2)
            remove_mask[y1:y2, x1:x2] = True
        residual = dark_mask & ~remove_mask
        components = self._connected_components(residual)
        prompt_bbox = _bbox_from_lines(prompt_lines) if prompt_lines else None
        answer_bbox = _bbox_from_lines(answer_lines) if answer_lines else None
        diagram_regions: list[dict] = list(layout_diagrams)
        min_area = max(40, int(region["w"] * region["h"] * 0.0004))
        for bbox in components:
            x1, y1, x2, y2, area = bbox
            if area < min_area:
                continue
            full_box = {"x": region["x"] + x1, "y": region["y"] + y1, "w": x2 - x1, "h": y2 - y1}
            fill_ratio = area / max(1, full_box["w"] * full_box["h"])
            width_ratio = full_box["w"] / max(1, region["w"])
            height_ratio = full_box["h"] / max(1, region["h"])
            color_ratio = self._color_block_ratio(rgb_pixels[y1:y2, x1:x2])
            layout_text_overlap = max((_iou(full_box, item) for item in layout_text_regions), default=0.0)
            layout_diagram_overlap = max((_iou(full_box, item) for item in layout_diagrams), default=0.0)
            if (width_ratio > 0.72 or height_ratio > 0.78) and fill_ratio < 0.18:
                continue
            if layout_diagram_overlap > 0.15:
                if self._is_text_dense_region(full_box, scope_lines):
                    answer_components.append(full_box)
                    continue
                diagram_regions.append(full_box)
                continue
            if layout_text_overlap > 0.14 and color_ratio < 0.12:
                answer_components.append(full_box)
                continue
            if self._is_text_dense_region(full_box, scope_lines):
                answer_components.append(full_box)
                continue
            if answer_lines and prompt_bbox is not None and _iou(full_box, _region_from_bbox(prompt_bbox)) > 0.2 and width_ratio > 0.58:
                continue
            if color_ratio > 0.05 and width_ratio >= 0.08 and height_ratio >= 0.08:
                diagram_regions.append(full_box)
                continue
            if self._is_diagram_component(full_box, area, region, prompt_bbox, answer_bbox):
                diagram_regions.append(full_box)
            else:
                answer_components.append(full_box)
        if not scope_layout_blocks:
            diagram_regions.extend(self._detect_diagram_text_regions(scope_lines, prompt_lines, region))
        diagram_regions = _merge_regions(diagram_regions, pad=10)
        answer_components = _merge_regions(answer_components, pad=8)
        return diagram_regions, answer_components

    def _detect_diagram_text_regions(
        self,
        scope_lines: list[OCRLine],
        prompt_lines: list[OCRLine],
        question_region: dict,
    ) -> list[dict]:
        if not scope_lines:
            return []
        region_mid_x = question_region["x"] + question_region["w"] * 0.54
        region_top_zone = question_region["y"] + question_region["h"] * 0.72
        candidates: list[OCRLine] = []
        for line in scope_lines:
            if line.y1 > region_top_zone:
                continue
            compact = line.width < question_region["w"] * 0.34 or len(line.text.strip()) <= 8
            sparse = line.score < 0.92 or self._formula_density(line.text) >= 0.25
            right_side = line.center_x >= region_mid_x
            if compact and (right_side or sparse):
                candidates.append(line)
        if not candidates:
            return []
        clusters = self._cluster_sparse_lines(candidates)
        regions: list[dict] = []
        for cluster in clusters:
            box = _region_from_bbox(_bbox_from_lines(cluster))
            line_count = len(cluster)
            avg_score = sum(line.score for line in cluster) / line_count
            avg_width = sum(line.width for line in cluster) / line_count
            text_lengths = [len(line.text.strip()) for line in cluster if line.text.strip()]
            avg_len = sum(text_lengths) / len(text_lengths) if text_lengths else 0
            width_ratio = box["w"] / max(1, question_region["w"])
            height_ratio = box["h"] / max(1, question_region["h"])
            scattered = self._is_scattered_cluster(cluster)
            if width_ratio > 0.65 or height_ratio > 0.65:
                continue
            if line_count >= 2 and scattered and (avg_score < 0.95 or avg_len <= 6 or avg_width < question_region["w"] * 0.2):
                regions.append({"x": box["x"] - 8, "y": box["y"] - 6, "w": box["w"] + 16, "h": box["h"] + 12})
        return regions

    def _cluster_sparse_lines(self, lines: list[OCRLine]) -> list[list[OCRLine]]:
        if not lines:
            return []
        sorted_lines = sorted(lines, key=lambda item: (item.y1, item.x1))
        clusters: list[list[OCRLine]] = [[sorted_lines[0]]]
        for line in sorted_lines[1:]:
            previous = clusters[-1][-1]
            vertical_gap = line.y1 - previous.y2
            horizontal_gap = abs(line.center_x - previous.center_x)
            if vertical_gap <= max(28, previous.height * 2) and horizontal_gap <= max(220, previous.width * 2.5):
                clusters[-1].append(line)
            else:
                clusters.append([line])
        return clusters

    def _is_scattered_cluster(self, cluster: list[OCRLine]) -> bool:
        if len(cluster) <= 1:
            return True
        x_centers = [line.center_x for line in cluster]
        y_centers = [line.center_y for line in cluster]
        x_span = max(x_centers) - min(x_centers)
        y_span = max(y_centers) - min(y_centers)
        avg_height = sum(line.height for line in cluster) / len(cluster)
        return x_span > avg_height * 3 or y_span > avg_height * 1.8

    def _color_block_ratio(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        patch_int = patch.astype(np.int16)
        channel_span = patch_int.max(axis=2) - patch_int.min(axis=2)
        brightness = patch_int.mean(axis=2)
        colorful = (channel_span >= 20) & (brightness <= 245)
        return float(colorful.mean())

    def _connected_components(self, mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
        visited = np.zeros_like(mask, dtype=bool)
        height, width = mask.shape
        components: list[tuple[int, int, int, int, int]] = []
        for y_value in range(height):
            for x_value in range(width):
                if visited[y_value, x_value] or not mask[y_value, x_value]:
                    continue
                queue: deque[tuple[int, int]] = deque([(x_value, y_value)])
                visited[y_value, x_value] = True
                min_x = max_x = x_value
                min_y = max_y = y_value
                area = 0
                while queue:
                    current_x, current_y = queue.popleft()
                    area += 1
                    min_x = min(min_x, current_x)
                    max_x = max(max_x, current_x)
                    min_y = min(min_y, current_y)
                    max_y = max(max_y, current_y)
                    for next_x, next_y in (
                        (current_x - 1, current_y),
                        (current_x + 1, current_y),
                        (current_x, current_y - 1),
                        (current_x, current_y + 1),
                    ):
                        if 0 <= next_x < width and 0 <= next_y < height and not visited[next_y, next_x] and mask[next_y, next_x]:
                            visited[next_y, next_x] = True
                            queue.append((next_x, next_y))
                components.append((min_x, min_y, max_x + 1, max_y + 1, area))
        return components

    def _is_diagram_component(
        self,
        box: dict,
        area: int,
        question_region: dict,
        prompt_bbox: tuple[int, int, int, int] | None,
        answer_bbox: tuple[int, int, int, int] | None,
    ) -> bool:
        width = box["w"]
        height = box["h"]
        if width <= 0 or height <= 0:
            return False
        region_area = max(1, question_region["w"] * question_region["h"])
        bbox_area = max(1, width * height)
        fill_ratio = area / bbox_area
        width_ratio = width / max(1, question_region["w"])
        height_ratio = height / max(1, question_region["h"])
        prompt_overlap = _iou(box, _region_from_bbox(prompt_bbox)) if prompt_bbox is not None else 0.0
        answer_overlap = _iou(box, _region_from_bbox(answer_bbox)) if answer_bbox is not None else 0.0
        if width_ratio > 0.6 or height_ratio > 0.7:
            return False
        if answer_overlap > 0.15:
            return False
        if prompt_overlap > 0.08 and 0.12 <= width_ratio <= 0.55 and 0.08 <= height_ratio <= 0.55 and fill_ratio <= 0.35:
            return True
        if 0.15 <= width_ratio <= 0.5 and 0.08 <= height_ratio <= 0.45 and area > region_area * 0.003 and fill_ratio <= 0.42:
            return True
        if answer_bbox is not None and _iou(box, _region_from_bbox(answer_bbox)) > 0.15:
            return False
        return False

    def _is_text_dense_region(self, region: dict, scope_lines: list[OCRLine]) -> bool:
        if region["w"] <= 0 or region["h"] <= 0:
            return False
        overlapping = [
            line
            for line in scope_lines
            if _line_overlaps_region(line, region, min_ratio=0.3)
        ]
        if len(overlapping) < 3:
            return False
        region_area = max(1, region["w"] * region["h"])
        covered_area = 0
        informative_lines = 0
        for line in overlapping:
            overlap_w = min(line.x2, region["x"] + region["w"]) - max(line.x1, region["x"])
            overlap_h = min(line.y2, region["y"] + region["h"]) - max(line.y1, region["y"])
            if overlap_w <= 0 or overlap_h <= 0:
                continue
            covered_area += overlap_w * overlap_h
            if len(line.text.strip()) >= 3:
                informative_lines += 1
        return informative_lines >= 2 and covered_area / region_area >= 0.08

    def _build_answer_region(
        self,
        answer_lines: list[OCRLine],
        answer_components: list[dict],
        answer_block_regions: list[dict],
        diagram_regions: list[dict],
        prompt_region: dict,
        question_region: dict,
    ) -> dict:
        boxes: list[dict] = []
        if answer_lines:
            boxes.append(_region_from_bbox(_bbox_from_lines(answer_lines)))
        boxes.extend(answer_block_regions)
        boxes.extend(answer_components)
        if not boxes:
            fallback = self._build_answer_fallback_region(question_region, prompt_region, diagram_regions)
            if fallback is None:
                return {"question_no": question_region["question_no"], "x": 0, "y": 0, "w": 0, "h": 0}
            fallback["question_no"] = question_region["question_no"]
            return fallback
        merged = _merge_regions(boxes, pad=10)
        answer_box = _union_regions(merged)
        answer_box["question_no"] = question_region["question_no"]
        padded = _pad_region(answer_box, question_region, x_pad=16, y_pad=18, min_height=max(108, int(question_region["h"] * 0.18)))
        clipped = _clip_region(padded, question_region)
        if _iou(clipped, prompt_region) > 0.12:
            clipped["y"] = max(prompt_region["y"] + prompt_region["h"] + 8, clipped["y"])
            clipped["h"] = max(0, question_region["y"] + question_region["h"] - clipped["y"])
        return clipped

    def _build_answer_fallback_region(
        self,
        question_region: dict,
        prompt_region: dict,
        diagram_regions: list[dict],
    ) -> dict | None:
        top = max(question_region["y"], prompt_region["y"] + prompt_region["h"] + 12)
        bottom = question_region["y"] + question_region["h"]
        if bottom - top < 48:
            return None
        fallback = {
            "x": question_region["x"],
            "y": top,
            "w": question_region["w"],
            "h": bottom - top,
        }
        large_diagrams = [
            diagram
            for diagram in diagram_regions
            if diagram["y"] < fallback["y"] + fallback["h"]
            and diagram["y"] + diagram["h"] > fallback["y"]
            and diagram["h"] >= fallback["h"] * 0.28
            and diagram["w"] >= fallback["w"] * 0.22
        ]
        for diagram in sorted(large_diagrams, key=lambda item: item["w"] * item["h"], reverse=True):
            if diagram["x"] >= fallback["x"] + fallback["w"] * 0.58:
                fallback["w"] = max(0, diagram["x"] - fallback["x"] - 10)
                break
            if diagram["x"] + diagram["w"] <= fallback["x"] + fallback["w"] * 0.42:
                right_edge = fallback["x"] + fallback["w"]
                fallback["x"] = diagram["x"] + diagram["w"] + 10
                fallback["w"] = max(0, right_edge - fallback["x"])
                break
        return fallback if fallback["w"] > 0 and fallback["h"] > 0 else None

    def _build_prompt_blocks(self, lines: list[OCRLine]) -> list[tuple[int, int, int, int]]:
        if not lines:
            return []
        sorted_lines = sorted(lines, key=lambda item: (item.y1, item.x1))
        blocks: list[list[OCRLine]] = [[sorted_lines[0]]]
        median_height = sorted(line.height for line in sorted_lines)[len(sorted_lines) // 2]
        gap_limit = max(36, int(median_height * 2.2))
        for line in sorted_lines[1:]:
            previous = blocks[-1][-1]
            if line.y1 - previous.y2 <= gap_limit:
                blocks[-1].append(line)
            else:
                blocks.append([line])
        return [_bbox_from_lines(block) for block in blocks]

    def _save_overlay(self, image_path: str | Path, result: PartitionResult, output_path: str | Path) -> None:
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle(result.content_bbox, outline="#2E8B57", width=4)
        student = result.student_id_region
        draw.rectangle(
            (student["x"], student["y"], student["x"] + student["w"], student["y"] + student["h"]),
            outline="#1F77B4",
            width=4,
        )
        for partition in result.question_partitions:
            prompt = partition.prompt_region
            answer = partition.answer_region
            question = partition.question_region
            draw.rectangle(
                (question["x"], question["y"], question["x"] + question["w"], question["y"] + question["h"]),
                outline="#FFB000",
                width=2,
            )
            draw.rectangle(
                (prompt["x"], prompt["y"], prompt["x"] + prompt["w"], prompt["y"] + prompt["h"]),
                outline="#E67E22",
                width=3,
            )
            draw.rectangle(
                (answer["x"], answer["y"], answer["x"] + answer["w"], answer["y"] + answer["h"]),
                outline="#D62728",
                width=4,
            )
            for diagram in partition.diagram_regions:
                draw.rectangle(
                    (diagram["x"], diagram["y"], diagram["x"] + diagram["w"], diagram["y"] + diagram["h"]),
                    outline="#6A5ACD",
                    width=3,
                )
            draw.text((answer["x"] + 6, max(0, answer["y"] - 24)), f"Q{partition.question_no}", fill="#D62728")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


def _extract_lines_from_prediction(raw_output: dict) -> list[OCRLine]:
    polygons = raw_output.get("dt_polys") or []
    texts = raw_output.get("rec_texts") or []
    scores = raw_output.get("rec_scores") or []
    lines: list[OCRLine] = []
    for idx, polygon in enumerate(polygons):
        if idx >= len(texts):
            continue
        bbox = _bbox_from_poly(polygon)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        lines.append(
            OCRLine(
                text=str(texts[idx]).strip(),
                score=_safe_score(scores[idx] if idx < len(scores) else 1),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return lines


def _bbox_from_poly(poly) -> tuple[int, int, int, int] | None:
    if not isinstance(poly, list) or not poly:
        return None
    try:
        xs = [int(point[0]) for point in poly]
        ys = [int(point[1]) for point in poly]
    except (TypeError, ValueError, IndexError):
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_from_lines(lines: list[OCRLine]) -> tuple[int, int, int, int]:
    return (
        min(line.x1 for line in lines),
        min(line.y1 for line in lines),
        max(line.x2 for line in lines),
        max(line.y2 for line in lines),
    )


def _region_from_lines_or_fallback(lines: list[OCRLine], fallback: dict) -> dict:
    if lines:
        region = _region_from_bbox(_bbox_from_lines(lines))
        return _clip_region(region, fallback)
    return dict(fallback)


def _region_from_bbox(bbox: tuple[int, int, int, int]) -> dict:
    x1, y1, x2, y2 = bbox
    return {"x": x1, "y": y1, "w": max(0, x2 - x1), "h": max(0, y2 - y1)}


def _expand_bbox(
    bbox: tuple[int, int, int, int],
    limit_bbox: tuple[int, int, int, int],
    x_pad: int,
    y_pad: int,
) -> dict:
    left, top, right, bottom = bbox
    limit_left, limit_top, limit_right, limit_bottom = limit_bbox
    x1 = max(limit_left, left - x_pad)
    y1 = max(limit_top, top - y_pad)
    x2 = min(limit_right, right + x_pad)
    y2 = min(limit_bottom, bottom + y_pad)
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


def _parse_question_number(raw_value: str) -> int | None:
    stripped = raw_value.strip()
    if stripped.isdigit():
        return int(stripped)
    if stripped == "十":
        return 10
    if "十" in stripped:
        left, right = stripped.split("十", 1)
        tens = CHINESE_NUMERALS.get(left, 1 if not left else 0)
        ones = CHINESE_NUMERALS.get(right, 0)
        return tens * 10 + ones
    return CHINESE_NUMERALS.get(stripped)


def _safe_score(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _merge_regions(regions: list[dict], pad: int) -> list[dict]:
    if not regions:
        return []
    remaining = [dict(region) for region in regions]
    changed = True
    while changed:
        changed = False
        merged: list[dict] = []
        while remaining:
            current = remaining.pop(0)
            overlap_found = False
            for idx, other in enumerate(remaining):
                if _regions_touch(current, other, pad):
                    remaining[idx] = _union_regions([current, other])
                    overlap_found = True
                    changed = True
                    break
            if not overlap_found:
                merged.append(current)
        remaining = merged
    return remaining


def _regions_touch(a_region: dict, b_region: dict, pad: int) -> bool:
    return not (
        a_region["x"] + a_region["w"] + pad < b_region["x"]
        or b_region["x"] + b_region["w"] + pad < a_region["x"]
        or a_region["y"] + a_region["h"] + pad < b_region["y"]
        or b_region["y"] + b_region["h"] + pad < a_region["y"]
    )


def _union_regions(regions: list[dict]) -> dict:
    x1 = min(region["x"] for region in regions)
    y1 = min(region["y"] for region in regions)
    x2 = max(region["x"] + region["w"] for region in regions)
    y2 = max(region["y"] + region["h"] for region in regions)
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


def _clip_region(region: dict, outer: dict) -> dict:
    x1 = max(region["x"], outer["x"])
    y1 = max(region["y"], outer["y"])
    x2 = min(region["x"] + region["w"], outer["x"] + outer["w"])
    y2 = min(region["y"] + region["h"], outer["y"] + outer["h"])
    question_no = region.get("question_no", outer.get("question_no"))
    return {"question_no": question_no, "x": x1, "y": y1, "w": max(0, x2 - x1), "h": max(0, y2 - y1)}


def _pad_region(region: dict, outer: dict, x_pad: int, y_pad: int, min_height: int) -> dict:
    outer_bottom = outer["y"] + outer["h"]
    x1 = max(outer["x"], region["x"] - x_pad)
    y1 = max(outer["y"], region["y"] - y_pad)
    x2 = min(outer["x"] + outer["w"], region["x"] + region["w"] + x_pad)
    y2 = min(outer_bottom, region["y"] + region["h"] + y_pad)
    if y2 - y1 < min_height:
        extra = min_height - (y2 - y1)
        top_extra = extra // 2
        bottom_extra = extra - top_extra
        y1 = max(outer["y"], y1 - top_extra)
        y2 = min(outer_bottom, y2 + bottom_extra)
        if y2 - y1 < min_height:
            y1 = max(outer["y"], y2 - min_height)
    return {
        "question_no": region.get("question_no", outer.get("question_no")),
        "x": x1,
        "y": y1,
        "w": max(0, x2 - x1),
        "h": max(0, y2 - y1),
    }


def _iou(region_a: dict, region_b: dict) -> float:
    ax1, ay1, ax2, ay2 = region_a["x"], region_a["y"], region_a["x"] + region_a["w"], region_a["y"] + region_a["h"]
    bx1, by1, bx2, by2 = region_b["x"], region_b["y"], region_b["x"] + region_b["w"], region_b["y"] + region_b["h"]
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    intersection = inter_w * inter_h
    union = region_a["w"] * region_a["h"] + region_b["w"] * region_b["h"] - intersection
    return intersection / max(1, union)


def _line_overlaps_region(line: OCRLine, region: dict, min_ratio: float) -> bool:
    line_region = _region_from_bbox((line.x1, line.y1, line.x2, line.y2))
    ax1, ay1 = line_region["x"], line_region["y"]
    ax2, ay2 = ax1 + line_region["w"], ay1 + line_region["h"]
    bx1, by1 = region["x"], region["y"]
    bx2, by2 = bx1 + region["w"], by1 + region["h"]
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0 or inter_h <= 0:
        return False
    intersection = inter_w * inter_h
    return intersection / max(1, line_region["w"] * line_region["h"]) >= min_ratio
