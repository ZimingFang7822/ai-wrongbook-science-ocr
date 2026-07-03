import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageOps

from src.services.document_processing.image_preprocessor import detect_content_bbox


HEADER_KEYWORDS = ("姓名", "班级", "学校", "座位", "准考证", "考号", "日期", "等级")
STRONG_ANCHOR_PATTERNS = (
    re.compile(r"^\s*第?\s*(\d{1,3})\s*[\.、．:：](?!\d)\s*"),
    re.compile(r"^\s*(\d{1,3})\s*题"),
    re.compile(r"^\s*(\d{1,3})\s*\.\s*\(\d+分\)"),
    re.compile(r"^\s*(\d{1,3})\s*\(\d+分\)"),
    re.compile(r"^\s*例\s*(\d{1,3})[\.、．:]"),
)
WEAK_ANCHOR_PATTERNS = (
    re.compile(r"^\s*[（(]\s*(\d{1,3})\s*[)）]"),
    re.compile(r"^\s*[(（]\s*([一二三四五六七八九十]+)\s*[)）]"),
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
class PartitionResult:
    page_width: int
    page_height: int
    content_bbox: tuple[int, int, int, int]
    student_id_region: dict
    question_regions: list[dict]
    debug: dict

    def to_dict(self) -> dict:
        return {
            "page_width": self.page_width,
            "page_height": self.page_height,
            "content_bbox": list(self.content_bbox),
            "student_id_region": self.student_id_region,
            "question_regions": self.question_regions,
            "debug": self.debug,
        }


class OCRLineSource(Protocol):
    def extract_lines(self, image_path: str | Path) -> list[OCRLine]:
        ...


class PaddleOCRLineSource:
    def __init__(self, cache_dir: str | Path | None = None, language: str = "ch") -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.language = language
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
            self._ocr = PaddleOCR(
                lang=self.language,
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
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
    def __init__(self, ocr_source: OCRLineSource | None = None) -> None:
        self.ocr_source = ocr_source or PaddleOCRLineSource()

    def partition(
        self,
        image_path: str | Path,
        expected_question_nos: list[int] | None = None,
    ) -> PartitionResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        full_bbox = (0, 0, image.width, image.height)
        content_bbox = detect_content_bbox(image, padding=18) or full_bbox
        lines = self._filter_lines(self.ocr_source.extract_lines(path), image.size, content_bbox)
        student_region = self._detect_student_region(lines, image.size, content_bbox)
        anchors = self._select_anchors(lines, content_bbox, expected_question_nos)
        column_bands = self._build_column_bands(anchors, content_bbox)
        anchors = self._assign_columns(anchors, column_bands)
        region_top = max(content_bbox[1], student_region["y"] + student_region["h"] + 12)
        anchors = self._inject_missing_prefix_anchors(
            anchors,
            lines,
            expected_question_nos or [],
            region_top,
            content_bbox[0],
        )
        question_regions = self._build_question_regions(
            lines=lines,
            anchors=anchors,
            expected_question_nos=expected_question_nos or [],
            student_region=student_region,
            content_bbox=content_bbox,
            column_bands=column_bands,
        )
        debug = {
            "line_count": len(lines),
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
        content_left, content_top, content_right, content_bottom = content_bbox
        filtered: list[OCRLine] = []
        for line in lines:
            if line.width <= 0 or line.height <= 0:
                continue
            if line.width >= width * 0.98 and line.height >= height * 0.2:
                continue
            if line.score < 0.2:
                continue
            overlap_w = min(line.x2, content_right) - max(line.x1, content_left)
            overlap_h = min(line.y2, content_bottom) - max(line.y1, content_top)
            if overlap_w <= 0 or overlap_h <= 0:
                continue
            filtered.append(line)
        filtered.sort(key=lambda item: (item.y1, item.x1))
        return filtered

    def _detect_student_region(
        self,
        lines: list[OCRLine],
        image_size: tuple[int, int],
        content_bbox: tuple[int, int, int, int],
    ) -> dict:
        _, image_height = image_size
        content_left, content_top, content_right, content_bottom = content_bbox
        top_limit = content_top + int((content_bottom - content_top) * 0.2)
        header_lines = [
            line for line in lines if line.y1 <= top_limit and any(keyword in line.text for keyword in HEADER_KEYWORDS)
        ]
        if header_lines:
            return _expand_bbox(_bbox_from_lines(header_lines), content_bbox, x_pad=18, y_pad=14)
        fallback_height = max(72, int((content_bottom - content_top) * 0.08))
        return {
            "x": content_left,
            "y": content_top,
            "w": content_right - content_left,
            "h": min(fallback_height, image_height - content_top),
        }

    def _select_anchors(
        self,
        lines: list[OCRLine],
        content_bbox: tuple[int, int, int, int],
        expected_question_nos: list[int] | None,
    ) -> list[AnchorCandidate]:
        content_left, _, content_right, _ = content_bbox
        content_width = max(1, content_right - content_left)
        expected_set = {int(item) for item in expected_question_nos or []}
        strong_matches: list[AnchorCandidate] = []
        weak_matches: list[AnchorCandidate] = []
        for line in lines:
            parsed = self._parse_anchor(line.text, strong_only=True)
            if parsed is not None:
                question_no, source = parsed
                x_limit = 0.92 if expected_set else 0.55
                if line.x1 > content_left + int(content_width * x_limit):
                    continue
                strong_matches.append(AnchorCandidate(question_no, line, strength=2, source=source))
                continue
            parsed = self._parse_anchor(line.text, strong_only=False)
            if parsed is None:
                continue
            question_no, source = parsed
            if expected_set and question_no not in expected_set:
                continue
            if line.x1 > content_left + int(content_width * 0.2):
                continue
            weak_matches.append(AnchorCandidate(question_no, line, strength=1, source=source))

        selected = strong_matches or weak_matches
        if expected_set and len({item.question_no for item in selected}) < min(2, len(expected_set)):
            supplemental = [item for item in weak_matches if item.question_no not in {x.question_no for x in selected}]
            selected = selected + supplemental
        deduped = self._dedupe_anchors(selected)
        return deduped

    def _parse_anchor(self, text: str, strong_only: bool) -> tuple[int, str] | None:
        stripped = text.strip()
        for pattern in STRONG_ANCHOR_PATTERNS:
            match = pattern.match(stripped)
            if match:
                return int(match.group(1)), pattern.pattern
        if strong_only:
            return None
        for pattern in WEAK_ANCHOR_PATTERNS:
            match = pattern.match(stripped)
            if match:
                question_no = _parse_question_number(match.group(1))
                if question_no is not None:
                    return question_no, pattern.pattern
        return None

    def _dedupe_anchors(self, anchors: list[AnchorCandidate]) -> list[AnchorCandidate]:
        best_by_question: dict[int, AnchorCandidate] = {}
        for anchor in sorted(anchors, key=lambda item: (item.question_no, -item.strength, item.y1, item.x1)):
            current = best_by_question.get(anchor.question_no)
            if current is None:
                best_by_question[anchor.question_no] = anchor
                continue
            current_left_bias = current.x1 + current.y1 * 0.01
            new_left_bias = anchor.x1 + anchor.y1 * 0.01
            if anchor.strength > current.strength or new_left_bias < current_left_bias:
                best_by_question[anchor.question_no] = anchor
        return sorted(best_by_question.values(), key=lambda item: (item.y1, item.x1, item.question_no))

    def _build_column_bands(
        self,
        anchors: list[AnchorCandidate],
        content_bbox: tuple[int, int, int, int],
    ) -> list[tuple[int, int]]:
        content_left, _, content_right, _ = content_bbox
        if not anchors:
            return [(content_left, content_right)]
        content_width = max(1, content_right - content_left)
        clusters: list[list[AnchorCandidate]] = []
        for anchor in sorted(anchors, key=lambda item: item.x1):
            if not clusters:
                clusters.append([anchor])
                continue
            cluster_center = sum(item.x1 for item in clusters[-1]) / len(clusters[-1])
            if abs(anchor.x1 - cluster_center) <= content_width * 0.18:
                clusters[-1].append(anchor)
            else:
                clusters.append([anchor])
        bands: list[tuple[int, int]] = []
        for idx, cluster in enumerate(clusters):
            cluster_left = max(content_left, min(item.x1 for item in cluster) - 24)
            cluster_right = min(content_right, max(item.line.x2 for item in cluster) + int(content_width * 0.2))
            if idx < len(clusters) - 1:
                next_left = min(item.x1 for item in clusters[idx + 1]) - 18
                cluster_right = min(cluster_right, int((cluster_right + next_left) / 2))
            if bands:
                cluster_left = max(cluster_left, bands[-1][1] + 1)
            bands.append((cluster_left, max(cluster_left + 1, cluster_right)))
        if bands[-1][1] < content_right:
            bands[-1] = (bands[-1][0], content_right)
        return bands

    def _assign_columns(
        self,
        anchors: list[AnchorCandidate],
        column_bands: list[tuple[int, int]],
    ) -> list[AnchorCandidate]:
        assigned: list[AnchorCandidate] = []
        for anchor in anchors:
            column_index = 0
            for idx, (left, right) in enumerate(column_bands):
                if left <= anchor.line.center_x <= right:
                    column_index = idx
                    break
            anchor.column_index = column_index
            assigned.append(anchor)
        return assigned

    def _build_question_regions(
        self,
        lines: list[OCRLine],
        anchors: list[AnchorCandidate],
        expected_question_nos: list[int],
        student_region: dict,
        content_bbox: tuple[int, int, int, int],
        column_bands: list[tuple[int, int]],
    ) -> list[dict]:
        content_left, content_top, content_right, content_bottom = content_bbox
        if not anchors:
            return []
        region_top = max(content_top, student_region["y"] + student_region["h"] + 12)
        anchors_by_column: dict[int, list[AnchorCandidate]] = {}
        for anchor in anchors:
            anchors_by_column.setdefault(anchor.column_index, []).append(anchor)
        for items in anchors_by_column.values():
            items.sort(key=lambda item: item.y1)

        regions: list[dict] = []
        expected_set = {int(item) for item in expected_question_nos}
        for anchor in sorted(anchors, key=lambda item: (item.question_no, item.y1, item.x1)):
            if expected_set and anchor.question_no not in expected_set:
                continue
            column_anchors = anchors_by_column[anchor.column_index]
            next_anchor = self._next_anchor_in_column(anchor, column_anchors)
            start_y = anchor.y1 - max(12, int(anchor.line.height * 0.35))
            if anchor.synthetic:
                start_y = max(region_top, start_y)
            else:
                start_y = max(content_top, start_y)
            if next_anchor is None:
                end_y = content_bottom
            else:
                gap = max(36, int((next_anchor.y1 - anchor.y2) * 0.5))
                end_y = max(start_y + 64, next_anchor.y1 - gap)
            column_left, column_right = column_bands[anchor.column_index]
            region_lines = [
                line
                for line in lines
                if line.center_x >= column_left
                and line.center_x <= column_right
                and line.y2 >= start_y
                and line.y1 <= end_y
            ]
            if region_lines:
                left = min(line.x1 for line in region_lines)
                right = max(line.x2 for line in region_lines)
                bottom = max(line.y2 for line in region_lines)
            else:
                left = anchor.x1
                right = min(content_right, anchor.line.x2 + 240)
                bottom = min(content_bottom, end_y)
            x1 = max(column_left, left - 18)
            x2 = min(column_right, right + 18)
            y1 = start_y
            y2 = min(content_bottom, max(bottom + 14, start_y + 60))
            region = {"question_no": anchor.question_no, "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
            if region["w"] > 0 and region["h"] > 0:
                regions.append(region)
        regions.sort(key=lambda item: int(item["question_no"]))
        return regions

    def _inject_missing_prefix_anchors(
        self,
        anchors: list[AnchorCandidate],
        lines: list[OCRLine],
        expected_question_nos: list[int],
        region_top: int,
        content_left: int,
    ) -> list[AnchorCandidate]:
        if not expected_question_nos or not anchors:
            return anchors
        detected_nos = {anchor.question_no for anchor in anchors}
        first_expected = min(expected_question_nos)
        first_anchor = min(anchors, key=lambda item: (item.y1, item.x1))
        if first_anchor.question_no <= first_expected:
            return anchors
        missing_prefix = [question_no for question_no in expected_question_nos if question_no < first_anchor.question_no]
        if not missing_prefix:
            return anchors
        prefix_lines = [
            line
            for line in lines
            if line.y2 >= region_top and line.y1 < first_anchor.y1 and line.center_x <= first_anchor.line.center_x + 80
        ]
        if prefix_lines:
            synthetic_line = OCRLine(
                text=f"{missing_prefix[0]}.",
                score=1,
                x1=min(line.x1 for line in prefix_lines),
                y1=min(line.y1 for line in prefix_lines),
                x2=max(line.x2 for line in prefix_lines),
                y2=min(first_anchor.y1 - 18, max(line.y2 for line in prefix_lines)),
            )
        else:
            synthetic_line = OCRLine(
                text=f"{missing_prefix[0]}.",
                score=1,
                x1=content_left,
                y1=region_top,
                x2=content_left + 140,
                y2=min(first_anchor.y1 - 18, region_top + 36),
            )
        anchors = anchors + [
            AnchorCandidate(
                question_no=missing_prefix[0],
                line=synthetic_line,
                strength=0,
                source="synthetic_prefix",
                synthetic=True,
                column_index=first_anchor.column_index,
            )
        ]
        return sorted(anchors, key=lambda item: (item.y1, item.x1, item.question_no))

    def _next_anchor_in_column(self, anchor: AnchorCandidate, anchors: list[AnchorCandidate]) -> AnchorCandidate | None:
        for candidate in anchors:
            if candidate.y1 > anchor.y1:
                return candidate
        return None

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
        for region in result.question_regions:
            x1 = region["x"]
            y1 = region["y"]
            x2 = region["x"] + region["w"]
            y2 = region["y"] + region["h"]
            draw.rectangle((x1, y1, x2, y2), outline="#D62728", width=4)
            draw.text((x1 + 6, max(0, y1 - 22)), f"Q{region['question_no']}", fill="#D62728")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


def _extract_lines_from_prediction(raw_output: dict) -> list[OCRLine]:
    polys = raw_output.get("dt_polys") or []
    texts = raw_output.get("rec_texts") or []
    scores = raw_output.get("rec_scores") or []
    lines: list[OCRLine] = []
    for idx, poly in enumerate(polys):
        if idx >= len(texts):
            continue
        bbox = _bbox_from_poly(poly)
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
    total = 0
    if stripped == "十":
        return 10
    if "十" in stripped:
        parts = stripped.split("十", 1)
        tens = CHINESE_NUMERALS.get(parts[0], 1 if not parts[0] else 0)
        ones = CHINESE_NUMERALS.get(parts[1], 0)
        total = tens * 10 + ones
    else:
        total = CHINESE_NUMERALS.get(stripped, 0)
    return total or None


def _safe_score(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
