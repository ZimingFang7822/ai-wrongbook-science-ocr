import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.services.document_processing.auto_partition import HybridPartitionDetector, OCRLine, PartitionResult
from src.services.document_processing.image_preprocessor import detect_content_bbox
from src.services.document_processing.region_cropper import save_crop
from src.services.ocr.base import OCRAdapter
from src.services.ocr.paddle_vl_ocr import PaddleOCRVLAdapter
from src.services.ocr.routing import (
    ROUTE_WHOLE_VL,
    ROUTE_YOLO_BLOCK_VL,
    classify_line,
    decide_structured_ocr_route,
    decide_structured_ocr_route_from_image,
)
from src.services.ocr.science_postprocess import infer_subject, normalize_science_text


QUESTION_NO_RE = re.compile(r"^\s*((?:\u7b2c)?\s*\d{1,3}\s*[\.\u3001\uFF0E\u9898:]?)")
SUBQUESTION_RE = re.compile(r"^\s*[\(\uFF08]?\s*(\d{1,2}|[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341])\s*[\)\uFF09\.\u3001]")
OPTION_RE = re.compile(r"^\s*([A-D])[\.\u3001:\)\uFF09]")
OPTION_BOX_RE = re.compile(r"^\s*[【\[]?([A-D])[】\]]")
SECTION_TITLE_RE = re.compile(r"^\s*[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341]+[\u3001\.\uFF0E]")
ANALYSIS_RE = re.compile(r"^\s*(?:\u89e3\u6790|\u5206\u6790|\u601d\u8def|\u70b9\u8bc4)[:\uFF1A]")
ANSWER_RE = re.compile(r"^\s*(?:\u7b54\u6848|\u7b54|\u89e3|\u8bc1\u660e|\u7531\u6b64\u5f97|\u6545)[:\uFF1A]?")
BLANK_RE = re.compile(r"[_\uFF3F]{2,}|[\(\uFF08]\s*[\)\uFF09]|\u25a1+")

PHYSICS_KEYWORDS = (
    "\u7535\u8def",
    "\u7535\u538b",
    "\u7535\u6d41",
    "\u53d7\u529b",
    "\u901f\u5ea6",
    "\u52a0\u901f\u5ea6",
    "\u4f4d\u79fb",
    "\u529f\u7387",
    "\u7126\u8033",
    "\u725b\u987f",
    "\u6b27\u59c6",
    "\u4f0f\u7279",
)
CHEMISTRY_KEYWORDS = (
    "\u5316\u5b66",
    "\u53cd\u5e94",
    "\u79bb\u5b50",
    "\u6eb6\u6db2",
    "\u9178",
    "\u78b1",
    "\u76d0",
    "\u6c89\u6dc0",
    "\u5206\u5b50",
    "\u539f\u5b50",
    "\u50ac\u5316",
    "\u71c3\u70e7",
)
FORMULA_SIGNS = set("=+-*/×÷()[]{}<>≤≥^_:.√∑∫→←↔")
TEXT_LAYOUT_LABELS = {"title", "plain text", "isolate_formula", "formula_caption"}
REGION_COLORS = {
    "page_header": "#1f77b4",
    "section_title": "#0f766e",
    "question_no": "#d97706",
    "stem": "#2563eb",
    "sub_question": "#7c3aed",
    "option": "#4f46e5",
    "blank": "#64748b",
    "formula": "#dc2626",
    "table": "#0891b2",
    "figure": "#059669",
    "chart": "#16a34a",
    "answer": "#b91c1c",
    "analysis": "#9333ea",
    "marking": "#ef4444",
    "sidebar": "#6b7280",
}


@dataclass(slots=True)
class StructuredElement:
    element_id: str
    page_id: int
    type: str
    subtype: str
    subject_type: str
    content_type: str
    bbox: list[int]
    reading_order: int
    parent_question_id: str | None
    ocr_text: str
    latex: str | None
    confidence: float
    risk_flags: list[str]
    image_patch: str | None
    need_human_check: bool
    source: str
    column_index: int | None = None
    metadata: dict | None = None

    def to_dict(self) -> dict:
        return {
            "element_id": self.element_id,
            "page_id": self.page_id,
            "type": self.type,
            "subtype": self.subtype,
            "subject_type": self.subject_type,
            "content_type": self.content_type,
            "bbox": self.bbox,
            "reading_order": self.reading_order,
            "parent_question_id": self.parent_question_id,
            "ocr_text": self.ocr_text,
            "latex": self.latex,
            "confidence": self.confidence,
            "risk_flags": self.risk_flags,
            "image_patch": self.image_patch,
            "need_human_check": self.need_human_check,
            "source": self.source,
            "column_index": self.column_index,
            "metadata": self.metadata or {},
        }


class UnifiedScienceOCRProcessor:
    def __init__(
        self,
        partition_detector: HybridPartitionDetector,
        line_source,
        ocr_adapter: OCRAdapter | None = None,
        review_confidence: float = 0.75,
        project_root: str | Path | None = None,
    ) -> None:
        self.partition_detector = partition_detector
        self.line_source = line_source
        self.ocr_adapter = ocr_adapter
        self.review_confidence = review_confidence
        self.project_root = Path(project_root) if project_root is not None else None

    def run(
        self,
        scan_path: str | Path,
        expected_question_nos: list[int] | None = None,
        subject_hint: str = "unknown",
        save_artifacts: bool = True,
        output_dir: str | Path | None = None,
    ) -> dict:
        path = Path(scan_path)
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        preliminary_content_bbox = detect_content_bbox(image, padding=18) or (0, 0, image.width, image.height)
        preliminary_routing = decide_structured_ocr_route_from_image(
            general_engine=self._general_ocr_engine(),
            image_path=path,
        )
        artifacts_root = self._artifacts_root(path, save_artifacts, output_dir)
        if artifacts_root is not None:
            artifacts_root.mkdir(parents=True, exist_ok=True)

        # ── 行级 OCR + 分区（不再短路预路由，总是走三路决策）──
        preliminary_lines = self._filter_lines(self.line_source.extract_lines(path), preliminary_content_bbox)
        result = self.partition_detector.partition(path, expected_question_nos=expected_question_nos)
        lines = self._filter_lines(preliminary_lines, result.content_bbox)
        layout_blocks = result.debug.get("layout_blocks", [])

        routing = decide_structured_ocr_route(
            general_engine=self._general_ocr_engine(),
            lines=lines,
            content_bbox=result.content_bbox,
            question_partition_count=len(result.question_partitions),
            anchor_count=int(result.debug.get("anchor_count", 0)),
            layout_blocks=layout_blocks,
            preliminary_route_mode=preliminary_routing.route_mode,
        )

        # ── 三路路由：全图VL / YOLO+VL块级 / 结构化OCR ──
        if routing.route_mode == ROUTE_WHOLE_VL:
            return self._run_direct_vl_page(
                path=path,
                content_bbox=result.content_bbox,
                page_width=result.page_width,
                page_height=result.page_height,
                lines=lines,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                routing=routing,
            )

        if routing.route_mode == ROUTE_YOLO_BLOCK_VL:
            return self._run_yolo_block_vl(
                path=path,
                result=result,
                lines=lines,
                layout_blocks=layout_blocks,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                routing=routing,
            )

        # ROUTE_STRUCTURED_OCR: 继续走结构化分区路径

        elements = self._build_elements(
            path=path,
            result=result,
            lines=lines,
            layout_blocks=layout_blocks,
            subject_hint=subject_hint,
            artifacts_root=artifacts_root,
        )
        ordered = self._assign_reading_order(elements)

        question_bboxes = [
            {
                "question_id": f"Q{item.question_no}",
                "question_no": item.question_no,
                "bbox": self._region_bbox(item.question_region),
                "prompt_bbox": self._region_bbox(item.prompt_region),
                "answer_bbox": self._region_bbox(item.answer_region),
            }
            for item in result.question_partitions
        ]
        page_payload = {
            "page_id": 1,
            "page_width": result.page_width,
            "page_height": result.page_height,
            "content_bbox": list(result.content_bbox),
            "column_bands": result.debug.get("column_bands", []),
            "question_bboxes": question_bboxes,
            "elements": [item.to_dict() for item in ordered],
            "element_count": len(ordered),
            "element_type_counts": dict(Counter(item.type for item in ordered)),
        }
        payload = {
            "document_type": "science_exam_ocr",
            "scan_path": str(path),
            "subject_type": self._normalize_subject(subject_hint),
            "page_count": 1,
            "pages": [page_payload],
            "page_id": 1,
            "page_width": result.page_width,
            "page_height": result.page_height,
            "content_bbox": list(result.content_bbox),
            "question_bboxes": question_bboxes,
            "elements": page_payload["elements"],
            "element_count": page_payload["element_count"],
            "element_type_counts": page_payload["element_type_counts"],
            "layout_debug": {
                "anchor_count": result.debug.get("anchor_count", 0),
                "column_bands": result.debug.get("column_bands", []),
                "missing_question_nos": result.debug.get("missing_question_nos", []),
                "routing": routing.metrics,
            },
        }

        artifacts: dict[str, str] = {}
        if artifacts_root is not None:
            json_path = artifacts_root / f"{path.stem}_structured_ocr.json"
            overlay_path = artifacts_root / f"{path.stem}_structured_ocr_overlay.png"
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self._save_overlay(path, ordered, overlay_path)
            artifacts["json_path"] = str(json_path)
            artifacts["overlay_path"] = str(overlay_path)
            artifacts["patch_dir"] = str(artifacts_root / "patches")
        payload["artifacts"] = artifacts
        return payload

    def _general_ocr_engine(self) -> str | None:
        if self.ocr_adapter is None:
            return None
        general_adapter = getattr(self.ocr_adapter, "general", None)
        if general_adapter is not None:
            return getattr(general_adapter, "mode", None)
        return getattr(self.ocr_adapter, "mode", None)

    def _resolve_direct_vl_adapter(self) -> PaddleOCRVLAdapter | None:
        if self.ocr_adapter is None:
            return None
        general_adapter = getattr(self.ocr_adapter, "general", None)
        if isinstance(general_adapter, PaddleOCRVLAdapter):
            return general_adapter
        if isinstance(self.ocr_adapter, PaddleOCRVLAdapter):
            return self.ocr_adapter
        return None

    def _is_direct_vl_image_label(self, label: str) -> bool:
        normalized = label.strip().lower().replace("_", " ")
        return any(token in normalized for token in ("image", "figure", "chart", "table"))

    def _run_direct_vl_page(
        self,
        path: Path,
        content_bbox: tuple[int, int, int, int],
        page_width: int,
        page_height: int,
        lines: list[OCRLine],
        subject_hint: str,
        artifacts_root: Path | None,
        routing,
    ) -> dict:
        vl_adapter = self._resolve_direct_vl_adapter()
        if vl_adapter is None:
            raise RuntimeError("direct VL page routing was selected, but no VL adapter is available.")

        raw = vl_adapter.predict_page_layout(path)
        page_data = raw.get("res", raw) if isinstance(raw, dict) else {}
        # block_order=None 表示该块不属于主文档阅读流（如页码、页脚），
        # 排序时将它们排到最后；block_id 全程有值，作为次要排序键。
        parsing_rows = sorted(
            page_data.get("parsing_res_list", []),
            key=lambda item: (
                item.get("block_order") if item.get("block_order") is not None else float("inf"),
                item.get("block_id") if item.get("block_id") is not None else 0,
            ),
        )
        # ── 预先收集手写行（PaddleOCR 行级检测中 classify_line == "answer"）──
        handwriting_lines = [
            line for line in lines if classify_line(line) == "answer"
        ]

        elements: list[StructuredElement] = []
        subject = self._normalize_subject(subject_hint)
        # 记录已被手写行覆盖的 VL 块索引，避免重复追加独立手写元素
        covered_line_indices: set[int] = set()

        for index, row in enumerate(parsing_rows, start=1):
            block_content = str(row.get("block_content", "")).strip()
            bbox = row.get("block_bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            # YOLO 已把图表作为图片保留时，不再输出 VL 从图中读取的文字。
            if self._bbox_overlaps_any(bbox, image_regions):
                continue
            x1, y1, x2, y2 = [int(value) for value in bbox]
            label = str(row.get("block_label") or "text")
            if self._is_direct_vl_image_label(label):
                element_type = "table" if "table" in label.lower() else "figure"
                elements.append(StructuredElement(
                    element_id=f"P{index}",
                    page_id=1,
                    type=element_type,
                    subtype=f"direct_vl_{label}",
                    subject_type=subject,
                    content_type="image",
                    bbox=[x1, y1, x2, y2],
                    reading_order=int(row["block_order"]) if row.get("block_order") is not None else index,
                    parent_question_id=None,
                    ocr_text="",
                    latex=None,
                    confidence=0.8,
                    risk_flags=["direct_vl_page_image"],
                    image_patch=self._save_patch(path, self._bbox_to_region([x1, y1, x2, y2]), artifacts_root, prefix=element_type),
                    need_human_check=False,
                    source="direct_vl_page",
                    metadata={
                        "block_id": row.get("block_id"),
                        "group_id": row.get("group_id"),
                        "polygon": row.get("block_polygon_points"),
                        "layout_label": label,
                    },
                ))
                continue
            if not block_content:
                continue

            # 检查该 VL 块是否包含手写行
            vl_bbox = [x1, y1, x2, y2]
            matched_hw_lines: list[OCRLine] = []
            for li, hw_line in enumerate(handwriting_lines):
                ratio = self._intersection_ratio(
                    [hw_line.x1, hw_line.y1, hw_line.x2, hw_line.y2],
                    vl_bbox,
                )
                if ratio >= 0.3:
                    matched_hw_lines.append(hw_line)
                    covered_line_indices.add(li)

            if matched_hw_lines:
                # VL 块包含手写 → 转为 answer 类型，保留 VL 的 bbox 和 OCR 文本
                elements.append(StructuredElement(
                    element_id=f"P{index}",
                    page_id=1,
                    type="answer",
                    subtype="handwritten_block",
                    subject_type=subject,
                    content_type="text",
                    bbox=vl_bbox,
                    reading_order=int(row["block_order"]) if row.get("block_order") is not None else index,
                    parent_question_id=None,
                    ocr_text=block_content,
                    latex=None,
                    confidence=0.8,
                    risk_flags=["direct_vl_handwriting_block"],
                    image_patch=None,
                    need_human_check=False,
                    source="direct_vl_page",
                    metadata={
                        "block_id": row.get("block_id"),
                        "group_id": row.get("group_id"),
                        "polygon": row.get("block_polygon_points"),
                        "handwriting_line_count": len(matched_hw_lines),
                    },
                ))
            else:
                elements.append(StructuredElement(
                    element_id=f"P{index}",
                    page_id=1,
                    type="page_block",
                    subtype=label,
                    subject_type=subject,
                    content_type="text",
                    bbox=vl_bbox,
                    # block_order=None 的辅助块（页码/页脚）用 index 作为 reading_order
                    reading_order=int(row["block_order"]) if row.get("block_order") is not None else index,
                    parent_question_id=None,
                    ocr_text=block_content,
                    latex=None,
                    confidence=0.8,
                    risk_flags=["direct_vl_page"],
                    image_patch=None,
                    need_human_check=False,
                    source="direct_vl_page",
                    metadata={
                        "block_id": row.get("block_id"),
                        "group_id": row.get("group_id"),
                        "polygon": row.get("block_polygon_points"),
                    },
                ))

        # 未被任何 VL 块覆盖的手写行，仍然单独创建 answer 元素
        for li, hw_line in enumerate(handwriting_lines):
            if li in covered_line_indices:
                continue
            annotation = self._make_text_element(
                path=path,
                line=hw_line,
                element_type="answer",
                subtype="handwritten_line",
                parent_question_id=None,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                extra_risk_flags=["direct_vl_handwriting_annotation"],
                metadata=self._append_semantic_tags(None, "answer", "handwriting"),
            )
            annotation.element_id = f"P{len(elements) + 1}"
            annotation.reading_order = len(elements) + 1
            elements.append(annotation)

        # 全图 VL 仍以页面块为主；YOLO 图表块额外以图片元素保留，避免图表丢失。
        elements.extend(
            self._build_image_region_elements(
                path=path,
                regions=image_regions,
                result=result,
                lines=[],
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                source="direct_vl_yolo_supplement",
            )
        )
        elements = self._assign_reading_order(elements)

        payload = {
            "document_type": "vl_page_ocr",
            "scan_path": str(path),
            "subject_type": subject,
            "page_count": 1,
            "pages": [{
                "page_id": 1,
                "page_width": page_data.get("width", result.page_width),
                "page_height": page_data.get("height", result.page_height),
                "content_bbox": list(result.content_bbox),
                "column_bands": [],
                "question_bboxes": [],
                "elements": [item.to_dict() for item in elements],
                "element_count": len(elements),
                "element_type_counts": dict(Counter(item.type for item in elements)),
            }],
            "page_id": 1,
            "page_width": page_data.get("width", result.page_width),
            "page_height": page_data.get("height", result.page_height),
            "content_bbox": list(result.content_bbox),
            "question_bboxes": [],
            "elements": [item.to_dict() for item in elements],
            "element_count": len(elements),
            "element_type_counts": dict(Counter(item.type for item in elements)),
            "layout_debug": {
                "anchor_count": 0,
                "column_bands": [],
                "missing_question_nos": [],
                "routing": {
                    **routing.metrics,
                    "reason": routing.reason,
                },
            },
            "routing_mode": "direct_vl_page",
        }

        artifacts: dict[str, str] = {}
        if artifacts_root is not None:
            json_path = artifacts_root / f"{path.stem}_structured_ocr.json"
            overlay_path = artifacts_root / f"{path.stem}_structured_ocr_overlay.png"
            raw_json_path = artifacts_root / f"{path.stem}_vl_raw.json"
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            raw_json_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            self._save_overlay(path, elements, overlay_path)
            artifacts["json_path"] = str(json_path)
            artifacts["overlay_path"] = str(overlay_path)
            artifacts["raw_vl_json_path"] = str(raw_json_path)
        payload["artifacts"] = artifacts
        return payload

    def _run_yolo_block_vl(
        self,
        path: Path,
        result: PartitionResult,
        lines: list[OCRLine],
        layout_blocks: list[dict],
        subject_hint: str,
        artifacts_root: Path | None,
        routing,
    ) -> dict:
        """YOLO 分区 + 块级 VL 识别路径。

        对每个 YOLO 布局块裁剪后跑 VL 识别，图表块保存为图片，
        文本块用行级OCR分类为印刷体/手写体。
        """
        vl_adapter = self._resolve_direct_vl_adapter()
        if vl_adapter is None:
            raise RuntimeError("yolo_block_vl routing was selected, but no VL adapter is available.")

        subject = self._normalize_subject(subject_hint)
        elements: list[StructuredElement] = []
        image_block_bboxes = [
            block["bbox"] for block in layout_blocks if self._is_image_layout_block(block)
        ]

        for index, block in enumerate(layout_blocks, start=1):
            label = str(block.get("label", "text"))
            original_layout_label = label
            bbox = block["bbox"]
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # 图表块 → 保存裁剪图片
            if (
                label in DIAGRAM_BLOCK_LABELS or label.startswith("figure") or label.startswith("table")
            ) and not self._is_text_like_layout_block(bbox, lines):
                region = self._bbox_to_region(bbox)
                image_patch = self._save_patch(path, region, artifacts_root, prefix=f"figure_{index}")
                elements.append(StructuredElement(
                    element_id=f"P{index}",
                    page_id=1,
                    type="figure" if not label.startswith("table") else "table",
                    subtype=f"layout_{label}",
                    subject_type=subject,
                    content_type="image",
                    bbox=[x1, y1, x2, y2],
                    reading_order=index,
                    parent_question_id=None,
                    ocr_text="",
                    latex=None,
                    confidence=round(float(block.get("score", 0.7)), 4),
                    risk_flags=["yolo_block_vl"],
                    image_patch=image_patch,
                    need_human_check=True,
                    source="yolo_block_vl",
                    metadata={"layout_label": label},
                ))
                continue

            reclassified_figure = (
                label in DIAGRAM_BLOCK_LABELS or label.startswith("figure") or label.startswith("table")
            )
            if reclassified_figure:
                # The layout detector sometimes calls a dense handwritten
                # solution a figure.  Keep its original label in metadata for
                # diagnostics, but send it through text OCR instead of
                # producing an image that overlaps the same writing.
                label = "plain text"

            # 文本块 → 裁剪 + VL 识别
            region = self._bbox_to_region(bbox)
            image_patch = self._save_patch(path, region, artifacts_root, prefix=f"blk_{index}")

            # 用 VL 识别裁剪块
            ocr_text = ""
            try:
                if image_patch is not None:
                    vl_result = vl_adapter.recognize(image_patch, {"question_type": "text"})
                    ocr_text = vl_result.resolved_text()
            except RuntimeError:
                ocr_text = ""

            # 用行级OCR分类
            overlapping = [
                line for line in lines
                if self._intersection_ratio([line.x1, line.y1, line.x2, line.y2], bbox) >= 0.3
            ]
            hw_count = sum(1 for line in overlapping if classify_line(line) == "answer")
            classification = "answer" if hw_count > len(overlapping) / 2 else "prompt"

            elements.append(StructuredElement(
                element_id=f"P{index}",
                page_id=1,
                type="page_block",
                subtype=label,
                subject_type=subject,
                content_type="text",
                bbox=[x1, y1, x2, y2],
                reading_order=index,
                parent_question_id=None,
                ocr_text=ocr_text,
                latex=None,
                confidence=round(float(block.get("score", 0.7)), 4),
                risk_flags=["yolo_block_vl"],
                image_patch=image_patch,
                need_human_check=False,
                source="yolo_block_vl",
                metadata={
                    "layout_label": original_layout_label,
                    "reclassified_from_layout_figure": reclassified_figure,
                    "classification": classification,
                    "line_count": len(overlapping),
                    "handwriting_count": hw_count,
                },
            ))

        # A text layout block may contain both the printed question and a
        # student's writing.  Keep the block OCR for its complete content,
        # then add concise line-level answer annotations so downstream
        # consumers can distinguish the student's response from the prompt.
        # This is deliberately independent of language and subject.
        existing_answer_keys: set[tuple] = set()
        for line in sorted(lines, key=self._line_sort_key):
            if classify_line(line) != "answer":
                continue
            key = self._line_key(line)
            if key in existing_answer_keys:
                continue
            existing_answer_keys.add(key)
            elements.append(self._make_text_element(
                path=path,
                line=line,
                element_type="answer",
                subtype="handwritten_line",
                parent_question_id=None,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                extra_risk_flags=["yolo_block_vl_handwriting_annotation"],
                metadata=self._append_semantic_tags(None, "answer", "handwriting"),
            ))

        ordered = self._assign_reading_order(elements)
        page_payload = {
            "page_id": 1,
            "page_width": result.page_width,
            "page_height": result.page_height,
            "content_bbox": list(result.content_bbox),
            "column_bands": [],
            "question_bboxes": [],
            "elements": [item.to_dict() for item in ordered],
            "element_count": len(ordered),
            "element_type_counts": dict(Counter(item.type for item in ordered)),
        }
        payload = {
            "document_type": "yolo_block_vl_ocr",
            "scan_path": str(path),
            "subject_type": subject,
            "page_count": 1,
            "pages": [page_payload],
            "page_id": 1,
            "page_width": result.page_width,
            "page_height": result.page_height,
            "content_bbox": list(result.content_bbox),
            "question_bboxes": [],
            "elements": page_payload["elements"],
            "element_count": page_payload["element_count"],
            "element_type_counts": page_payload["element_type_counts"],
            "layout_debug": {
                "anchor_count": result.debug.get("anchor_count", 0),
                "column_bands": [],
                "missing_question_nos": [],
                "routing": {
                    **routing.metrics,
                    "reason": routing.reason,
                },
            },
            "routing_mode": "yolo_block_vl",
        }

        artifacts: dict[str, str] = {}
        if artifacts_root is not None:
            json_path = artifacts_root / f"{path.stem}_structured_ocr.json"
            overlay_path = artifacts_root / f"{path.stem}_structured_ocr_overlay.png"
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self._save_overlay(path, ordered, overlay_path)
            artifacts["json_path"] = str(json_path)
            artifacts["overlay_path"] = str(overlay_path)
            artifacts["patch_dir"] = str(artifacts_root / "patches")
        payload["artifacts"] = artifacts
        return payload

    def _build_elements(
        self,
        path: Path,
        result: PartitionResult,
        lines: list[OCRLine],
        layout_blocks: list[dict],
        subject_hint: str,
        artifacts_root: Path | None,
    ) -> list[StructuredElement]:
        elements: list[StructuredElement] = []
        used_keys: set[tuple] = set()
        first_question_top = min((item.question_region["y"] for item in result.question_partitions), default=result.page_height)
        column_bands = [tuple(item) for item in result.debug.get("column_bands", [])]
        image_regions = self._collect_image_regions(result, layout_blocks)

        header_lines = [
            line
            for line in self._header_lines(lines, layout_blocks, first_question_top)
            if not self._overlaps_any(line, image_regions)
        ]
        for line in sorted(header_lines, key=self._line_sort_key):
            line_type = "section_title" if SECTION_TITLE_RE.match(line.text.strip()) else "page_header"
            elements.append(
                self._make_text_element(
                    path=path,
                    line=line,
                    element_type=line_type,
                    subtype="section_heading" if line_type == "section_title" else "header_line",
                    parent_question_id=None,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=self._column_index_for_bbox([line.x1, line.y1, line.x2, line.y2], column_bands),
                )
            )
            used_keys.add(self._line_key(line))

        for partition in result.question_partitions:
            question_id = f"Q{partition.question_no}"
            question_column_index = self._column_index_for_bbox(self._region_bbox(partition.question_region), column_bands)
            prompt_lines = self._lines_in_region(lines, partition.prompt_region)
            answer_lines = self._lines_in_region(lines, partition.answer_region)
            anchor_line = self._find_anchor_line(prompt_lines, partition.question_no)
            if anchor_line is not None:
                anchor_text, remainder = self._split_question_no_text(anchor_line.text)
                elements.append(
                    self._make_text_element(
                        path=path,
                        line=anchor_line,
                        element_type="question_no",
                        subtype="anchor",
                        parent_question_id=question_id,
                        subject_hint=subject_hint,
                        artifacts_root=artifacts_root,
                        override_text=anchor_text,
                        column_index=question_column_index,
                        metadata={"question_no": partition.question_no},
                    )
                )
                mixed_split = self._maybe_split_mixed_answer_line(
                    path=path,
                    line=anchor_line,
                    parent_question_id=question_id,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=question_column_index,
                    metadata={"question_no": partition.question_no},
                )
                used_keys.add(self._line_key(anchor_line))
                if mixed_split is not None:
                    elements.extend(mixed_split)
                elif remainder:
                    elements.append(
                        self._make_text_element(
                            path=path,
                            line=anchor_line,
                            element_type="stem",
                            subtype="anchor_inline_stem",
                            parent_question_id=question_id,
                            subject_hint=subject_hint,
                            artifacts_root=artifacts_root,
                            override_text=remainder,
                            extra_risk_flags=["shared_bbox_with_question_no"],
                            column_index=question_column_index,
                            metadata={"question_no": partition.question_no},
                        )
                    )

            for line in sorted(prompt_lines, key=self._line_sort_key):
                key = self._line_key(line)
                if key in used_keys or self._overlaps_any(line, image_regions):
                    continue
                split_elements = self._maybe_split_mixed_answer_line(
                    path=path,
                    line=line,
                    parent_question_id=question_id,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=question_column_index,
                    metadata={"question_no": partition.question_no},
                )
                if split_elements is not None:
                    elements.extend(split_elements)
                    used_keys.add(key)
                    continue
                elements.append(
                    self._make_line_or_formula_element(
                        path=path,
                        line=line,
                        element_type=self._classify_line_type(line.text, in_answer_region=False),
                        parent_question_id=question_id,
                        subject_hint=subject_hint,
                        artifacts_root=artifacts_root,
                        column_index=question_column_index,
                        metadata={"question_no": partition.question_no},
                    )
                )
                used_keys.add(key)

            for line in sorted(answer_lines, key=self._line_sort_key):
                key = self._line_key(line)
                if key in used_keys or self._overlaps_any(line, image_regions):
                    continue
                split_elements = self._maybe_split_mixed_answer_line(
                    path=path,
                    line=line,
                    parent_question_id=question_id,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=question_column_index,
                    metadata={"question_no": partition.question_no},
                )
                if split_elements is not None:
                    elements.extend(split_elements)
                    used_keys.add(key)
                    continue
                elements.append(
                    self._make_line_or_formula_element(
                        path=path,
                        line=line,
                        element_type=self._classify_line_type(line.text, in_answer_region=True),
                        parent_question_id=question_id,
                        subject_hint=subject_hint,
                        artifacts_root=artifacts_root,
                        column_index=question_column_index,
                        metadata={"question_no": partition.question_no},
                    )
                )
                used_keys.add(key)

        elements.extend(
            self._build_image_region_elements(
                path=path,
                regions=image_regions,
                result=result,
                lines=lines,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                source="layout_block",
                column_bands=column_bands,
            )
        )

        elements.extend(
            self._build_orphan_elements(
                path=path,
                lines=lines,
                used_keys=used_keys,
                result=result,
                layout_blocks=layout_blocks,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                column_bands=column_bands,
                image_regions=image_regions,
            )
        )
        self._post_process_options(elements)
        return elements

    def _header_lines(self, lines: list[OCRLine], layout_blocks: list[dict], first_question_top: int) -> list[OCRLine]:
        top_lines = [line for line in lines if line.y2 <= first_question_top]
        if not layout_blocks:
            return top_lines
        header_blocks = [
            block
            for block in layout_blocks
            if block.get("label") in TEXT_LAYOUT_LABELS and int(block["bbox"][3]) <= first_question_top
        ]
        if not header_blocks:
            return []
        header_lines = self._lines_matching_layout_blocks(top_lines, header_blocks, min_ratio=0.3)
        return header_lines or top_lines

    def _is_image_layout_block(self, block: dict) -> bool:
        """Return whether a YOLO block must be retained as an image, not OCR text."""
        label = str(block.get("label", "")).strip().lower()
        return label.startswith(("figure", "table", "chart"))

    def _layout_image_regions(self, layout_blocks: list[dict]) -> list[dict]:
        regions: list[dict] = []
        for block in layout_blocks:
            if not self._is_image_layout_block(block):
                continue
            bbox = block.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            region = self._bbox_to_region([int(value) for value in bbox])
            region["_layout_label"] = str(block.get("label", "figure"))
            region["_layout_score"] = float(block.get("score", 0.65))
            regions.append(region)
        return regions

    def _collect_image_regions(self, result: PartitionResult, layout_blocks: list[dict]) -> list[dict]:
        """Collect every YOLO figure/table block plus detector-only diagram fallbacks."""
        regions = self._layout_image_regions(layout_blocks)
        for partition in result.question_partitions:
            for region in partition.diagram_regions:
                best = self._best_layout_block_for_region(region, layout_blocks) if layout_blocks else None
                if best is not None and not self._is_image_layout_block(best):
                    continue
                if any(self._regions_substantially_overlap(region, existing) for existing in regions):
                    continue
                fallback = dict(region)
                fallback["_diagram_fallback"] = True
                regions.append(fallback)
        return regions

    def _regions_substantially_overlap(self, first: dict, second: dict) -> bool:
        first_bbox = self._region_bbox(first)
        second_bbox = self._region_bbox(second)
        return max(
            self._intersection_ratio(first_bbox, second_bbox),
            self._intersection_ratio(second_bbox, first_bbox),
        ) >= 0.65

    def _bbox_overlaps_any(self, bbox: list[int], regions: list[dict], min_ratio: float = 0.25) -> bool:
        return any(self._intersection_ratio(bbox, self._region_bbox(region)) >= min_ratio for region in regions)

    def _question_for_region(self, region: dict, result: PartitionResult):
        region_bbox = self._region_bbox(region)
        center = ((region_bbox[0] + region_bbox[2]) // 2, (region_bbox[1] + region_bbox[3]) // 2)
        candidates: list[tuple[float, object]] = []
        for partition in result.question_partitions:
            question_bbox = self._region_bbox(partition.question_region)
            overlap = self._intersection_ratio(region_bbox, question_bbox)
            if self._point_in_bbox(center, question_bbox):
                overlap += 1.0
            candidates.append((overlap, partition))
        if not candidates:
            return None
        overlap, partition = max(candidates, key=lambda item: item[0])
        return partition if overlap >= 0.15 else None

    def _build_image_region_elements(
        self,
        path: Path,
        regions: list[dict],
        result: PartitionResult,
        lines: list[OCRLine],
        subject_hint: str,
        artifacts_root: Path | None,
        source: str,
        column_bands: list[tuple[int, int]] | None = None,
    ) -> list[StructuredElement]:
        elements: list[StructuredElement] = []
        per_question_count: Counter[str] = Counter()
        for index, region in enumerate(regions, start=1):
            partition = self._question_for_region(region, result)
            question_id = f"Q{partition.question_no}" if partition is not None else None
            if partition is not None:
                per_question_count[question_id] += 1
            label = str(region.get("_layout_label", ""))
            if label.startswith("table"):
                region_type, subtype, risk_flags = "table", f"layout_{label}", ["non_text_region_requires_table_parser"]
            elif label.startswith("chart"):
                region_type, subtype, risk_flags = "chart", f"layout_{label}", ["non_text_region_requires_chart_parser"]
            else:
                region_type, subtype, risk_flags = self._classify_diagram_region(region, [], lines)
                if label:
                    subtype = f"layout_{label}"
            metadata = {"diagram_index": index}
            if label:
                metadata["layout_label"] = label
            if partition is not None:
                metadata["question_no"] = partition.question_no
            element = self._make_region_element(
                path=path,
                region=region,
                element_type=region_type,
                subtype=subtype,
                parent_question_id=question_id,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                source=source if label else "diagram_region",
                base_confidence=float(region.get("_layout_score", self._region_confidence(region, []))),
                risk_flags=risk_flags,
                column_index=self._column_index_for_bbox(self._region_bbox(region), column_bands or []),
                metadata=metadata,
            )
            elements.append(element)
        for item in elements:
            if item.parent_question_id and per_question_count[item.parent_question_id] > 1 and item.type == "figure":
                item.risk_flags.append("multiple_diagrams_in_question")
                item.need_human_check = True
        return elements

    def _filter_yolo_non_text_regions(
        self,
        regions: list[dict],
        layout_blocks: list[dict],
    ) -> list[dict]:
        if not regions:
            return []
        if not layout_blocks:
            return list(regions)
        filtered: list[dict] = []
        for region in regions:
            region_bbox = self._region_bbox(region)
            # A text block is often emitted around or on top of an image.  It
            # must not suppress an overlapping figure/table prediction: that
            # turns the image into OCR text in the structured result.
            has_non_text_layout = any(
                self._intersection_ratio(region_bbox, block["bbox"]) > 0.25
                and (
                    str(block.get("label", "")).startswith("figure")
                    or str(block.get("label", "")).startswith("table")
                )
                for block in layout_blocks
            )
            if has_non_text_layout:
                filtered.append(region)
        return filtered

    def _lines_matching_layout_blocks(
        self,
        lines: list[OCRLine],
        layout_blocks: list[dict],
        min_ratio: float = 0.3,
    ) -> list[OCRLine]:
        matched: list[OCRLine] = []
        for line in lines:
            bbox = [line.x1, line.y1, line.x2, line.y2]
            if any(self._intersection_ratio(bbox, block["bbox"]) >= min_ratio for block in layout_blocks):
                matched.append(line)
        return matched

    def _best_layout_block_for_region(self, region: dict, layout_blocks: list[dict]) -> dict | None:
        region_bbox = self._region_bbox(region)
        candidates: list[tuple[float, float, dict]] = []
        for block in layout_blocks:
            overlap = self._intersection_ratio(region_bbox, block["bbox"])
            if overlap <= 0.18:
                continue
            candidates.append((overlap, float(block.get("score", 0.0)), block))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def _build_orphan_elements(
        self,
        path: Path,
        lines: list[OCRLine],
        used_keys: set[tuple],
        result: PartitionResult,
        layout_blocks: list[dict],
        subject_hint: str,
        artifacts_root: Path | None,
        column_bands: list[tuple[int, int]],
        image_regions: list[dict],
    ) -> list[StructuredElement]:
        elements: list[StructuredElement] = []
        question_boxes = [self._region_bbox(item.question_region) for item in result.question_partitions]

        for line in lines:
            key = self._line_key(line)
            if key in used_keys:
                continue
            bbox = [line.x1, line.y1, line.x2, line.y2]
            if self._bbox_overlaps_any(bbox, image_regions):
                continue
            if any(self._intersection_ratio(bbox, question_bbox) >= 0.45 for question_bbox in question_boxes):
                continue
            element_type = self._classify_orphan_line_type(line.text, bbox, result.page_width)
            elements.append(
                self._make_text_element(
                    path=path,
                    line=line,
                    element_type=element_type,
                    subtype="teacher_mark" if element_type == "marking" else "margin_note" if element_type == "sidebar" else "orphan_text",
                    parent_question_id=None,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=self._column_index_for_bbox(bbox, column_bands),
                )
            )
            used_keys.add(key)

        for block in layout_blocks:
            if self._is_image_layout_block(block):
                continue
            region = self._bbox_to_region(block["bbox"])
            bbox = self._region_bbox(region)
            if any(self._intersection_ratio(bbox, question_bbox) >= 0.45 for question_bbox in question_boxes):
                continue
            if self._should_skip_layout_block(block, lines):
                continue
            region_type, subtype, risk_flags = self._classify_page_level_region(region, block, lines, result.page_width)
            elements.append(
                self._make_region_element(
                    path=path,
                    region=region,
                    element_type=region_type,
                    subtype=subtype,
                    parent_question_id=None,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    source="layout_block",
                    base_confidence=float(block.get("score", 0.65)),
                    risk_flags=risk_flags,
                    column_index=self._column_index_for_bbox(bbox, column_bands),
                    metadata={"layout_label": block.get("label")},
                )
            )
        return elements

    def _maybe_split_mixed_answer_line(
        self,
        path: Path,
        line: OCRLine,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        column_index: int | None,
        metadata: dict | None,
    ) -> list[StructuredElement] | None:
        base_type = self._classify_line_type(line.text, in_answer_region=False)
        if base_type not in {"stem", "sub_question"}:
            return None
        answer_bbox = self._detect_colored_answer_bbox(path, line)
        if answer_bbox is None:
            return None

        left_bbox = [line.x1, line.y1, max(line.x1 + 20, answer_bbox[0] - 8), line.y2]
        if left_bbox[2] - left_bbox[0] < 40 or answer_bbox[2] - answer_bbox[0] < 20:
            return None

        left_text = self._ocr_bbox_text(path, left_bbox, "text")
        answer_text = self._ocr_bbox_text(path, answer_bbox, "text")
        if not answer_text.strip():
            answer_text = self._extract_suffix_answer_text(line.text)
        left_text = self._strip_question_prefix(left_text)
        if not left_text.strip() or not answer_text.strip():
            return None

        split_elements: list[StructuredElement] = []
        left_element_type = self._classify_line_type(left_text, in_answer_region=False)
        split_elements.append(
            self._make_text_element_from_bbox(
                path=path,
                bbox=left_bbox,
                text=left_text,
                element_type=left_element_type,
                subtype="nested_prompt" if left_element_type == "sub_question" else "prompt_text",
                parent_question_id=parent_question_id,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                column_index=column_index,
                metadata={**(metadata or {}), "split_from_mixed_line": True, "role": "left_prompt"},
            )
        )
        split_elements.append(
            self._make_text_element_from_bbox(
                path=path,
                bbox=answer_bbox,
                text=answer_text,
                element_type="answer",
                subtype="inline_handwritten_answer",
                parent_question_id=parent_question_id,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                column_index=column_index,
                metadata={**(metadata or {}), "split_from_mixed_line": True, "role": "right_answer"},
            )
        )
        return split_elements

    def _make_line_or_formula_element(
        self,
        path: Path,
        line: OCRLine,
        element_type: str,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        column_index: int | None = None,
        metadata: dict | None = None,
    ) -> StructuredElement:
        text = line.text.strip()
        content_shape = self._content_shape(text)
        if content_shape == "formula":
            if element_type == "answer":
                return self._make_semantic_formula_element(
                    path=path,
                    line=line,
                    semantic_type="answer",
                    subtype="formula_answer",
                    parent_question_id=parent_question_id,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=column_index,
                    metadata=self._append_semantic_tags(metadata, "answer", "formula"),
                )
            if element_type == "analysis":
                return self._make_semantic_formula_element(
                    path=path,
                    line=line,
                    semantic_type="analysis",
                    subtype="formula_analysis",
                    parent_question_id=parent_question_id,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=column_index,
                    metadata=self._append_semantic_tags(metadata, "analysis", "formula"),
                )
            if element_type in {"stem", "sub_question"}:
                return self._make_semantic_formula_element(
                    path=path,
                    line=line,
                    semantic_type=element_type,
                    subtype="formula_prompt" if element_type == "stem" else "formula_sub_question",
                    parent_question_id=parent_question_id,
                    subject_hint=subject_hint,
                    artifacts_root=artifacts_root,
                    column_index=column_index,
                    metadata=self._append_semantic_tags(metadata, element_type, "formula"),
                )
        if content_shape == "hybrid" and element_type == "answer":
            return self._make_hybrid_element(
                path=path,
                line=line,
                element_type="answer",
                subtype="hybrid_answer",
                parent_question_id=parent_question_id,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                column_index=column_index,
                metadata=self._append_semantic_tags(metadata, "answer", "hybrid"),
            )
        if content_shape == "hybrid" and element_type in {"stem", "analysis", "sub_question"}:
            return self._make_hybrid_element(
                path=path,
                line=line,
                element_type=element_type,
                subtype={
                    "stem": "hybrid_prompt",
                    "analysis": "hybrid_analysis",
                    "sub_question": "hybrid_sub_question",
                }.get(element_type, "hybrid_text"),
                parent_question_id=parent_question_id,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                column_index=column_index,
                metadata=self._append_semantic_tags(metadata, element_type, "hybrid"),
            )
        if element_type == "formula":
            return self._make_formula_element(
                path=path,
                line=line,
                parent_question_id=parent_question_id,
                subject_hint=subject_hint,
                artifacts_root=artifacts_root,
                column_index=column_index,
                metadata=metadata,
            )

        subtype = {
            "stem": "prompt_text",
            "answer": "student_answer",
            "option": self._option_subtype(line.text),
            "sub_question": "nested_prompt",
            "analysis": "analysis_text",
            "blank": "blank_marker",
        }.get(element_type, "text_line")
        if element_type == "answer":
            metadata = self._append_semantic_tags(metadata, "answer", "text")
        return self._make_text_element(
            path=path,
            line=line,
            element_type=element_type,
            subtype=subtype,
            parent_question_id=parent_question_id,
            subject_hint=subject_hint,
            artifacts_root=artifacts_root,
            column_index=column_index,
            metadata=metadata,
        )

    def _make_semantic_formula_element(
        self,
        path: Path,
        line: OCRLine,
        semantic_type: str,
        subtype: str,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        column_index: int | None = None,
        metadata: dict | None = None,
    ) -> StructuredElement:
        formula_element = self._make_formula_element(
            path=path,
            line=line,
            parent_question_id=parent_question_id,
            subject_hint=subject_hint,
            artifacts_root=artifacts_root,
            column_index=column_index,
            metadata=metadata,
        )
        formula_element.type = semantic_type
        formula_element.subtype = subtype
        formula_element.metadata = self._append_semantic_tags(formula_element.metadata, semantic_type, "formula")
        return formula_element

    def _make_formula_element(
        self,
        path: Path,
        line: OCRLine,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        column_index: int | None = None,
        metadata: dict | None = None,
    ) -> StructuredElement:
        crop_region = {"x": line.x1, "y": line.y1, "w": line.x2 - line.x1, "h": line.y2 - line.y1}
        image_patch = self._save_patch(path, crop_region, artifacts_root, prefix="formula")
        latex = None
        ocr_text = line.text.strip()
        confidence = line.score
        risk_flags: list[str] = []
        source = "paddle_line"

        if self.ocr_adapter is not None and image_patch is not None:
            try:
                formula_result = self.ocr_adapter.recognize(image_patch, {"question_type": "formula"})
            except RuntimeError:
                risk_flags.append("formula_ocr_failed")
            else:
                if formula_result.resolved_text():
                    latex = (formula_result.latex or formula_result.resolved_text()).strip()
                    ocr_text = formula_result.resolved_text()
                    confidence = min(1.0, max(confidence, formula_result.confidence))
                    risk_flags.extend(flag for flag in formula_result.risk_flags if flag not in risk_flags)
                    source = f"{source}+formula"
                    metadata = {
                        **(metadata or {}),
                        **formula_result.to_metadata(),
                    }
                else:
                    risk_flags.append("formula_ocr_empty")

        if latex is None:
            risk_flags.append("formula_fallback_text_ocr")
        if confidence < self.review_confidence:
            risk_flags.append("low_confidence")

        return StructuredElement(
            element_id="",
            page_id=1,
            type="formula",
            subtype="math_expression",
            subject_type=self._infer_subject_type(ocr_text, subject_hint),
            content_type="latex",
            bbox=[line.x1, line.y1, line.x2, line.y2],
            reading_order=0,
            parent_question_id=parent_question_id,
            ocr_text=ocr_text,
            latex=latex,
            confidence=round(confidence, 4),
            risk_flags=risk_flags,
            image_patch=image_patch,
            need_human_check=confidence < self.review_confidence or bool(risk_flags),
            source=source,
            column_index=column_index,
            metadata=self._append_semantic_tags(metadata, "formula"),
        )

    def _make_text_element(
        self,
        path: Path,
        line: OCRLine,
        element_type: str,
        subtype: str,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        override_text: str | None = None,
        extra_risk_flags: list[str] | None = None,
        column_index: int | None = None,
        metadata: dict | None = None,
    ) -> StructuredElement:
        text = (override_text if override_text is not None else line.text).strip()
        risk_flags = list(extra_risk_flags or [])
        if line.score < self.review_confidence:
            risk_flags.append("low_confidence")
        image_patch = self._save_patch(
            path=path,
            region={"x": line.x1, "y": line.y1, "w": line.x2 - line.x1, "h": line.y2 - line.y1},
            artifacts_root=artifacts_root,
            prefix=element_type,
        )
        return StructuredElement(
            element_id="",
            page_id=1,
            type=element_type,
            subtype=subtype,
            subject_type=self._infer_subject_type(text, subject_hint),
            content_type="text",
            bbox=[line.x1, line.y1, line.x2, line.y2],
            reading_order=0,
            parent_question_id=parent_question_id,
            ocr_text=text,
            latex=None,
            confidence=round(line.score, 4),
            risk_flags=risk_flags,
            image_patch=image_patch,
            need_human_check=line.score < self.review_confidence,
            source="paddle_line",
            column_index=column_index,
            metadata=metadata,
        )

    def _make_hybrid_element(
        self,
        path: Path,
        line: OCRLine,
        element_type: str,
        subtype: str,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        column_index: int | None = None,
        metadata: dict | None = None,
    ) -> StructuredElement:
        crop_region = {"x": line.x1, "y": line.y1, "w": line.x2 - line.x1, "h": line.y2 - line.y1}
        image_patch = self._save_patch(path, crop_region, artifacts_root, prefix=f"{element_type}_hybrid")
        confidence = line.score
        text = line.text.strip()
        latex = None
        source = "paddle_line"
        risk_flags: list[str] = []
        hybrid_metadata = dict(metadata or {})

        if self.ocr_adapter is not None and image_patch is not None:
            try:
                hybrid_result = self.ocr_adapter.recognize(
                    image_patch,
                    {
                        "question_type": "hybrid",
                        "subject_hint": subject_hint,
                        "element_type": element_type,
                    },
                )
            except RuntimeError:
                hybrid_result = None
                risk_flags.append("hybrid_ocr_failed")
            else:
                if hybrid_result.resolved_text():
                    text = hybrid_result.resolved_text()
                    latex = hybrid_result.latex
                    confidence = min(1.0, max(confidence, hybrid_result.confidence))
                    risk_flags.extend(flag for flag in hybrid_result.risk_flags if flag not in risk_flags)
                    source = f"{source}+hybrid"
                    hybrid_metadata.update(hybrid_result.to_metadata())
                else:
                    risk_flags.append("hybrid_ocr_empty")

        if source == "paddle_line":
            normalization = normalize_science_text(text, subject_hint=subject_hint)
            text = normalization.text
            risk_flags.extend(flag for flag in normalization.risk_flags if flag not in risk_flags)
            hybrid_metadata.update(normalization.metadata)

        if confidence < self.review_confidence:
            risk_flags.append("low_confidence")
        hybrid_metadata = self._append_semantic_tags(hybrid_metadata, "hybrid")
        return StructuredElement(
            element_id="",
            page_id=1,
            type=element_type,
            subtype=subtype,
            subject_type=self._infer_subject_type(text, subject_hint),
            content_type="mixed_text_formula",
            bbox=[line.x1, line.y1, line.x2, line.y2],
            reading_order=0,
            parent_question_id=parent_question_id,
            ocr_text=text,
            latex=latex,
            confidence=round(confidence, 4),
            risk_flags=risk_flags,
            image_patch=image_patch,
            need_human_check=confidence < self.review_confidence or bool(risk_flags),
            source=source,
            column_index=column_index,
            metadata=hybrid_metadata,
        )

    def _make_text_element_from_bbox(
        self,
        path: Path,
        bbox: list[int],
        text: str,
        element_type: str,
        subtype: str,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        column_index: int | None = None,
        metadata: dict | None = None,
        confidence: float = 0.9,
        extra_risk_flags: list[str] | None = None,
    ) -> StructuredElement:
        risk_flags = list(extra_risk_flags or [])
        if confidence < self.review_confidence:
            risk_flags.append("low_confidence")
        normalized_metadata = metadata
        if element_type == "answer":
            normalized_metadata = self._append_semantic_tags(metadata, "answer", "text")
        region = self._bbox_to_region(bbox)
        return StructuredElement(
            element_id="",
            page_id=1,
            type=element_type,
            subtype=subtype,
            subject_type=self._infer_subject_type(text, subject_hint),
            content_type="text",
            bbox=bbox,
            reading_order=0,
            parent_question_id=parent_question_id,
            ocr_text=text.strip(),
            latex=None,
            confidence=round(confidence, 4),
            risk_flags=risk_flags,
            image_patch=self._save_patch(path, region, artifacts_root, prefix=element_type),
            need_human_check=confidence < self.review_confidence,
            source="mixed_line_split",
            column_index=column_index,
            metadata=normalized_metadata,
        )

    def _make_region_element(
        self,
        path: Path,
        region: dict,
        element_type: str,
        subtype: str,
        parent_question_id: str | None,
        subject_hint: str,
        artifacts_root: Path | None,
        source: str,
        base_confidence: float,
        risk_flags: list[str],
        column_index: int | None = None,
        metadata: dict | None = None,
    ) -> StructuredElement:
        region_risk_flags = list(risk_flags)
        if base_confidence < self.review_confidence:
            region_risk_flags.append("low_confidence")
        return StructuredElement(
            element_id="",
            page_id=1,
            type=element_type,
            subtype=subtype,
            subject_type=self._normalize_subject(subject_hint),
            content_type="image",
            bbox=self._region_bbox(region),
            reading_order=0,
            parent_question_id=parent_question_id,
            ocr_text="",
            latex=None,
            confidence=round(base_confidence, 4),
            risk_flags=region_risk_flags,
            image_patch=self._save_patch(path, region, artifacts_root, prefix=element_type),
            need_human_check=True,
            source=source,
            column_index=column_index,
            metadata=metadata,
        )

    def _assign_reading_order(self, elements: list[StructuredElement]) -> list[StructuredElement]:
        ordered = sorted(elements, key=lambda item: (item.page_id, item.bbox[1], item.bbox[0], item.type))
        for index, item in enumerate(ordered, start=1):
            item.reading_order = index
            item.element_id = f"p{item.page_id}_e{index:04d}"
        return ordered

    def _save_overlay(self, image_path: Path, elements: list[StructuredElement], output_path: Path) -> None:
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        draw = ImageDraw.Draw(image)
        for item in elements:
            color = REGION_COLORS.get(item.type, "#111827")
            bbox = tuple(item.bbox)
            draw.rectangle(bbox, outline=color, width=3)
            label = self._overlay_label(item)
            if item.parent_question_id:
                label = f"{item.parent_question_id}:{item.type}"
                composite = self._overlay_label(item)
                if composite != item.type:
                    label = f"{item.parent_question_id}:{composite}"
            text_origin = (bbox[0] + 4, max(0, bbox[1] - 18))
            draw.text(text_origin, label[:28], fill=color)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)

    def _classify_line_type(self, text: str, in_answer_region: bool) -> str:
        stripped = text.strip()
        if not stripped:
            return "answer" if in_answer_region else "stem"
        if ANSWER_RE.match(stripped):
            return "answer"
        if ANALYSIS_RE.match(stripped):
            return "analysis"
        if OPTION_RE.match(stripped) or OPTION_BOX_RE.match(stripped):
            return "option"
        if BLANK_RE.search(stripped):
            return "blank"
        if SUBQUESTION_RE.match(stripped) and not self._looks_like_formula(stripped):
            return "sub_question"
        if in_answer_region:
            return "answer"
        if self._looks_like_formula(stripped):
            return "stem"
        return "answer" if in_answer_region else "stem"

    def _classify_orphan_line_type(self, text: str, bbox: list[int], page_width: int) -> str:
        stripped = text.strip()
        if self._is_marking_like(stripped):
            return "marking"
        if SECTION_TITLE_RE.match(stripped):
            return "section_title"
        if bbox[0] <= page_width * 0.08 or bbox[2] >= page_width * 0.92:
            return "sidebar"
        return "sidebar"

    def _classify_diagram_region(
        self,
        region: dict,
        layout_blocks: list[dict],
        lines: list[OCRLine],
    ) -> tuple[str, str, list[str]]:
        overlapping = []
        for block in layout_blocks:
            overlap = self._intersection_ratio(self._region_bbox(region), block["bbox"])
            if overlap > 0.25:
                overlapping.append((overlap, str(block["label"]), float(block.get("score", 0.7))))
        overlapping.sort(reverse=True)
        non_text_overlapping = [item for item in overlapping if item[1].startswith(("figure", "table"))]
        if non_text_overlapping:
            _, label, _ = non_text_overlapping[0]
            if label.startswith("table"):
                return "table", f"layout_{label}", ["non_text_region_requires_table_parser"]
            if label.startswith("figure"):
                if self._looks_like_chart(region, lines):
                    return "chart", f"layout_{label}", ["non_text_region_requires_chart_parser"]
                return "figure", f"layout_{label}", ["non_text_region_requires_figure_parser"]
        if self._looks_like_chart(region, lines):
            return "chart", "axis_like_diagram", ["diagram_type_ambiguous", "non_text_region_requires_chart_parser"]
        return "figure", "diagram_region", ["diagram_type_ambiguous", "non_text_region_requires_figure_parser"]

    def _classify_page_level_region(
        self,
        region: dict,
        block: dict,
        lines: list[OCRLine],
        page_width: int,
    ) -> tuple[str, str, list[str]]:
        label = str(block.get("label", ""))
        bbox = self._region_bbox(region)
        if bbox[0] <= page_width * 0.06 or bbox[2] >= page_width * 0.94:
            return "sidebar", f"layout_{label or 'sidebar'}", ["margin_region"]
        if label.startswith("table"):
            return "table", f"layout_{label}", ["non_text_region_requires_table_parser"]
        if label.startswith("figure"):
            if self._looks_like_chart(region, lines):
                return "chart", f"layout_{label}", ["non_text_region_requires_chart_parser"]
            return "figure", f"layout_{label}", ["non_text_region_requires_figure_parser"]
        return "figure", f"layout_{label or 'orphan_region'}", ["orphan_layout_region"]

    def _post_process_options(self, elements: list[StructuredElement]) -> None:
        by_question: dict[str, list[StructuredElement]] = {}
        for item in elements:
            if item.type == "option" and item.parent_question_id:
                by_question.setdefault(item.parent_question_id, []).append(item)
        for items in by_question.values():
            items.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
            labels = [self._extract_option_label(item.ocr_text) for item in items]
            filtered = [label for label in labels if label]
            if filtered and filtered != sorted(filtered):
                for item in items:
                    item.risk_flags.append("option_order_suspect")
                    item.need_human_check = True

    def _should_skip_layout_block(self, block: dict, lines: list[OCRLine]) -> bool:
        label = str(block.get("label", ""))
        if label not in TEXT_LAYOUT_LABELS:
            return False
        bbox = block["bbox"]
        overlapping_lines = [
            line
            for line in lines
            if self._intersection_ratio([line.x1, line.y1, line.x2, line.y2], bbox) >= 0.4
        ]
        return bool(overlapping_lines)

    def _is_text_like_layout_block(self, bbox: list[int], lines: list[OCRLine]) -> bool:
        """Detect handwritten/printed text falsely labelled as a figure.

        Real diagrams can contain a few labels.  A block with several OCR
        lines covering a meaningful portion of its surface is instead a text
        or worked-solution region and must not be emitted as an image.
        """
        block_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        covered_area = 0
        text_lines = 0
        for line in lines:
            line_bbox = [line.x1, line.y1, line.x2, line.y2]
            ratio = self._intersection_ratio(line_bbox, bbox)
            if ratio < 0.55 or not line.text.strip():
                continue
            inter_x1 = max(line.x1, bbox[0])
            inter_y1 = max(line.y1, bbox[1])
            inter_x2 = min(line.x2, bbox[2])
            inter_y2 = min(line.y2, bbox[3])
            covered_area += max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            text_lines += 1
        return text_lines >= 2 and covered_area / block_area >= 0.12

    def _region_confidence(self, region: dict, layout_blocks: list[dict]) -> float:
        overlaps = [
            float(block.get("score", 0.7))
            for block in layout_blocks
            if self._intersection_ratio(self._region_bbox(region), block["bbox"]) > 0.25
        ]
        return max(overlaps) if overlaps else 0.65

    def _detect_colored_answer_bbox(self, path: Path, line: OCRLine) -> list[int] | None:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        crop = image.crop((line.x1, line.y1, line.x2, line.y2))
        pixels = np.array(crop)
        if pixels.size == 0:
            return None
        spread = pixels.max(axis=2) - pixels.min(axis=2)
        brightness = pixels.mean(axis=2)
        colorful = (spread >= 28) & (brightness <= 245)
        ys, xs = np.where(colorful)
        if xs.size < max(12, int(crop.width * crop.height * 0.0025)):
            return None
        x1 = int(xs.min())
        x2 = int(xs.max()) + 1
        y1 = int(ys.min())
        y2 = int(ys.max()) + 1
        if (x1 + x2) / 2 < crop.width * 0.55:
            return None
        if x2 < crop.width * 0.82:
            return None
        if x2 - x1 < max(16, int(crop.width * 0.05)):
            return None
        if x2 < crop.width:
            right_strip = pixels[:, x2:]
            if right_strip.size:
                right_brightness = right_strip.mean(axis=2)
                right_dark_ratio = float((right_brightness < 220).mean())
                if right_strip.shape[1] >= max(18, int(crop.width * 0.08)) and right_dark_ratio >= 0.035:
                    return None
        return [
            max(line.x1, line.x1 + x1 - 6),
            max(line.y1, line.y1 + y1 - 4),
            min(line.x2, line.x1 + x2 + 6),
            min(line.y2, line.y1 + y2 + 4),
        ]

    def _ocr_bbox_text(self, path: Path, bbox: list[int], mode: str) -> str:
        temp_root = (self.project_root or path.parent) / "tmp" / "structured_ocr_reocr"
        temp_root.mkdir(parents=True, exist_ok=True)
        crop_path = temp_root / f"{path.stem}_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}.png"
        save_crop(path, self._bbox_to_region(bbox), crop_path)
        if self.ocr_adapter is not None:
            try:
                result = self.ocr_adapter.recognize(crop_path, {"question_type": "short_answer" if mode == "text" else mode})
            except RuntimeError:
                result = None
            else:
                if result.text.strip():
                    return result.resolved_text()
        try:
            segments = self.line_source.extract_lines(crop_path)
        except Exception:
            return ""
        ordered = sorted(segments, key=self._line_sort_key)
        return " ".join(item.text.strip() for item in ordered if item.text.strip()).strip()

    def _extract_suffix_answer_text(self, text: str) -> str:
        stripped = text.strip()
        spaced = stripped.split()
        if len(spaced) >= 2:
            return spaced[-1]
        match = re.search(r"([\u4e00-\u9fffA-Za-z0-9_+\-*/=()]{1,8})\s*$", stripped)
        return match.group(1) if match else ""

    def _strip_question_prefix(self, text: str) -> str:
        stripped = text.strip()
        match = QUESTION_NO_RE.match(stripped)
        if match:
            return stripped[match.end():].strip()
        return stripped

    def _append_semantic_tags(self, metadata: dict | None, *tags: str) -> dict:
        payload = dict(metadata or {})
        current = list(payload.get("semantic_tags", []))
        for tag in tags:
            if tag and tag not in current:
                current.append(tag)
        payload["semantic_tags"] = current
        return payload

    def _overlay_label(self, item: StructuredElement) -> str:
        tags = set((item.metadata or {}).get("semantic_tags", []))
        if item.type == "answer":
            if "hybrid" in tags:
                return "answer|hybrid"
            if "formula" in tags:
                return "answer|formula"
            if "text" in tags:
                return "answer|text"
        if item.type in {"analysis", "stem"} and "formula" in tags:
            return f"{item.type}|formula"
        return item.type

    def _looks_like_chart(self, region: dict, lines: list[OCRLine]) -> bool:
        region_lines = self._lines_in_region(lines, region, min_ratio=0.25)
        if len(region_lines) < 3:
            return False
        numeric_count = sum(1 for line in region_lines if re.fullmatch(r"[\d.xXyY\-+./%]+", line.text.strip()))
        axis_hint = sum(1 for line in region_lines if any(token in line.text for token in ("x", "y", "X", "Y", "%", "kg")))
        return numeric_count >= 2 and axis_hint >= 1

    def _is_marking_like(self, text: str) -> bool:
        if not text:
            return False
        if any(token in text for token in ("\u221a", "\u00d7", "\u2713", "\u2717")):
            return True
        return re.fullmatch(r"[\+\-]?\d+(\.\d+)?\s*(?:\u5206)?", text) is not None

    def _content_shape(self, text: str) -> str:
        stripped = text.strip()
        if not stripped or not self._looks_like_formula(stripped):
            return "text"
        compact = re.sub(r"\s+", "", stripped)
        if not compact:
            return "text"
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", compact))
        latin_count = len(re.findall(r"[A-Za-z]", compact))
        digit_count = len(re.findall(r"\d", compact))
        operator_count = sum(1 for char in compact if char in FORMULA_SIGNS or char in {"\u00d7", "\u00f7", "\u00b1"})
        formula_ratio = (latin_count + digit_count + operator_count) / len(compact)
        has_formula_anchor = operator_count > 0 or re.search(r"\d\s*[A-Za-z]|[A-Za-z]\s*\d", stripped) is not None
        if cjk_count == 0 and formula_ratio >= 0.35:
            return "formula"
        if cjk_count <= 1 and has_formula_anchor and formula_ratio >= 0.45:
            return "formula"
        if cjk_count > 0 and has_formula_anchor:
            return "hybrid"
        if cjk_count > 0 and formula_ratio >= 0.55:
            return "hybrid"
        return "formula"

    def _looks_like_formula(self, text: str) -> bool:
        if any(char in FORMULA_SIGNS for char in text):
            return True
        if re.search(r"\d+\s*/\s*\d+", text):
            return True
        if re.search(r"[A-Za-z]\s*\d|\d\s*[A-Za-z]", text):
            return True
        if re.search(r"\b(?:m/s|kg/m|CO2|H2O|NaCl|CH4|SO4)\b", text):
            return True
        return False

    def _option_subtype(self, text: str) -> str:
        label = self._extract_option_label(text)
        return f"choice_option_{label}" if label else "choice_option"

    def _extract_option_label(self, text: str) -> str | None:
        match = OPTION_RE.match(text.strip()) or OPTION_BOX_RE.match(text.strip())
        return match.group(1) if match else None

    def _infer_subject_type(self, text: str, subject_hint: str) -> str:
        normalized_hint = self._normalize_subject(subject_hint)
        if normalized_hint != "unknown":
            return normalized_hint
        inferred = infer_subject(text, subject_hint)
        return inferred if inferred != "auto" else "unknown"

    def _normalize_subject(self, subject_hint: str) -> str:
        normalized = subject_hint.strip().lower()
        if normalized in {"math", "mathematics", "\u6570\u5b66"}:
            return "math"
        if normalized in {"physics", "\u7269\u7406"}:
            return "physics"
        if normalized in {"chemistry", "\u5316\u5b66"}:
            return "chemistry"
        return "unknown"

    def _artifacts_root(self, path: Path, save_artifacts: bool, output_dir: str | Path | None) -> Path | None:
        if output_dir is not None:
            return Path(output_dir)
        if not save_artifacts:
            return None
        if self.project_root is None:
            return path.parent / f"{path.stem}_structured_ocr"
        return self.project_root / "data" / "demo" / "generated" / "structured_ocr" / path.stem

    def _save_patch(self, path: Path, region: dict, artifacts_root: Path | None, prefix: str) -> str | None:
        if artifacts_root is None:
            return None
        patch_dir = artifacts_root / "patches"
        patch_dir.mkdir(parents=True, exist_ok=True)
        bbox = self._region_bbox(region)
        patch_path = patch_dir / f"{prefix}_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}.png"
        save_crop(path, region, patch_path)
        return str(patch_path)

    def _filter_lines(self, lines: list[OCRLine], content_bbox: tuple[int, int, int, int]) -> list[OCRLine]:
        left, top, right, bottom = content_bbox
        filtered = []
        for line in lines:
            if line.x2 <= left or line.x1 >= right or line.y2 <= top or line.y1 >= bottom:
                continue
            if line.score < 0.2:
                continue
            filtered.append(line)
        filtered.sort(key=self._line_sort_key)
        return filtered

    def _find_anchor_line(self, lines: list[OCRLine], question_no: int) -> OCRLine | None:
        expected = str(question_no)
        for line in sorted(lines, key=self._line_sort_key):
            match = QUESTION_NO_RE.match(line.text.strip())
            if match and expected in match.group(1):
                return line
        return min(lines, key=self._line_sort_key) if lines else None

    def _split_question_no_text(self, text: str) -> tuple[str, str]:
        match = QUESTION_NO_RE.match(text.strip())
        if not match:
            stripped = text.strip()
            return stripped, ""
        anchor = match.group(1).strip()
        remainder = text.strip()[match.end():].strip()
        return anchor, remainder

    def _lines_in_region(self, lines: list[OCRLine], region: dict, min_ratio: float = 0.45) -> list[OCRLine]:
        bbox = self._region_bbox(region)
        return [
            line
            for line in lines
            if self._intersection_ratio([line.x1, line.y1, line.x2, line.y2], bbox) >= min_ratio
            or self._point_in_bbox(((line.x1 + line.x2) // 2, (line.y1 + line.y2) // 2), bbox)
        ]

    def _overlaps_any(self, line: OCRLine, regions: list[dict]) -> bool:
        bbox = [line.x1, line.y1, line.x2, line.y2]
        return any(self._intersection_ratio(bbox, self._region_bbox(region)) > 0.25 for region in regions)

    def _intersection_ratio(self, first: list[int], second: list[int]) -> float:
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area = max(1, (first[2] - first[0]) * (first[3] - first[1]))
        return inter / area

    def _point_in_bbox(self, point: tuple[int, int], bbox: list[int]) -> bool:
        return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]

    def _region_bbox(self, region: dict) -> list[int]:
        return [int(region["x"]), int(region["y"]), int(region["x"] + region["w"]), int(region["y"] + region["h"])]

    def _bbox_to_region(self, bbox: list[int]) -> dict:
        return {"x": int(bbox[0]), "y": int(bbox[1]), "w": int(bbox[2] - bbox[0]), "h": int(bbox[3] - bbox[1])}

    def _column_index_for_bbox(self, bbox: list[int], column_bands: list[tuple[int, int]]) -> int | None:
        if not column_bands:
            return None
        center_x = (bbox[0] + bbox[2]) / 2
        for index, (left, right) in enumerate(column_bands):
            if left <= center_x <= right:
                return index
        return None

    def _line_key(self, line: OCRLine) -> tuple:
        return (line.text, line.x1, line.y1, line.x2, line.y2)

    def _line_sort_key(self, line: OCRLine) -> tuple[int, int, str]:
        return (line.y1, line.x1, line.text)
