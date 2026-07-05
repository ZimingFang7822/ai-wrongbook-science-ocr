# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SCAN_PATH = ROOT / "data" / "demo" / "scans" / "new" / "221_11.jpg"
PARTITION_PATH = ROOT / "data" / "demo" / "generated" / "partitions" / "doclayout_221_11_v2" / "221_11_partition.json"
STRUCTURED_PATH = ROOT / "data" / "demo" / "generated" / "structured_ocr" / "batch_verify_elite" / "221_11" / "221_11_structured_ocr.json"
OUTPUT_PATH = ROOT / "data" / "demo" / "generated" / "reports" / "ocr_cover_q1.png"

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

OLD_ROUTE_TEXT = "1.2×0.4×4 = 0.48×4 = 1.92(m²) 答：制作一节通风管少用铁板1.92m²。"

BG = "#eef4ff"
CARD = "#ffffff"
TEXT = "#0f172a"
MUTED = "#52627a"
LINE = "#dbe4f0"
OLD_MAIN = "#c81e1e"
OLD_BG = "#fff4f4"
NEW_MAIN = "#047857"
NEW_BG = "#f2fffa"
TAG_FORMULA_BG = "#fee2e2"
TAG_FORMULA_FG = "#b91c1c"
TAG_HYBRID_BG = "#fef3c7"
TAG_HYBRID_FG = "#a16207"
TAG_TEXT_BG = "#dbeafe"
TAG_TEXT_FG = "#1d4ed8"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size=size)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _question_crop(image: Image.Image, region: dict, pad: int = 10) -> Image.Image:
    x1 = max(0, int(region["x"]) - pad)
    y1 = max(0, int(region["y"]) - pad)
    x2 = min(image.width, int(region["x"] + region["w"]) + pad)
    y2 = min(image.height, int(region["y"] + region["h"]) + pad)
    return image.crop((x1, y1, x2, y2))


def _structured_answers(structured: dict) -> list[dict]:
    items = [
        item
        for item in structured["elements"]
        if item.get("parent_question_id") == "Q1" and item.get("type") == "answer"
    ]
    items.sort(key=lambda item: (int(item.get("reading_order", 0)), item["bbox"][1], item["bbox"][0]))
    return items


def _normalize_formula_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("\\times", "×")
    text = text.replace("\\div", "÷")
    text = text.replace("m^{2}", "m²")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("  ", " ")
    return text


def _normalize_answer(item: dict) -> tuple[str, str]:
    tags = set(item.get("metadata", {}).get("semantic_tags", []))
    if "hybrid" in tags:
        label = "答案|混合"
    elif "formula" in tags:
        label = "答案|公式"
    else:
        label = "答案|文本"
    return label, _normalize_formula_text(item.get("ocr_text", ""))


def _wrap_text(text: str, width: int) -> str:
    return "\n".join(
        textwrap.wrap(
            text,
            width=width,
            break_long_words=True,
            break_on_hyphens=False,
        )
    )


def _draw_round_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, outline: str, radius: int = 28, width: int = 3) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _fit_image(image: Image.Image, max_size: tuple[int, int]) -> Image.Image:
    image = image.copy()
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    return image


def main() -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    partition = _load_json(PARTITION_PATH)
    structured = _load_json(STRUCTURED_PATH)
    image = Image.open(SCAN_PATH).convert("RGB")

    q1_region = next(item for item in partition["question_regions"] if int(item["question_no"]) == 1)
    crop = _fit_image(_question_crop(image, q1_region, pad=8), (1240, 150))
    answers = [_normalize_answer(item) for item in _structured_answers(structured)]

    canvas = Image.new("RGB", (1600, 900), BG)
    draw = ImageDraw.Draw(canvas)

    _draw_round_box(draw, (30, 28, 1570, 872), CARD, "#cfdced", radius=30, width=3)

    title_font = _font(38, bold=True)
    subtitle_font = _font(16)
    section_font = _font(18, bold=True)
    card_title_font = _font(24, bold=True)
    card_sub_font = _font(18, bold=True)
    body_font = _font(17)
    old_text_font = _font(20)
    answer_font = _font(18)
    footer_label_font = _font(18, bold=True)
    footer_font = _font(20)

    draw.text((70, 56), "同一题目，两种 OCR 结果", fill=TEXT, font=title_font)
    draw.text(
        (70, 108),
        "上面是原题，下面左边是旧方案，右边是新方案。这里重点看“可读性”和“结构化输出”。",
        fill=MUTED,
        font=subtitle_font,
    )

    _draw_round_box(draw, (70, 142, 1530, 330), "#f8fbff", LINE, radius=24, width=2)
    draw.text((95, 162), "原题区域", fill=TEXT, font=section_font)
    crop_x = 95 + (1410 - crop.width) // 2
    crop_y = 196
    canvas.paste(crop, (crop_x, crop_y))

    draw.line((800, 360, 800, 748), fill=LINE, width=3)

    draw.text((70, 360), "旧方案：整题 OCR 后挤成一段", fill=OLD_MAIN, font=card_title_font)
    draw.text((835, 360), "新方案：按元素拆分 + 类型标注", fill=NEW_MAIN, font=card_title_font)

    _draw_round_box(draw, (70, 410, 765, 748), OLD_BG, "#ef4444", radius=28, width=3)
    _draw_round_box(draw, (835, 410, 1530, 748), NEW_BG, "#10b981", radius=28, width=3)

    draw.text((100, 440), "只得到 1 段大文本", fill=OLD_MAIN, font=card_sub_font)
    draw.text((100, 478), "公式、结论、答案全挤在一起", fill="#7f1d1d", font=body_font)
    draw.text((100, 506), "后续很难直接做结构化处理", fill="#7f1d1d", font=body_font)

    old_block = _wrap_text(OLD_ROUTE_TEXT, 24)
    draw.multiline_text((100, 560), old_block, fill=TEXT, font=old_text_font, spacing=10)

    draw.text((865, 440), "同一题拆出 4 个答案元素", fill=NEW_MAIN, font=card_sub_font)
    draw.text((865, 478), "公式是公式，答案是答案", fill="#065f46", font=body_font)
    draw.text((865, 506), "还能进一步区分“公式 / 混合 / 文本”", fill="#065f46", font=body_font)

    row_y = 558
    row_h = 38
    tag_w = 118
    gap = 18
    content_x = 865 + tag_w + gap
    for label, value in answers:
        if label == "答案|公式":
            tag_bg, tag_fg = TAG_FORMULA_BG, TAG_FORMULA_FG
        elif label == "答案|混合":
            tag_bg, tag_fg = TAG_HYBRID_BG, TAG_HYBRID_FG
        else:
            tag_bg, tag_fg = TAG_TEXT_BG, TAG_TEXT_FG

        _draw_round_box(draw, (865, row_y, 865 + tag_w, row_y + row_h), tag_bg, tag_bg, radius=12, width=1)
        draw.text((880, row_y + 6), label, fill=tag_fg, font=_font(15, bold=True))

        wrapped = _wrap_text(value, 22)
        draw.multiline_text((content_x, row_y - 2), wrapped, fill=TEXT, font=answer_font, spacing=6)
        row_y += 54 if "\n" not in wrapped else 78

    _draw_round_box(draw, (70, 786, 1530, 850), "#0f172a", "#0f172a", radius=24, width=1)
    draw.text((95, 808), "汇报结论", fill="white", font=footer_label_font)
    draw.text(
        (235, 808),
        "旧路线输出的是“大段文本”，新路线输出的是“可直接用的结构化 OCR 元素”。",
        fill="white",
        font=footer_font,
    )

    canvas.save(OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(main())
