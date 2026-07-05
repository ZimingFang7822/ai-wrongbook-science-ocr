# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.font_manager import FontProperties
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCAN_PATH = ROOT / "data" / "demo" / "scans" / "new" / "221_11.jpg"
PARTITION_PATH = ROOT / "data" / "demo" / "generated" / "partitions" / "doclayout_221_11_v2" / "221_11_partition.json"
STRUCTURED_PATH = ROOT / "data" / "demo" / "generated" / "structured_ocr" / "batch_verify_elite" / "221_11" / "221_11_structured_ocr.json"
OUTPUT_PATH = ROOT / "data" / "demo" / "generated" / "reports" / "ocr_old_vs_new_221_11_strong.png"

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD_PATH = Path(r"C:\Windows\Fonts\msyhbd.ttc")

OLD_ROUTE_TEXT = {
    "Q1": "1.2×0.4×4 = 0.48×4 = 1.92(m²) 答：制作一节通风管少用铁板1.92m²。",
    "Q2": "5.5×3.2×2+4.8×3.2×2+5.5×4.8 92.32-(5.2+4.8) =35.2+30.72+26.4 =92.32-10 =92.32(m²) =82.32(m²) 答：刷白部分面积是82.32m²。",
    "Q3": "25×12+12×2.4×2+25×2.4×2 =300+57.6+120 477.6÷0.04=11940(块) =477.6(m²) 答：更换面积是11940m²；至少需要11940块。20cm=0.2m 0.2×0.2=0.04(m²)",
}

TAG_STYLE = {
    "formula": {"bg": "#fee2e2", "fg": "#b91c1c", "label": "答案|公式"},
    "hybrid": {"bg": "#fef3c7", "fg": "#a16207", "label": "答案|混合"},
    "text": {"bg": "#dbeafe", "fg": "#1d4ed8", "label": "答案|文本"},
}


def _font(size: int, bold: bool = False) -> FontProperties:
    path = FONT_BOLD_PATH if bold else FONT_PATH
    return FontProperties(fname=str(path), size=size)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _wrap(text: str, width: int) -> str:
    return "\n".join(
        textwrap.wrap(
            text.strip(),
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
        )
    )


def _question_crop(image: Image.Image, region: dict, pad: int = 10) -> Image.Image:
    x1 = max(0, int(region["x"]) - pad)
    y1 = max(0, int(region["y"]) - pad)
    x2 = min(image.width, int(region["x"] + region["w"]) + pad)
    y2 = min(image.height, int(region["y"] + region["h"]) + pad)
    return image.crop((x1, y1, x2, y2))


def _structured_answers(structured: dict, question_id: str) -> list[dict]:
    items = [
        item
        for item in structured["elements"]
        if item.get("parent_question_id") == question_id and item.get("type") == "answer"
    ]
    items.sort(key=lambda item: (int(item.get("reading_order", 0)), item["bbox"][1], item["bbox"][0]))
    return items


def _safe_formula(expr: str) -> str:
    expr = (expr or "").strip()
    if not expr:
        return ""
    expr = expr.replace("×", r"\times").replace("÷", r"\div")
    expr = expr.replace("（", "(").replace("）", ")")
    expr = expr.replace("㎡", r"m^{2}").replace("m²", r"m^{2}")
    expr = expr.replace(" ", "")
    expr = expr.replace("、", ".").replace("，", ",")
    return expr


def _is_renderable_formula(expr: str) -> bool:
    if not expr:
        return False
    if re.search(r"[\u4e00-\u9fff]", expr):
        return False
    if "\\mathrm" in expr:
        return False
    allowed = re.compile(r"^[0-9a-zA-Z\\\^\_\+\-\=\(\)\{\}\.\,\s]+$")
    return bool(allowed.match(expr))


def _draw_formula_or_text(ax, x: float, y: float, item: dict, width: int) -> float:
    tags = set(item.get("metadata", {}).get("semantic_tags", []))
    text = (item.get("ocr_text") or "").strip()
    latex = _safe_formula(item.get("latex") or text)
    if "formula" in tags and _is_renderable_formula(latex):
        try:
            ax.text(x, y, f"${latex}$", fontsize=12, color="#0f172a", va="top")
            return y - 0.066
        except Exception:
            pass

    wrapped = _wrap(text, width)
    ax.text(x, y, wrapped, fontproperties=_font(11), color="#0f172a", va="top")
    return y - 0.037 * max(1, wrapped.count("\n") + 1)


def _pick_tag(item: dict) -> dict[str, str]:
    tags = set(item.get("metadata", {}).get("semantic_tags", []))
    if "hybrid" in tags:
        return TAG_STYLE["hybrid"]
    if "formula" in tags:
        return TAG_STYLE["formula"]
    return TAG_STYLE["text"]


def _add_card(ax, xy: tuple[float, float], wh: tuple[float, float], face: str, edge: str, lw: float = 1.2) -> None:
    ax.add_patch(
        patches.FancyBboxPatch(
            xy,
            wh[0],
            wh[1],
            boxstyle="round,pad=0.006,rounding_size=0.02",
            linewidth=lw,
            edgecolor=edge,
            facecolor=face,
        )
    )


def main() -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    partition = _load_json(PARTITION_PATH)
    structured = _load_json(STRUCTURED_PATH)
    image = Image.open(SCAN_PATH).convert("RGB")

    question_regions = {
        f"Q{item['question_no']}": item
        for item in partition["question_regions"]
        if int(item["question_no"]) in {1, 2, 3}
    }
    structured_counts = {
        qid: len(_structured_answers(structured, qid))
        for qid in ("Q1", "Q2", "Q3")
    }

    fig = plt.figure(figsize=(18, 10.5), dpi=200, facecolor="#eef4ff")
    root_ax = fig.add_axes([0, 0, 1, 1])
    root_ax.axis("off")

    _add_card(root_ax, (0.02, 0.025), (0.96, 0.95), face="white", edge="#dbe4f0", lw=1.4)

    root_ax.text(0.045, 0.945, "旧 OCR 路线 vs 新结构化 OCR 路线", fontproperties=_font(26, bold=True), color="#0f172a", va="top")
    root_ax.text(
        0.045,
        0.905,
        "样例：221_11.jpg    目标：突出“老方案把整段答题内容挤成一坨文本；新方案能按元素拆分并标准化标注”。",
        fontproperties=_font(12),
        color="#475569",
        va="top",
    )

    stat_cards = [
        ("旧方案输出", "3 段", "每题只得到 1 个大文本块", "#fff1f2", "#be123c"),
        ("新方案输出", str(sum(structured_counts.values())), "拆成多个答案元素", "#ecfdf5", "#047857"),
        ("标签粒度", "3 类", "答案|文本 / 答案|混合 / 答案|公式", "#eff6ff", "#1d4ed8"),
    ]
    for idx, (title, number, sub, bg, fg) in enumerate(stat_cards):
        x = 0.045 + idx * 0.305
        _add_card(root_ax, (x, 0.79), (0.275, 0.085), face=bg, edge=bg, lw=0.0)
        root_ax.text(x + 0.014, 0.855, title, fontproperties=_font(11), color=fg, va="top")
        root_ax.text(x + 0.014, 0.826, number, fontproperties=_font(24, bold=True), color=fg, va="top")
        root_ax.text(x + 0.072, 0.822, sub, fontproperties=_font(12), color=fg, va="top")

    headers = [
        ("原题区域", 0.045, "#0f172a"),
        ("旧方案输出：整题 OCR 后挤成一行", 0.325, "#b91c1c"),
        ("新方案输出：按元素拆分 + 类型标注", 0.655, "#047857"),
    ]
    for label, x, color in headers:
        root_ax.text(x, 0.74, label, fontproperties=_font(16, bold=True), color=color, va="top")

    row_tops = [0.69, 0.455, 0.235]
    row_height = 0.165

    for idx, qid in enumerate(("Q1", "Q2", "Q3")):
        top = row_tops[idx]
        bottom = top - row_height

        root_ax.text(0.045, top, qid, fontproperties=_font(15, bold=True), color="#0f172a", va="top")
        root_ax.add_line(plt.Line2D([0.045, 0.955], [bottom - 0.012, bottom - 0.012], color="#e2e8f0", linewidth=1.0))

        crop = _question_crop(image, question_regions[qid], pad=8)
        ax_img = fig.add_axes([0.045, bottom, 0.24, row_height])
        ax_img.imshow(crop)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.0)

        ax_old = fig.add_axes([0.325, bottom, 0.27, row_height])
        ax_old.axis("off")
        _add_card(ax_old, (0.0, 0.0), (1.0, 1.0), face="#fff7f7", edge="#ef4444", lw=1.5)
        ax_old.text(0.03, 0.92, "整题区域直接 OCR", fontproperties=_font(10, bold=True), color="#991b1b", va="top")
        ax_old.text(0.03, 0.82, _wrap(OLD_ROUTE_TEXT[qid], 30), fontproperties=_font(12), color="#111827", va="top")

        ax_new = fig.add_axes([0.655, bottom, 0.30, row_height])
        ax_new.axis("off")
        _add_card(ax_new, (0.0, 0.0), (1.0, 1.0), face="#f7fffb", edge="#10b981", lw=1.5)
        ax_new.text(
            0.03,
            0.92,
            f"拆出 {structured_counts[qid]} 个答案元素",
            fontproperties=_font(10, bold=True),
            color="#065f46",
            va="top",
        )

        y = 0.82
        for item in _structured_answers(structured, qid):
            style = _pick_tag(item)
            tag_h = 0.06
            ax_new.add_patch(
                patches.FancyBboxPatch(
                    (0.03, y - 0.040),
                    0.24,
                    tag_h,
                    boxstyle="round,pad=0.004,rounding_size=0.02",
                    linewidth=0,
                    facecolor=style["bg"],
                )
            )
            ax_new.text(0.048, y - 0.006, style["label"], fontproperties=_font(9), color=style["fg"], va="top")
            y = _draw_formula_or_text(ax_new, 0.31, y, item, width=24)
            y -= 0.008
            if y < 0.07:
                break

    _add_card(root_ax, (0.045, 0.028), (0.91, 0.042), face="#0f172a", edge="#0f172a", lw=0.0)
    root_ax.text(
        0.06,
        0.049,
        "汇报结论：旧路线只能输出“整段大文本”，而新路线已经能输出“按答案元素拆分、并区分文本 / 混合 / 公式的标准化结果”。",
        fontproperties=_font(11),
        color="white",
        va="center",
    )

    fig.savefig(OUTPUT_PATH, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(main())
