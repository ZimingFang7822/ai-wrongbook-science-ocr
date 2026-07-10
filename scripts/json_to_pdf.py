#!/usr/bin/env python3
"""
将 structured_ocr.json 重建为 PDF，保持原有空间结构。

核心思路：
- PDF 页面尺寸 = 原始扫描图尺寸（2344×1658 pt），1:1 坐标映射
- 每个元素按其 bbox 原始坐标放置在 PDF 页面上
- 文本元素：用 reportlab canvas drawString 直接绘制
- 公式元素：用 matplotlib mathtext 渲染为 PNG，再 drawImage 到 bbox 位置
- 混合元素：文本 + 公式图片分别放置

坐标系转换：图像用左上角原点，PDF 用左下角原点，需要 Y 翻转。
"""

import argparse
import io
import json
import os
import re
import sys
from typing import Optional

# 确保输出用 UTF-8
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from PIL import Image as PILImage

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# ══════════════════════════════════════════════════════════════
#  字体设置
# ══════════════════════════════════════════════════════════════

CJK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",       # 微软雅黑
    "C:/Windows/Fonts/simhei.ttf",      # 黑体
    "C:/Windows/Fonts/simsun.ttc",      # 宋体
]

def find_font_file() -> Optional[str]:
    """找到可用的中文字体文件，优先 .ttf（兼容性更好）。"""
    # 优先 .ttf
    for p in ["C:/Windows/Fonts/simhei.ttf"]:
        if os.path.exists(p):
            return p
    # 然后 .ttc
    for p in CJK_FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None

FONT_FILE = find_font_file()
print(f"[INFO] Font file: {FONT_FILE}")

# ── reportlab 字体注册 ──
RL_FONT_NAME = "Helvetica"
if FONT_FILE:
    try:
        if FONT_FILE.endswith(".ttc"):
            pdfmetrics.registerFont(TTFont("CJK", FONT_FILE, subfontIndex=0))
        else:
            pdfmetrics.registerFont(TTFont("CJK", FONT_FILE))
        RL_FONT_NAME = "CJK"
        print(f"[INFO] reportlab font: {RL_FONT_NAME}")
    except Exception as e:
        print(f"[WARN] reportlab font registration failed: {e}")

# ── matplotlib 字体设置 ──
MPL_FONT_FAMILY = None
if FONT_FILE:
    try:
        fontManager.addfont(FONT_FILE)
        fp = FontProperties(fname=FONT_FILE)
        MPL_FONT_FAMILY = fp.get_name()
        matplotlib.rcParams["font.sans-serif"] = [MPL_FONT_FAMILY, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        print(f"[INFO] matplotlib font family: {MPL_FONT_FAMILY}")
    except Exception as e:
        print(f"[WARN] matplotlib font setup failed: {e}")

# mathtext 用 Computer Modern（标准数学字体）
matplotlib.rcParams["mathtext.fontset"] = "cm"


# ══════════════════════════════════════════════════════════════
#  LaTeX 预处理
# ══════════════════════════════════════════════════════════════

def strip_latex_delimiters(latex_str: str) -> str:
    """去掉 \\[...\\], \\(...\\), $...$ 等定界符。"""
    s = latex_str.strip()
    for pat in [r"^\\\[(.*)\\\]$", r"^\\\((.*)\\\)$", r"^\$\$(.*)\$\$$", r"^\$(.*)\$$"]:
        m = re.match(pat, s, re.DOTALL)
        if m:
            return m.group(1).strip()
    return s


def has_cjk(text: str) -> bool:
    """检查字符串是否包含 CJK 字符。"""
    return any('\u4e00' <= ch <= '\u9fff' for ch in text)


def preprocess_latex(expr: str) -> tuple[str, list[str]]:
    """
    将 LaTeX 预处理为 matplotlib mathtext 兼容格式。
    返回 (处理后的数学表达式, 提取出的CJK文本片段列表)。

    主要处理：
    - \\limits → 删除（mathtext 自动处理上下标位置）
    - \\text{CJK} → 提取 CJK 文本，数学部分用占位符
    - \\therefore → 替换为 ∴（作为普通文本处理）
    - \\vert → |
    """
    cjk_parts = []
    result = expr

    # 处理 \text{...} 中的内容
    def replace_text(m):
        content = m.group(1)
        if has_cjk(content):
            cjk_parts.append(content)
            return r"\,"  # 用薄空格占位
        else:
            return r"\mathrm{" + content + "}"

    result = re.sub(r"\\text\{([^}]*)\}", replace_text, result)

    # \limits → 删除
    result = result.replace(r"\limits", "")

    # \therefore → 删除（mathtext 不支持）
    result = result.replace(r"\therefore", r"\ ")

    # \vert → |
    result = result.replace(r"\vert", "|")

    # \partial → \partial (mathtext 支持)

    # \div → \div (mathtext 支持)

    # \backslash → \textbackslash 不支持，用 \\
    result = result.replace(r"\backslash", "\\")

    # 处理裸露的 CJK 字符（不在 \text 中的）
    # 将 CJK 字符提取出来，替换为空格
    def extract_cjk(m):
        cjk_parts.append(m.group(0))
        return " "

    result = re.sub(r"[\u4e00-\u9fff]+", extract_cjk, result)

    return result, cjk_parts


def render_latex_to_png(latex_str: str, fontsize: int = 20, dpi: int = 200) -> Optional[bytes]:
    """
    用 matplotlib mathtext 把 LaTeX 渲染成 PNG。
    返回 PNG bytes，失败返回 None。
    """
    raw = latex_str
    expr = strip_latex_delimiters(raw)

    if not expr:
        return None

    # 预处理
    expr_clean, cjk_parts = preprocess_latex(expr)

    # mathtext 需要 $...$ 包裹
    math_expr = f"${expr_clean}$"

    try:
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(
            0, 0, math_expr,
            fontsize=fontsize,
            color="black",
        )
        buf = io.BytesIO()
        fig.savefig(
            buf, format="png", dpi=dpi,
            bbox_inches="tight", pad_inches=0.08,
            transparent=True,
        )
        plt.close(fig)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        print(f"  [WARN] mathtext render failed: {e}")
        print(f"         expr: {math_expr[:100]}")
        plt.close("all")
        return None


# ══════════════════════════════════════════════════════════════
#  PDF 生成（canvas 精确定位模式）
# ══════════════════════════════════════════════════════════════

def build_pdf(
    json_path: str,
    output_pdf: str,
    *,
    use_patches: bool = False,
    use_image_patches: bool = False,
):
    """读取 JSON，按原始空间布局生成 PDF。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    page = data["pages"][0]
    page_w = page["page_width"]    # 2344
    page_h = page["page_height"]   # 1658
    elements = _prepare_semantic_elements(page["elements"])

    print(f"[INFO] Page: {page_w} x {page_h}, Elements: {len(elements)}")

    # 创建 canvas，页面尺寸 = 原始像素尺寸（1:1 映射）
    c = canvas.Canvas(output_pdf, pagesize=(page_w, page_h))

    # 绘制白色背景
    c.setFillColor(colors.white)
    c.rect(0, 0, page_w, page_h, fill=1, stroke=0)

    # 绘制浅灰色边框
    c.setStrokeColor(colors.HexColor("#CCCCCC"))
    c.setLineWidth(1)
    c.rect(2, 2, page_w - 4, page_h - 4, fill=0, stroke=1)

    # ── 遍历元素，按 bbox 定位绘制 ──
    text_count = 0
    latex_count = 0
    mixed_count = 0
    fail_count = 0

    for e in sorted(elements, key=lambda x: x["reading_order"]):
        bbox = e["bbox"]
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        # Y 翻转：图像坐标 → PDF 坐标
        # 图像 y1 是从顶部算的，PDF y 是从底部算的
        pdf_y = page_h - y2  # bbox 底边在 PDF 中的 y 坐标

        ct = e["content_type"]
        ocr_text = e.get("ocr_text", "")
        if not _is_renderable_ocr_text(ocr_text):
            ocr_text = ""
        latex = e.get("latex")

        # Patch mode is available for visual debugging. Semantic reconstruction
        # uses OCR text/LaTeX for text elements and only keeps figure-like
        # elements as images.
        image_patch = e.get("image_patch")
        should_draw_patch = use_patches or (use_image_patches and ct == "image")
        if should_draw_patch and image_patch and os.path.isfile(image_patch):
            c.drawImage(image_patch, x1, pdf_y, width=w, height=h, mask="auto")
            continue

        if ct == "text":
            # ── 纯文本：直接在 canvas 上绘制 ──
            if ocr_text and ocr_text.strip():
                text_count += 1
                # 字号根据 bbox 高度估算（大约 70%）
                font_size = max(8, min(h * 0.65, 36))
                c.setFillColor(colors.HexColor("#1a1a1a"))

                # 在 bbox 左下角绘制文本
                # drawString 的 y 是基线位置，需要上移大约 font_size * 0.2
                text_y = pdf_y + h * 0.15
                _draw_fitted_text(c, ocr_text, x1, text_y, w, font_size)

        elif ct == "latex":
            # ── 纯公式：渲染为图片后放置在 bbox 位置 ──
            if latex:
                latex_count += 1
                img_bytes = render_latex_to_png(latex, fontsize=20, dpi=200)
                if img_bytes:
                    _draw_image_in_bbox(c, img_bytes, x1, pdf_y, w, h, dpi=200)
                else:
                    # 渲染失败：显示原始 LaTeX 文本
                    fail_count += 1
                    font_size = max(8, min(h * 0.5, 20))
                    c.setFont("Courier", font_size)
                    c.setFillColor(colors.HexColor("#8B0000"))
                    # 背景
                    c.setFillColor(colors.HexColor("#FFF8F0"))
                    c.rect(x1, pdf_y, w, h, fill=1, stroke=0)
                    c.setFillColor(colors.HexColor("#8B0000"))
                    c.drawString(x1 + 2, pdf_y + h * 0.2, latex[:60])

        elif ct == "mixed_text_formula":
            # ── 混合：文本 + 公式 ──
            mixed_count += 1
            # 先画文本
            if ocr_text and ocr_text.strip():
                font_size = max(8, min(h * 0.5, 24))
                c.setFillColor(colors.HexColor("#1a1a1a"))
                _draw_fitted_text(c, ocr_text, x1, pdf_y + h * 0.5, w, font_size)

            # 再画公式（放在 bbox 右半部分或下方）
            if latex:
                img_bytes = render_latex_to_png(latex, fontsize=18, dpi=200)
                if img_bytes:
                    # 公式放在 bbox 下半部分
                    _draw_image_in_bbox(c, img_bytes, x1, pdf_y, w, h * 0.6, dpi=200)
                else:
                    fail_count += 1
                    font_size = max(6, min(h * 0.3, 12))
                    c.setFont("Courier", font_size)
                    c.setFillColor(colors.HexColor("#8B0000"))
                    c.drawString(x1, pdf_y, latex[:60])

        else:
            # 未知类型，按文本处理
            if ocr_text and ocr_text.strip():
                font_size = max(8, min(h * 0.5, 20))
                c.setFont(RL_FONT_NAME, font_size)
                c.setFillColor(colors.HexColor("#666666"))
                c.drawString(x1, pdf_y + h * 0.2, ocr_text)

    c.showPage()
    c.save()

    print(f"\n[OK] PDF generated: {output_pdf}")
    print(f"     Text: {text_count}, LaTeX: {latex_count}, Mixed: {mixed_count}, Failed: {fail_count}")


def _draw_fitted_text(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    available_width: float,
    font_size: float,
) -> None:
    """Draw one OCR line at the largest font size that fits its source bbox."""
    size = float(font_size)
    while size > 6 and pdfmetrics.stringWidth(text, RL_FONT_NAME, size) > available_width:
        size -= 0.5
    c.setFont(RL_FONT_NAME, max(6, size))
    c.drawString(x, y, text)


def _is_renderable_ocr_text(text: str) -> bool:
    """Exclude known OCR-adapter diagnostics that are not document content."""
    lowered = text.lower()
    return not any(token in lowered for token in (
        "structured_ocr_reocr",
        "header_image",
        "footer_image",
        "<div",
        "<img ",
    ))


def _prepare_semantic_elements(elements: list[dict]) -> list[dict]:
    """Merge shared anchor bboxes and remove duplicate mixed-line OCR output."""
    prepared = [dict(item) for item in elements]
    by_bbox: dict[tuple[int, int, int, int], list[dict]] = {}
    for item in prepared:
        by_bbox.setdefault(tuple(item["bbox"]), []).append(item)

    skipped_ids: set[str] = set()
    for group in by_bbox.values():
        question_no = next((item for item in group if item.get("type") == "question_no"), None)
        inline_stem = next(
            (
                item for item in group
                if item.get("type") == "stem" and item.get("subtype") == "anchor_inline_stem"
            ),
            None,
        )
        if question_no is not None and inline_stem is not None:
            inline_stem["ocr_text"] = f"{question_no.get('ocr_text', '').strip()} {inline_stem.get('ocr_text', '').strip()}".strip()
            skipped_ids.add(question_no["element_id"])
        if inline_stem is not None:
            for item in group:
                if item.get("type") != "answer":
                    continue
                text = item.get("ocr_text", "").strip()
                if text and re.match(r"^\d+[\.、]", text):
                    skipped_ids.add(item["element_id"])

    return [item for item in prepared if item["element_id"] not in skipped_ids]


def _draw_image_in_bbox(c: canvas.Canvas, png_bytes: bytes,
                         x: float, y: float, bbox_w: float, bbox_h: float,
                         dpi: int = 200):
    """
    将 PNG 图片按比例缩放后绘制在指定 bbox 内，居中对齐。
    """
    buf = io.BytesIO(png_bytes)
    pil_img = PILImage.open(buf)
    img_w_px, img_h_px = pil_img.size

    # 图片原始尺寸（转 point）
    img_w_pt = img_w_px / dpi * 72.0
    img_h_pt = img_h_px / dpi * 72.0

    # 计算缩放比例：适应 bbox，保持宽高比
    if img_w_pt <= 0 or img_h_pt <= 0:
        buf.seek(0)
        c.drawImage(ImageReader(buf), x, y, width=bbox_w, height=bbox_h)
        return

    scale_w = bbox_w / img_w_pt if img_w_pt > 0 else 1.0
    scale_h = bbox_h / img_h_pt if img_h_pt > 0 else 1.0
    scale = min(scale_w, scale_h)

    # 不放大太多（最多 1.5 倍）
    scale = min(scale, 1.5)

    final_w = img_w_pt * scale
    final_h = img_h_pt * scale

    # 居中放置在 bbox 内
    draw_x = x + (bbox_w - final_w) / 2
    draw_y = y + (bbox_h - final_h) / 2

    buf.seek(0)
    c.drawImage(ImageReader(buf), draw_x, draw_y, width=final_w, height=final_h)


# ══════════════════════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild structured OCR JSON as a PDF")
    parser.add_argument("json_path", help="Path to the structured OCR JSON")
    parser.add_argument("output_pdf", help="Output PDF path")
    parser.add_argument(
        "--use-patches",
        action="store_true",
        help="Render all saved element crops at their original bboxes (visual debugging only)",
    )
    parser.add_argument(
        "--use-image-patches",
        action="store_true",
        help="Keep only figure/table/chart crops; render text and formulas from OCR results",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_pdf)), exist_ok=True)
    build_pdf(
        args.json_path,
        args.output_pdf,
        use_patches=args.use_patches,
        use_image_patches=args.use_image_patches,
    )
