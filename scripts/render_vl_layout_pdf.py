import argparse
import io
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image
from matplotlib.font_manager import FontProperties, fontManager


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from src.config import Settings  # noqa: E402
from src.services.ocr.factory import build_ocr_adapter  # noqa: E402


FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simsun.ttc"),
]


def resolve_fonts() -> tuple[str, Path | None]:
    for candidate in FONT_CANDIDATES:
        if not candidate.exists():
            continue
        try:
            if candidate.suffix.lower() == ".ttc":
                pdfmetrics.registerFont(TTFont("CJK", str(candidate), subfontIndex=0))
            else:
                pdfmetrics.registerFont(TTFont("CJK", str(candidate)))
            try:
                fontManager.addfont(str(candidate))
            except Exception:
                pass
            return "CJK", candidate
        except Exception:
            continue
    return "Helvetica", None


def wrap_text(text: str, font_name: str, font_size: float, max_width: float) -> list[str]:
    paragraphs = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[str] = []
    for paragraph in paragraphs:
        raw = paragraph.strip()
        if not raw:
            lines.append("")
            continue
        current = ""
        for ch in raw:
            proposal = current + ch
            width = pdfmetrics.stringWidth(proposal, font_name, font_size)
            if current and width > max_width:
                lines.append(current)
                current = ch
            else:
                current = proposal
        if current:
            lines.append(current)
    return lines


def fit_text_to_box(text: str, font_name: str, box_width: float, box_height: float) -> tuple[float, list[str]]:
    max_size = max(8.0, min(20.0, box_height * 0.45))
    min_size = 6.0
    font_size = max_size
    while font_size >= min_size:
        lines = wrap_text(text, font_name, font_size, box_width)
        leading = font_size * 1.2
        if lines and len(lines) * leading <= box_height + 2:
            return font_size, lines
        font_size -= 0.5
    return min_size, wrap_text(text, font_name, min_size, box_width)


def humanize_math_text(text: str) -> str:
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    value = value.replace("$$", "")
    value = value.replace("$", "")
    value = value.replace("\\limits", "")
    value = value.replace("\\left", "")
    value = value.replace("\\right", "")
    value = value.replace("\\quad", "  ")
    value = value.replace("\\qquad", "    ")
    value = value.replace("\\,", " ")
    value = value.replace("\\;", " ")
    value = value.replace("\\:", " ")
    value = value.replace("\\!", "")
    value = value.replace("\\\\", "\n")

    replacements = {
        r"\int": "∫",
        r"\lim": "lim",
        r"\infty": "∞",
        r"\varepsilon": "ε",
        r"\epsilon": "ε",
        r"\alpha": "α",
        r"\beta": "β",
        r"\gamma": "γ",
        r"\pi": "π",
        r"\sqrt": "√",
        r"\neq": "≠",
        r"\geq": "≥",
        r"\leq": "≤",
        r"\to": "→",
        r"\therefore": "∴",
        r"\because": "∵",
        r"\cup": "∪",
        r"\in": "∈",
        r"\operatorname": "",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)

    patterns = [
        (r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)"),
        (r"√\{([^{}]+)\}", r"√(\1)"),
        (r"\\text\{([^{}]+)\}", r"\1"),
        (r"\\mathrm\{([^{}]+)\}", r"\1"),
        (r"\\mathbb\{([^{}]+)\}", r"\1"),
        (r"_\{([^{}]+)\}", r"_\1"),
        (r"\^\{([^{}]+)\}", r"^\1"),
    ]
    changed = True
    while changed:
        changed = False
        for pattern, repl in patterns:
            new_value = re.sub(pattern, repl, value)
            if new_value != value:
                value = new_value
                changed = True

    value = value.replace("{", "")
    value = value.replace("}", "")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def render_block_to_png(
    text: str,
    box_width: float,
    box_height: float,
    font_path: Path | None,
) -> bytes | None:
    display_text = humanize_math_text(text)
    if not display_text:
        return None
    dpi = 144
    fig_width = max(1.0, box_width / dpi)
    fig_height = max(0.5, box_height / dpi)
    font_props = FontProperties(fname=str(font_path)) if font_path is not None else None

    for font_size in range(int(min(22, max(10, box_height * 0.22))), 5, -1):
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.text(
            0.01,
            0.99,
            display_text,
            va="top",
            ha="left",
            fontsize=font_size,
            wrap=True,
            color="black",
            transform=ax.transAxes,
            fontproperties=font_props,
        )
        buf = io.BytesIO()
        try:
            fig.savefig(
                buf,
                format="png",
                dpi=dpi,
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.02,
            )
        except Exception:
            plt.close(fig)
            continue
        finally:
            plt.close(fig)
        buf.seek(0)
        try:
            with Image.open(buf) as image:
                width, height = image.size
        except Exception:
            continue
        if width <= box_width * 1.2 and height <= box_height * 1.2:
            return buf.getvalue()
    return None


def render_pdf(raw_result: dict, output_pdf: Path, show_boxes: bool = False) -> None:
    result = raw_result["res"] if "res" in raw_result else raw_result
    page_width = float(result["width"])
    page_height = float(result["height"])
    parsing_rows = sorted(
        result.get("parsing_res_list", []),
        key=lambda item: (item.get("block_order", 0), item.get("block_id", 0)),
    )

    font_name, font_path = resolve_fonts()
    pdf = canvas.Canvas(str(output_pdf), pagesize=(page_width, page_height))
    pdf.setTitle(output_pdf.stem)

    pdf.setFillColor(colors.white)
    pdf.rect(0, 0, page_width, page_height, fill=1, stroke=0)

    for row in parsing_rows:
        text = str(row.get("block_content", "")).strip()
        bbox = row.get("block_bbox")
        if not text or not isinstance(bbox, list) or len(bbox) != 4:
            continue

        x1, y1, x2, y2 = [float(value) for value in bbox]
        box_width = max(8.0, x2 - x1)
        box_height = max(8.0, y2 - y1)
        pdf_y = page_height - y2

        if show_boxes:
            pdf.setStrokeColor(colors.HexColor("#D8D8D8"))
            pdf.setLineWidth(0.6)
            pdf.rect(x1, pdf_y, box_width, box_height, fill=0, stroke=1)

        image_bytes = render_block_to_png(text, box_width, box_height, font_path)
        if image_bytes is not None:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image_width, image_height = image.size
            scale = min(box_width / image_width, box_height / image_height)
            draw_width = image_width * scale
            draw_height = image_height * scale
            draw_x = x1
            draw_y = pdf_y + box_height - draw_height
            pdf.drawImage(
                ImageReader(io.BytesIO(image_bytes)),
                draw_x,
                draw_y,
                width=draw_width,
                height=draw_height,
                mask="auto",
            )
            continue

        font_size, lines = fit_text_to_box(text, font_name, box_width, box_height)
        leading = font_size * 1.2
        start_y = pdf_y + box_height - font_size

        pdf.setFillColor(colors.black)
        text_obj = pdf.beginText()
        text_obj.setTextOrigin(x1 + 1, start_y)
        text_obj.setFont(font_name, font_size)
        text_obj.setLeading(leading)

        max_lines = max(1, int(box_height // max(leading, 1)))
        for line in lines[:max_lines]:
            text_obj.textLine(line)
        pdf.drawText(text_obj)

    pdf.showPage()
    pdf.save()


def run(image_path: Path, output_pdf: Path, raw_json_path: Path | None, show_boxes: bool) -> None:
    settings = Settings(
        ocr_mode="vl",
        math_ocr_mode="none",
        ocr_formula_fallback_mode="none",
        ocr_device="gpu:0",
        ocr_vl_engine="paddle",
        project_root=ROOT,
        ocr_model_root=ROOT / "data" / "models" / "ocr" / "paddle",
    )
    adapter = build_ocr_adapter(settings)
    predictor = adapter.general._load()
    output = list(predictor.predict(str(image_path)))
    if not output:
        raise RuntimeError("PaddleOCR-VL returned no pages.")

    first = output[0]
    raw_result = getattr(first, "json", None)
    if not isinstance(raw_result, dict):
        raise RuntimeError("PaddleOCR-VL result did not expose a JSON payload.")

    render_pdf(raw_result, output_pdf, show_boxes=show_boxes)
    if raw_json_path is not None:
        raw_json_path.write_text(json.dumps(raw_result, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PaddleOCR-VL output back into a layout-aware PDF.")
    parser.add_argument("image", help="Source image path.")
    parser.add_argument("--output", "-o", help="Output PDF path.")
    parser.add_argument("--raw-json", help="Optional path to save raw VL JSON.")
    parser.add_argument("--show-boxes", action="store_true", help="Draw light block bounding boxes for debugging.")
    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    output_pdf = Path(args.output).resolve() if args.output else image_path.with_suffix(".vl_layout.pdf")
    raw_json_path = Path(args.raw_json).resolve() if args.raw_json else output_pdf.with_suffix(".raw.json")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    raw_json_path.parent.mkdir(parents=True, exist_ok=True)

    run(image_path=image_path, output_pdf=output_pdf, raw_json_path=raw_json_path, show_boxes=args.show_boxes)
    print(f"Wrote PDF: {output_pdf}")
    print(f"Wrote raw JSON: {raw_json_path}")


if __name__ == "__main__":
    main()
