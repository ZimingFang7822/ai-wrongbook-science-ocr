import argparse
import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402


def _escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _register_fonts() -> str:
    candidates = [
        Path("C:/Windows/Fonts/NotoSansSC-VF.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            pdfmetrics.registerFont(TTFont("FormulaPreviewFont", str(font_path)))
            return "FormulaPreviewFont"
    return "Helvetica"


def _scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    with PILImage.open(path) as image:
        width, height = image.size
    scale = min(max_width / width, max_height / height, 1)
    return Image(str(path), width=width * scale, height=height * scale)


def _render_formula_png(latex: str, output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(11, 1.8), facecolor="white")
    try:
        figure.text(0.01, 0.5, f"${latex}$", fontsize=20, va="center", ha="left")
        figure.canvas.draw()
    except Exception:
        figure.clear()
        figure.text(0.01, 0.5, latex, fontsize=12, va="center", ha="left", family="monospace")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(figure)
    return output_path


def render_formula_pdf(json_path: Path, output_path: Path | None = None) -> Path:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    latex = str(payload.get("latex") or payload.get("text") or "").strip()
    if not latex:
        raise ValueError(f"No latex/text field found in {json_path}")

    output = output_path or json_path.with_suffix(".pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    font_name = _register_fonts()
    styles = getSampleStyleSheet()
    for style_name in ["Title", "Heading2", "Normal", "Code"]:
        styles[style_name].fontName = font_name

    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="Formula OCR Preview",
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        formula_png = _render_formula_png(latex, Path(temp_dir) / "formula.png")
        story = [
            Paragraph("Formula OCR Preview", styles["Title"]),
            Spacer(1, 10),
        ]

        crop_path = Path(str(payload.get("input_image") or ""))
        if crop_path.exists():
            story.extend([
                Paragraph("Handwritten Crop", styles["Heading2"]),
                _scaled_image(crop_path, max_width=7.0 * inch, max_height=1.8 * inch),
                Spacer(1, 14),
            ])

        story.extend([
            Paragraph("Rendered Formula", styles["Heading2"]),
            _scaled_image(formula_png, max_width=7.0 * inch, max_height=1.8 * inch),
            Spacer(1, 14),
            Paragraph("OCR LaTeX", styles["Heading2"]),
            Table(
                [[Paragraph(_escape(latex), styles["Code"])]],
                colWidths=[7.0 * inch],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F7F9")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8DCE3")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]),
            ),
        ])
        doc.build(story)
    return output


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Render formula OCR JSON to a PDF preview.")
    parser.add_argument(
        "json",
        nargs="?",
        default=str(ROOT / "data/demo/generated/ocr_outputs/test02_formula_hmer_hand_line1.json"),
        help="OCR JSON containing latex/text and input_image fields.",
    )
    parser.add_argument("--output", "-o", help="Output PDF path. Defaults to JSON path with .pdf.")
    args = parser.parse_args()

    json_path = Path(args.json).resolve()
    output_path = Path(args.output).resolve() if args.output else None
    output = render_formula_pdf(json_path, output_path)
    print(f"Wrote formula PDF: {output}")


if __name__ == "__main__":
    main()
