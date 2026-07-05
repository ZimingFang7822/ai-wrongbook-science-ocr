import argparse
import json
from statistics import median
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from PIL import Image  # noqa: E402
from src.services.document_processing.image_preprocessor import preprocess_image  # noqa: E402
from src.services.ocr.formula_ocr import PaddleFormulaOCRAdapter, Pix2TexOCRAdapter, TexTellerOCRAdapter  # noqa: E402
from src.services.ocr.paddle_ocr import PaddleOCRAdapter  # noqa: E402


def default_output_for(image_path: Path, mode: str) -> Path:
    suffix = "formula" if mode == "formula" else "text"
    return ROOT / "data" / "demo" / "generated" / "ocr_outputs" / f"{image_path.stem}_{suffix}.json"


def _first_page(raw_output):
    if isinstance(raw_output, list) and raw_output:
        return raw_output[0]
    return raw_output


def _as_list(value):
    return value.tolist() if hasattr(value, "tolist") else value


def _layout_rows(raw_output, merge_ratio: float = 0.45) -> list[dict]:
    page = _first_page(raw_output)
    texts = list(page["rec_texts"])
    boxes = _as_list(page["rec_boxes"])
    items = []
    for text, box in zip(texts, boxes):
        if not str(text).strip():
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        height = max(1, y2 - y1)
        items.append({
            "text": str(text).strip(),
            "box": [round(x1), round(y1), round(x2), round(y2)],
            "x1": x1,
            "x2": x2,
            "y_center": (y1 + y2) / 2,
            "height": height,
        })
    if not items:
        return []

    line_threshold = max(8, median(item["height"] for item in items) * merge_ratio)
    rows: list[list[dict]] = []
    for item in sorted(items, key=lambda val: (val["y_center"], val["x1"])):
        target = None
        for row in rows:
            row_center = sum(val["y_center"] for val in row) / len(row)
            if abs(item["y_center"] - row_center) <= line_threshold:
                target = row
                break
        if target is None:
            rows.append([item])
        else:
            target.append(item)

    layout_rows = []
    for row in rows:
        ordered = sorted(row, key=lambda val: val["x1"])
        segments = [
            {
                "text": item["text"],
                "box": item["box"],
            }
            for item in ordered
        ]
        layout_rows.append({
            "text": _join_segments_like_layout(ordered),
            "segments": segments,
        })
    return layout_rows


def _join_segments_like_layout(items: list[dict]) -> str:
    parts = []
    previous_x2 = None
    for item in items:
        if previous_x2 is None:
            parts.append(item["text"])
        else:
            gap = max(0, item["x1"] - previous_x2)
            spaces = " " * max(1, min(8, round(gap / 35)))
            parts.append(f"{spaces}{item['text']}")
        previous_x2 = max(previous_x2 or item["x2"], item["x2"])
    return "".join(parts).strip()


def _parse_crop(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop must use x,y,w,h")
    x, y, w, h = parts
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError("--crop coordinates must be positive")
    return x, y, w, h


def _prepare_image(
    image_path: Path,
    output_path: Path,
    crop: tuple[int, int, int, int] | None,
    preprocess: str = "auto",
    profile: str = "text",
) -> Path:
    base_input = image_path
    if crop is None:
        if preprocess == "none":
            return image_path
    else:
        x, y, w, h = crop
        image = Image.open(image_path)
        image = image.crop((x, y, x + w, y + h))
        crop_dir = output_path.parent / "crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop_path = crop_dir / f"{output_path.stem}_crop.png"
        image.save(crop_path)
        base_input = crop_path
        if preprocess == "none":
            return crop_path

    preprocess_dir = output_path.parent / "preprocessed"
    preprocessed_path = preprocess_dir / f"{output_path.stem}_{preprocess}.png"
    return preprocess_image(base_input, preprocessed_path, mode=preprocess, profile=profile).path


def run_text_ocr(
    image_path: Path,
    output_path: Path,
    model_root: Path,
    crop=None,
    preprocess: str = "auto",
) -> dict:
    input_path = _prepare_image(image_path, output_path, crop, preprocess, profile="text")
    adapter = PaddleOCRAdapter(cache_dir=model_root)
    ocr = adapter._load()
    raw_output = ocr.predict(str(input_path))
    rows = _layout_rows(raw_output)
    lines = [row["text"] for row in rows]
    payload = {
        "image": str(image_path),
        "input_image": str(input_path),
        "model_root": str(model_root),
        "preprocess": preprocess,
        "line_mode": "layout_rows",
        "text": "\n".join(lines).strip(),
        "lines": lines,
        "rows": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_formula_ocr(
    image_path: Path,
    output_path: Path,
    model_root: Path,
    crop=None,
    formula_engine: str = "hmer",
    preprocess: str = "auto",
) -> dict:
    input_path = _prepare_image(image_path, output_path, crop, preprocess, profile="formula")
    if formula_engine == "pix2tex":
        adapter = Pix2TexOCRAdapter(cache_dir=model_root / "pix2tex")
    elif formula_engine == "texteller":
        adapter = TexTellerOCRAdapter(cache_dir=model_root / "texteller", model_dir=model_root / "texteller")
    else:
        adapter = PaddleFormulaOCRAdapter(cache_dir=model_root / "paddle_formula")
    result = adapter.recognize(input_path, {"question_type": "math_formula"})
    payload = {
        "image": str(image_path),
        "input_image": str(input_path),
        "model_root": str(model_root),
        "preprocess": preprocess,
        "mode": "formula",
        "formula_engine": adapter.mode,
        "latex": result.text,
        "text": result.text,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Run local PaddleOCR and write text output to JSON.")
    parser.add_argument(
        "image",
        nargs="?",
        default=str(ROOT / "data" / "demo" / "scans" / "test.png"),
        help="Image to OCR. Defaults to data/demo/scans/test.png.",
    )
    parser.add_argument("--output", "-o", help="JSON output path.")
    parser.add_argument(
        "--mode",
        choices=["text", "formula"],
        default="text",
        help="OCR mode. Use formula for LaTeX OCR on a formula crop.",
    )
    parser.add_argument(
        "--formula-engine",
        choices=["hmer", "mathhandwriting", "paddle_formula", "pix2tex", "texteller"],
        default="hmer",
        help="Formula OCR backend. Defaults to hmer/PP-FormulaNet.",
    )
    parser.add_argument("--crop", help="Optional crop rectangle as x,y,w,h before OCR.")
    parser.add_argument(
        "--preprocess",
        choices=["none", "auto", "upscale"],
        default="auto",
        help="Image preprocessing before OCR. Auto crops borders, normalizes contrast, and upscales small inputs.",
    )
    parser.add_argument(
        "--model-root",
        help="Project-local model/cache directory. Defaults depend on --mode.",
    )
    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    output_path = Path(args.output).resolve() if args.output else default_output_for(image_path, args.mode)
    if args.model_root:
        model_root = Path(args.model_root).resolve()
    elif args.mode == "formula":
        model_root = ROOT / "data" / "models" / "ocr" / "formula"
    else:
        model_root = ROOT / "data" / "models" / "ocr" / "paddle"
    crop = _parse_crop(args.crop)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if args.mode == "formula":
        payload = run_formula_ocr(
            image_path,
            output_path,
            model_root,
            crop,
            args.formula_engine,
            args.preprocess,
        )
    else:
        payload = run_text_ocr(image_path, output_path, model_root, crop, args.preprocess)
    print(f"Wrote OCR JSON: {output_path}")
    print(payload["text"])


if __name__ == "__main__":
    main()
