import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


VALID_PREPROCESS_MODES = {"none", "auto", "upscale"}


@dataclass(slots=True)
class PreprocessResult:
    path: Path
    operations: list[str]
    profile: str = "text"


def preprocess_image(
    image_path: str | Path,
    output_path: str | Path,
    mode: str = "auto",
    profile: str = "text",
) -> PreprocessResult:
    normalized_mode = mode.strip().lower()
    if normalized_mode not in VALID_PREPROCESS_MODES:
        raise ValueError(f"unsupported preprocess mode: {mode}")

    source_path = Path(image_path)
    if normalized_mode == "none":
        return PreprocessResult(path=source_path, operations=[], profile=profile)

    image = ImageOps.exif_transpose(Image.open(source_path))
    operations: list[str] = []

    if normalized_mode == "auto":
        bbox = detect_content_bbox(image)
        if bbox is not None and bbox != (0, 0, image.width, image.height):
            image = image.crop(bbox)
            operations.append("crop_content")

    image = _normalize_image(image, profile)
    operations.append("normalize")

    if normalized_mode in {"auto", "upscale"}:
        upscaled = _maybe_upscale(image, profile)
        if upscaled.size != image.size:
            image = upscaled
            operations.append("upscale")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    return PreprocessResult(path=output, operations=operations, profile=profile)


def preprocess_image_variants(
    image_path: str | Path,
    output_dir: str | Path,
    profile: str = "hybrid",
) -> list[PreprocessResult]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    source = Path(image_path)
    return [
        preprocess_image(source, root / f"{source.stem}_{profile}_rgb_upscale.png", mode="upscale", profile=profile),
        preprocess_image(source, root / f"{source.stem}_{profile}_gray_contrast.png", mode="auto", profile=profile),
        _save_manual_variant(source, root / f"{source.stem}_{profile}_binary_sharp.png", profile),
    ]


def detect_content_bbox(
    image: Image.Image,
    background_threshold: int = 245,
    padding: int = 12,
) -> tuple[int, int, int, int] | None:
    grayscale = ImageOps.grayscale(image)
    mask = grayscale.point(lambda pixel: 255 if pixel < background_threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return None
    left, top, right, bottom = bbox
    return (
        max(0, left - padding),
        max(0, top - padding),
        min(image.width, right + padding),
        min(image.height, bottom + padding),
    )


def _normalize_image(image: Image.Image, profile: str) -> Image.Image:
    if profile in {"formula", "hybrid"}:
        normalized = ImageOps.autocontrast(image.convert("RGB"), cutoff=1)
        contrast = 1.2 if profile == "hybrid" else 1.25
        sharpness = 1.25 if profile == "hybrid" else 1.35
        normalized = ImageEnhance.Contrast(normalized).enhance(contrast)
        normalized = ImageEnhance.Sharpness(normalized).enhance(sharpness)
        return normalized
    grayscale = ImageOps.grayscale(image)
    normalized = ImageOps.autocontrast(grayscale, cutoff=1)
    if min(normalized.size) >= 8:
        normalized = normalized.filter(ImageFilter.MedianFilter(size=3))
    contrast = 1.2 if profile == "text" else 1.3
    sharpness = 1.15 if profile == "text" else 1.25
    normalized = ImageEnhance.Contrast(normalized).enhance(contrast)
    normalized = ImageEnhance.Sharpness(normalized).enhance(sharpness)
    return normalized


def _maybe_upscale(image: Image.Image, profile: str) -> Image.Image:
    min_width = 320 if profile == "text" else 480
    min_height = 96 if profile == "text" else 160
    scale = max(min_width / image.width, min_height / image.height, 1)
    if scale <= 1:
        return image
    factor = min(4, max(2, math.ceil(scale)))
    return image.resize((image.width * factor, image.height * factor), Image.Resampling.LANCZOS)


def _save_manual_variant(source_path: Path, output_path: Path, profile: str) -> PreprocessResult:
    image = ImageOps.exif_transpose(Image.open(source_path))
    normalized = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1)
    normalized = normalized.filter(ImageFilter.SHARPEN)
    if profile in {"formula", "hybrid"}:
        normalized = normalized.point(lambda px: 255 if px > 210 else 0)
    normalized = _maybe_upscale(normalized, profile)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.save(output_path)
    return PreprocessResult(path=output_path, operations=["normalize", "binary_sharp", "upscale"], profile=profile)
