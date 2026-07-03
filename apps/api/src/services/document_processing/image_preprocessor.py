import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


VALID_PREPROCESS_MODES = {"none", "auto", "upscale"}


@dataclass(slots=True)
class PreprocessResult:
    path: Path
    operations: list[str]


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
        return PreprocessResult(path=source_path, operations=[])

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
    return PreprocessResult(path=output, operations=operations)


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
