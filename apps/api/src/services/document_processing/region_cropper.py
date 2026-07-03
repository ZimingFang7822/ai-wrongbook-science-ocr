from pathlib import Path

from PIL import Image


class RegionError(ValueError):
    pass


def validate_region(region: dict, page_width: int, page_height: int) -> None:
    required = {"x", "y", "w", "h"}
    if not required.issubset(region):
        raise RegionError(f"region missing keys: {required - set(region)}")
    x, y, w, h = (int(region[key]) for key in ("x", "y", "w", "h"))
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise RegionError("region coordinates must be positive")
    if x + w > page_width or y + h > page_height:
        raise RegionError("region is outside page boundary")


def crop_region(image_path: str | Path, region: dict) -> Image.Image:
    image = Image.open(image_path)
    validate_region(region, image.width, image.height)
    x, y, w, h = (int(region[key]) for key in ("x", "y", "w", "h"))
    return image.crop((x, y, x + w, y + h))


def save_crop(image_path: str | Path, region: dict, output_path: str | Path) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    crop_region(image_path, region).save(output)
    return str(output)
