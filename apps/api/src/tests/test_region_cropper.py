from pathlib import Path

import pytest
from PIL import Image

from src.services.document_processing.region_cropper import RegionError, crop_region


def test_crop_valid_region(tmp_path: Path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (200, 120), "white").save(image_path)

    crop = crop_region(image_path, {"x": 10, "y": 20, "w": 80, "h": 40})

    assert crop.size == (80, 40)


def test_reject_out_of_bound_region(tmp_path: Path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (200, 120), "white").save(image_path)

    with pytest.raises(RegionError):
        crop_region(image_path, {"x": 150, "y": 80, "w": 80, "h": 50})


def test_crop_produces_expected_dimensions(tmp_path: Path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (640, 480), "white").save(image_path)

    crop = crop_region(image_path, {"x": 0, "y": 0, "w": 123, "h": 45})

    assert crop.width == 123
    assert crop.height == 45
