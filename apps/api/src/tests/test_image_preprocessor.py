from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.services.document_processing.image_preprocessor import (
    detect_content_bbox,
    preprocess_image,
    preprocess_image_variants,
)


def test_detect_content_bbox_trims_white_margin():
    image = Image.new("L", (120, 80), color=255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 20, 89, 59), fill=0)

    bbox = detect_content_bbox(image, padding=4)

    assert bbox == (26, 16, 94, 64)


def test_preprocess_image_auto_writes_processed_file(tmp_path: Path):
    input_path = tmp_path / "answer.png"
    output_path = tmp_path / "processed" / "answer_auto.png"
    image = Image.new("RGB", (140, 70), color="white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 20, 94, 49), fill="black")
    image.save(input_path)

    result = preprocess_image(input_path, output_path, mode="auto", profile="text")
    processed = Image.open(result.path)

    assert result.path == output_path
    assert "crop_content" in result.operations
    assert "normalize" in result.operations
    assert "upscale" in result.operations
    assert processed.width > 60
    assert processed.height > 40


def test_preprocess_image_rejects_invalid_mode(tmp_path: Path):
    input_path = tmp_path / "input.png"
    Image.new("RGB", (40, 40), color="white").save(input_path)

    with pytest.raises(ValueError, match="unsupported preprocess mode"):
        preprocess_image(input_path, tmp_path / "out.png", mode="deskew")


def test_formula_profile_keeps_rgb_output(tmp_path: Path):
    input_path = tmp_path / "formula.png"
    image = Image.new("RGB", (80, 40), color="white")
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), "m2", fill="black")
    image.save(input_path)

    result = preprocess_image(input_path, tmp_path / "formula_out.png", mode="auto", profile="formula")
    processed = Image.open(result.path)

    assert processed.mode == "RGB"


def test_preprocess_variants_generate_retry_set(tmp_path: Path):
    input_path = tmp_path / "hybrid.png"
    image = Image.new("RGB", (100, 40), color="white")
    draw = ImageDraw.Draw(image)
    draw.text((6, 6), "CO2 + H2O", fill="black")
    image.save(input_path)

    variants = preprocess_image_variants(input_path, tmp_path / "variants", profile="hybrid")

    assert len(variants) == 3
    assert all(item.path.exists() for item in variants)
    assert any("binary_sharp" in item.operations for item in variants)
