from src.services.ocr.science_postprocess import infer_subject, normalize_science_text


def test_math_normalization_promotes_square_units():
    result = normalize_science_text("面积是11940m2", subject_hint="math")

    assert result.text == "面积是11940m^2"


def test_physics_normalization_protects_acceleration_units():
    result = normalize_science_text("a=5m/s2", subject_hint="physics")

    assert result.text == "a=5m/s^2"


def test_chemistry_normalization_marks_ion_charge():
    result = normalize_science_text("SO42-", subject_hint="chemistry")

    assert result.text == "SO4^2-"


def test_subject_inference_detects_chemistry_tokens():
    assert infer_subject("2CO + O2 -> 2CO2", "auto") == "chemistry"
