import pytest

from src.services.document_processing.template_mapper import TemplateMapper, TemplateValidationError


def _template():
    return TemplateMapper(
        page_width=1000,
        page_height=1400,
        student_id_region={"x": 80, "y": 80, "w": 220, "h": 80},
        question_regions=[
            {"question_no": 1, "x": 80, "y": 260, "w": 800, "h": 120},
            {"question_no": 2, "x": 80, "y": 420, "w": 800, "h": 120},
        ],
    )


def test_save_valid_template():
    mapper = _template()
    assert mapper.validate() is True


def test_reject_invalid_template():
    mapper = TemplateMapper(
        page_width=1000,
        page_height=1400,
        student_id_region={"x": 950, "y": 80, "w": 220, "h": 80},
        question_regions=[],
    )
    with pytest.raises(TemplateValidationError):
        mapper.validate()


def test_map_question_number_to_region():
    mapper = _template()
    assert mapper.region_for_question(2)["y"] == 420
