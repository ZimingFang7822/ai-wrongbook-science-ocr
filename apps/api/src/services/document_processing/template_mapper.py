from dataclasses import dataclass

from src.services.document_processing.region_cropper import RegionError, validate_region


class TemplateValidationError(ValueError):
    pass


@dataclass(slots=True)
class TemplateMapper:
    page_width: int
    page_height: int
    student_id_region: dict
    question_regions: list[dict]

    def validate(self) -> bool:
        try:
            validate_region(self.student_id_region, self.page_width, self.page_height)
            if not self.question_regions:
                raise TemplateValidationError("template must include question regions")
            seen = set()
            for region in self.question_regions:
                if "question_no" not in region:
                    raise TemplateValidationError("question region missing question_no")
                question_no = int(region["question_no"])
                if question_no in seen:
                    raise TemplateValidationError("duplicate question_no in template")
                seen.add(question_no)
                validate_region(region, self.page_width, self.page_height)
        except RegionError as exc:
            raise TemplateValidationError(str(exc)) from exc
        return True

    def region_for_question(self, question_no: int) -> dict:
        self.validate()
        for region in self.question_regions:
            if int(region["question_no"]) == int(question_no):
                return region
        raise TemplateValidationError(f"question region not found: {question_no}")
