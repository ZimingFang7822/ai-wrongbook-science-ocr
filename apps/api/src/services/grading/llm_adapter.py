class LLMGradingAdapter:
    mode = "openai-compatible"

    def grade(self, recognized: str, standard: str, max_score: float):
        raise RuntimeError("No external LLM grading adapter is configured; use mock mode.")
