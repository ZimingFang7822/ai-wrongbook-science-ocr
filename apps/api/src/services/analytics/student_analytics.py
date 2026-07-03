def summarize_student(results: list[dict]) -> dict:
    total = len(results)
    wrong = sum(1 for item in results if not item.get("is_correct"))
    return {"total_questions": total, "wrong_count": wrong, "correct_rate": round((total - wrong) / total, 2) if total else 0}
