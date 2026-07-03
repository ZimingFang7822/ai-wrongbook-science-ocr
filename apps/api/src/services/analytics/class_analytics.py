from collections import defaultdict


def build_class_analytics(assignment_id: int, class_name: str, students: list[dict], questions: list[dict], results: list[dict]) -> dict:
    student_count = len(students)
    submitted_student_ids = {r["student_id"] for r in results}
    total_score = sum(float(r.get("score", 0)) for r in results)
    average_score = round(total_score / student_count, 2) if student_count else 0

    question_stats = []
    knowledge = defaultdict(lambda: {"correct": 0, "total": 0, "wrong_count": 0})
    for question in sorted(questions, key=lambda item: item["question_no"]):
        q_results = [r for r in results if r["question_id"] == question["id"]]
        total = len(q_results)
        correct = sum(1 for r in q_results if r.get("is_correct"))
        wrong_count = total - correct
        correct_rate = round(correct / total, 2) if total else 0
        question_stats.append({
            "question_no": question["question_no"],
            "correct_rate": correct_rate,
            "wrong_count": wrong_count,
            "knowledge_point": question["knowledge_point"],
        })
        bucket = knowledge[question["knowledge_point"]]
        bucket["correct"] += correct
        bucket["total"] += total
        bucket["wrong_count"] += wrong_count

    knowledge_point_stats = [
        {
            "knowledge_point": key,
            "correct_rate": round(val["correct"] / val["total"], 2) if val["total"] else 0,
            "wrong_count": val["wrong_count"],
        }
        for key, val in knowledge.items()
    ]

    common_wrong_questions = sorted(
        (
            {
                "question_no": item["question_no"],
                "wrong_count": item["wrong_count"],
                "correct_rate": item["correct_rate"],
            }
            for item in question_stats
        ),
        key=lambda item: item["wrong_count"],
        reverse=True,
    )

    return {
        "assignment_id": assignment_id,
        "class_name": class_name,
        "student_count": student_count,
        "submitted_count": len(submitted_student_ids),
        "average_score": average_score,
        "question_stats": question_stats,
        "knowledge_point_stats": knowledge_point_stats,
        "common_wrong_questions": common_wrong_questions,
    }
