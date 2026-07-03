from src.services.analytics.class_analytics import build_class_analytics


def test_analytics_calculation():
    students = [{"id": 1}, {"id": 2}]
    questions = [
        {"id": 10, "question_no": 1, "knowledge_point": "fractions", "max_score": 1},
        {"id": 11, "question_no": 2, "knowledge_point": "equations", "max_score": 1},
    ]
    results = [
        {"student_id": 1, "question_id": 10, "is_correct": True, "score": 1},
        {"student_id": 1, "question_id": 11, "is_correct": False, "score": 0},
        {"student_id": 2, "question_id": 10, "is_correct": False, "score": 0},
        {"student_id": 2, "question_id": 11, "is_correct": False, "score": 0},
    ]

    analytics = build_class_analytics(1, "Class 1", students, questions, results)

    assert analytics["average_score"] == 0.5
    assert analytics["question_stats"][0]["correct_rate"] == 0.5
    assert analytics["knowledge_point_stats"][0]["knowledge_point"] == "fractions"
    assert analytics["common_wrong_questions"][0]["question_no"] == 2
