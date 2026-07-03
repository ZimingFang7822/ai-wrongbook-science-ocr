"use client";

import { Check, X } from "lucide-react";
import { useRouter } from "next/navigation";
import { patchJson } from "@/lib/api";

export type ReviewResult = {
  id: number;
  question_no: number;
  recognized_answer: string;
  is_correct: boolean;
  score: number;
  confidence: number;
  grading_reason: string;
  needs_review: boolean;
};

export type ReviewSubmission = {
  id: number;
  status: string;
  student: { student_code: string; display_name: string };
  results: ReviewResult[];
};

export function ReviewClient({ submission }: { submission: ReviewSubmission }) {
  const router = useRouter();
  async function override(result: ReviewResult, isCorrect: boolean) {
    await patchJson(`/grading-results/${result.id}`, {
      teacher_override: { is_correct: isCorrect, score: isCorrect ? 1 : 0, comment: "Teacher reviewed" }
    });
    router.refresh();
  }

  return (
    <table className="table">
      <thead><tr><th>Question</th><th>Recognized</th><th>Score</th><th>Reason</th><th>Override</th></tr></thead>
      <tbody>
        {submission.results.map((r) => (
          <tr key={r.id}>
            <td>Q{r.question_no}</td>
            <td>{r.recognized_answer}</td>
            <td>{r.score}</td>
            <td>{r.grading_reason}</td>
            <td className="actions">
              <button className="btn" onClick={() => override(r, true)}><Check size={16} /> Correct</button>
              <button className="btn" onClick={() => override(r, false)}><X size={16} /> Wrong</button>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
