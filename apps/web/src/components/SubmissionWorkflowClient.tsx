"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { PlayCircle } from "lucide-react";
import { useState } from "react";
import { postJson } from "@/lib/api";

export type SubmissionRow = {
  id: number;
  student_id: number;
  student_code: string;
  student_name: string;
  status: string;
  review_needed: boolean;
};

export function SubmissionWorkflowClient({ assignmentId, initialItems, recognizeLabel = "Recognize and grade" }: { assignmentId: string; initialItems: SubmissionRow[]; recognizeLabel?: string }) {
  const router = useRouter();
  const [busy, setBusy] = useState<number | null>(null);

  async function run(id: number) {
    setBusy(id);
    try {
      await postJson(`/submissions/${id}/recognize`);
      await postJson(`/submissions/${id}/grade`);
      router.refresh();
    } finally {
      setBusy(null);
    }
  }

  return (
    <table className="table">
      <thead><tr><th>Student</th><th>Status</th><th>Review</th><th>Actions</th></tr></thead>
      <tbody>
        {initialItems.map((item) => (
          <tr key={item.id}>
            <td>{item.student_code} {item.student_name}</td>
            <td><span className="badge good">{item.status}</span></td>
            <td>{item.review_needed ? <span className="badge warn">needs review</span> : <span className="badge good">ok</span>}</td>
            <td className="actions">
              <button className="btn" disabled={busy === item.id} onClick={() => run(item.id)}><PlayCircle size={16} /> {recognizeLabel}</button>
              <Link className="btn" href={`/submissions/${item.id}/review`}>Review</Link>
              <Link className="btn" href={`/students/${item.student_id}/wrongbook?assignmentId=${assignmentId}`}>Wrongbook</Link>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
