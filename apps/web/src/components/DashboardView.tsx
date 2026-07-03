import { Activity, FileCheck2, ScanLine } from "lucide-react";

type Labels = { assignments: string; submittedScans: string; averageScore: string };

export function DashboardView({ assignmentCount = 1, submittedCount = 20, averageScore = 6.8, ocrMode = "mock", gradingMode = "mock", labels = { assignments: "Assignments", submittedScans: "Submitted scans", averageScore: "Average score" } }: { assignmentCount?: number; submittedCount?: number; averageScore?: number; ocrMode?: string; gradingMode?: string; labels?: Labels }) {
  return (
    <div className="grid cols-3">
      <section className="card"><ScanLine size={22} /><div className="subtle">{labels.assignments}</div><div className="metric">{assignmentCount}</div></section>
      <section className="card"><FileCheck2 size={22} /><div className="subtle">{labels.submittedScans}</div><div className="metric">{submittedCount}</div></section>
      <section className="card"><Activity size={22} /><div className="subtle">{labels.averageScore}</div><div className="metric">{averageScore}</div></section>
      <section className="card"><span className="badge">OCR mode: {ocrMode}</span></section>
      <section className="card"><span className="badge">Grading mode: {gradingMode}</span></section>
    </div>
  );
}
