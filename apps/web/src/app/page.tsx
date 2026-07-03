import Link from "next/link";
import { DashboardView } from "@/components/DashboardView";
import { getMessages } from "@/lib/i18n";

const apiBase = process.env.INTERNAL_API_BASE_URL || "http://127.0.0.1:8000";

type Assignment = { id: number; title: string; submission_count: number };
type Meta = { ocr_mode: string; grading_mode: string };
type Analytics = { average_score: number };

async function getJson<T>(path: string, fallback: T): Promise<T> {
  try {
    const response = await fetch(`${apiBase}${path}`, { cache: "no-store" });
    if (!response.ok) return fallback;
    return response.json();
  } catch {
    return fallback;
  }
}

export default async function DashboardPage() {
  const [assignments, meta, analytics, t] = await Promise.all([
    getJson<Assignment[]>("/assignments", []),
    getJson<Meta>("/meta", { ocr_mode: "mock", grading_mode: "mock" }),
    getJson<Analytics>("/assignments/1/analytics", { average_score: 0 }),
    getMessages()
  ]);
  const submitted = assignments.reduce((sum, item) => sum + item.submission_count, 0);

  return (
    <>
      <div className="topbar">
        <div><h1 className="h1">{t.teacherDashboard}</h1><div className="subtle">{t.dashboardSubtitle}</div></div>
        <Link className="btn primary" href="/assignments/1/submissions">{t.runDemoWorkflow}</Link>
      </div>
      <DashboardView assignmentCount={assignments.length} submittedCount={submitted} averageScore={analytics.average_score} labels={{ assignments: t.assignments, submittedScans: t.submittedScans, averageScore: t.averageScore }} ocrMode={meta.ocr_mode} gradingMode={meta.grading_mode} />
      <div style={{ height: 16 }} />
      <section className="card"><h2>{t.demoAssignments}</h2><div className="actions">{assignments.map((item) => <Link className="btn" key={item.id} href={`/assignments/${item.id}`}>{item.title}</Link>)}</div></section>
    </>
  );
}
