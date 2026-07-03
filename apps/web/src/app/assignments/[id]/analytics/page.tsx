import { AnalyticsView } from "@/components/AnalyticsView";
import { getMessages } from "@/lib/i18n";
import { serverGet } from "@/lib/serverApi";

type Analytics = { student_count: number; submitted_count: number; average_score: number; question_stats: any[]; common_wrong_questions: any[]; knowledge_point_stats: any[] };

export default async function AnalyticsPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const [data, t] = await Promise.all([serverGet<Analytics | null>(`/assignments/${id}/analytics`, null), getMessages()]);
  if (!data) return <div className="card">Analytics not found.</div>;
  return (
    <>
      <div className="topbar"><h1 className="h1">{t.classAnalytics}</h1><span className="badge">{data.submitted_count}/{data.student_count} submitted</span></div>
      <div className="grid cols-3"><section className="card"><div className="subtle">{t.averageScore}</div><div className="metric">{data.average_score}</div></section><section className="card"><div className="subtle">{t.topWrongQuestion}</div><div className="metric">Q{data.common_wrong_questions[0]?.question_no}</div></section><section className="card"><div className="subtle">{t.topKnowledgeGap}</div><div className="metric" style={{ fontSize: 24 }}>{data.knowledge_point_stats[0]?.knowledge_point}</div></section></div>
      <div style={{ height: 16 }} />
      <AnalyticsView stats={data.question_stats} />
    </>
  );
}
