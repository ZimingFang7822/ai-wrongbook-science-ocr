import Link from "next/link";
import { serverGet } from "@/lib/serverApi";

type Question = { id: number; question_no: number; question_type: string; prompt_text: string; standard_answer: string; knowledge_point: string };
type Assignment = { id: number; title: string; class_name: string; questions: Question[]; template: unknown };

export default async function AssignmentDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const item = await serverGet<Assignment | null>(`/assignments/${id}`, null);
  if (!item) return <div className="card">Assignment not found.</div>;
  return (
    <>
      <div className="topbar"><div><h1 className="h1">{item.title}</h1><div className="subtle">{item.class_name}</div></div><div className="actions"><Link className="btn" href={`/assignments/${item.id}/template`}>Template</Link><Link className="btn" href={`/assignments/${item.id}/submissions`}>Submissions</Link><Link className="btn primary" href={`/assignments/${item.id}/analytics`}>Analytics</Link></div></div>
      <table className="table"><thead><tr><th>No.</th><th>Type</th><th>Prompt</th><th>Answer</th><th>Knowledge</th></tr></thead><tbody>{item.questions.map((q) => <tr key={q.id}><td>Q{q.question_no}</td><td>{q.question_type}</td><td>{q.prompt_text}</td><td>{q.standard_answer}</td><td>{q.knowledge_point}</td></tr>)}</tbody></table>
    </>
  );
}
