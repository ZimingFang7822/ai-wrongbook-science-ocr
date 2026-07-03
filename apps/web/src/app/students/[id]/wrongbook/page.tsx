import { WrongbookButton } from "@/components/WrongbookButton";
import { getMessages } from "@/lib/i18n";
import { serverGet } from "@/lib/serverApi";

type Wrongbook = { student: { student_code: string; display_name: string }; assignment: { id: number; title: string }; items: { id: number; question_no: number; prompt_text: string; knowledge_point: string; recognized_answer: string; standard_answer: string; explanation: string; practice_question: string }[] };

export default async function WrongbookPage({ params, searchParams }: { params: Promise<{ id: string }>; searchParams: Promise<{ assignmentId?: string }> }) {
  const { id } = await params;
  const query = await searchParams;
  const assignmentId = query.assignmentId || "1";
  const [data, t] = await Promise.all([serverGet<Wrongbook | null>(`/students/${id}/assignments/${assignmentId}/wrongbook`, null), getMessages()]);
  if (!data) return <div className="card">Wrongbook not found.</div>;
  const href = `/api/backend/students/${id}/assignments/${assignmentId}/wrongbook.pdf`;
  return (
    <>
      <div className="topbar"><div><h1 className="h1">{t.personalWrongbook}</h1><div className="subtle">{data.student.student_code} {data.student.display_name} · {data.assignment.title}</div></div><WrongbookButton href={href} /></div>
      <div className="grid">{data.items.map((item) => <section className="card" key={item.id}><h2>Q{item.question_no}</h2><p>{item.prompt_text}</p><p><strong>Knowledge point:</strong> {item.knowledge_point}</p><p><strong>Student answer:</strong> {item.recognized_answer}</p><p><strong>Standard answer:</strong> {item.standard_answer}</p><p><strong>Explanation:</strong> {item.explanation}</p><p><strong>Similar practice:</strong> {item.practice_question}</p></section>)}</div>
    </>
  );
}
