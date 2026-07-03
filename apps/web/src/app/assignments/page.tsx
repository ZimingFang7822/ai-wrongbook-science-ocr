import Link from "next/link";
import { getMessages } from "@/lib/i18n";
import { serverGet } from "@/lib/serverApi";

type Assignment = { id: number; title: string; subject: string; grade_level: string; class_name: string; question_count: number; submission_count: number };

export default async function AssignmentsPage() {
  const [items, t] = await Promise.all([serverGet<Assignment[]>("/assignments", []), getMessages()]);
  return (
    <>
      <div className="topbar"><h1 className="h1">{t.assignments}</h1><Link className="btn primary" href="/assignments/new">{t.newAssignment}</Link></div>
      <table className="table"><thead><tr><th>{t.title}</th><th>{t.className}</th><th>{t.questions}</th><th>{t.submissions}</th><th>{t.actions}</th></tr></thead><tbody>
        {items.map((item) => <tr key={item.id}><td>{item.title}</td><td>{item.class_name}</td><td>{item.question_count}</td><td>{item.submission_count}</td><td className="actions"><Link className="btn" href={`/assignments/${item.id}`}>{t.open}</Link><Link className="btn" href={`/assignments/${item.id}/analytics`}>{t.analytics}</Link></td></tr>)}
      </tbody></table>
    </>
  );
}
