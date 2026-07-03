import { SubmissionWorkflowClient, type SubmissionRow } from "@/components/SubmissionWorkflowClient";
import { getMessages } from "@/lib/i18n";
import { serverGet } from "@/lib/serverApi";

export default async function SubmissionsPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const [items, t] = await Promise.all([serverGet<SubmissionRow[]>(`/assignments/${id}/submissions`, []), getMessages()]);
  return (
    <>
      <div className="topbar"><h1 className="h1">{t.submissions}</h1><span className="badge">OCR mode: mock</span><span className="badge">Grading mode: mock</span></div>
      <SubmissionWorkflowClient assignmentId={id} initialItems={items} recognizeLabel={t.recognizeAndGrade} />
    </>
  );
}
