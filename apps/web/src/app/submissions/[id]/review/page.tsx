import { ReviewClient, type ReviewSubmission } from "@/components/ReviewClient";
import { getMessages } from "@/lib/i18n";
import { serverGet } from "@/lib/serverApi";

export default async function ReviewPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const [submission, t] = await Promise.all([serverGet<ReviewSubmission | null>(`/submissions/${id}`, null), getMessages()]);
  if (!submission) return <div className="card">Submission not found.</div>;
  return (
    <>
      <div className="topbar"><div><h1 className="h1">{t.teacherReview}</h1><div className="subtle">{submission.student.student_code} {submission.student.display_name}</div></div><span className="badge warn">{t.reviewUncertain}</span></div>
      <ReviewClient submission={submission} />
    </>
  );
}
