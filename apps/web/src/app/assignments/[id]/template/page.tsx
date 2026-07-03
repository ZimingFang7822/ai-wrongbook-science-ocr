import { TemplateEditor } from "@/components/TemplateEditor";
import { getMessages } from "@/lib/i18n";
import { serverGet } from "@/lib/serverApi";

type Assignment = { template: { page_width: number; page_height: number; student_id_region: any; question_regions: any[] } | null };

export default async function TemplatePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const [data, t] = await Promise.all([serverGet<Assignment>(`/assignments/${id}`, { template: null }), getMessages()]);
  return <TemplateEditor assignmentId={id} initialTemplate={data.template} title={t.templateAnnotation} />;
}
