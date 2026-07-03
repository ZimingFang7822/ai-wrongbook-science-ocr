"use client";

import { Save } from "lucide-react";
import { useState } from "react";
import { postJson } from "@/lib/api";

type Region = { question_no?: number; x: number; y: number; w: number; h: number };
type TemplateData = { page_width: number; page_height: number; student_id_region: Region; question_regions: Region[] } | null;

function defaultRegions(): Region[] {
  return Array.from({ length: 10 }, (_, idx) => ({ question_no: idx + 1, x: 80, y: 260 + idx * 135, w: 1080, h: 120 }));
}

export function TemplateEditor({ assignmentId, initialTemplate, title = "Template annotation" }: { assignmentId: string; initialTemplate: TemplateData; title?: string }) {
  const [student] = useState<Region>(initialTemplate?.student_id_region || { x: 70, y: 70, w: 680, h: 90 });
  const [regions, setRegions] = useState<Region[]>(initialTemplate?.question_regions || defaultRegions());
  const [status, setStatus] = useState("");

  async function save() {
    await postJson(`/assignments/${assignmentId}/template`, { page_width: 1240, page_height: 1754, student_id_region: student, question_regions: regions });
    setStatus("Template saved");
  }

  function update(idx: number, key: keyof Region, value: number) {
    setRegions((old) => old.map((item, i) => i === idx ? { ...item, [key]: value } : item));
  }

  return (
    <>
      <div className="topbar"><h1 className="h1">{title}</h1><button className="btn primary" onClick={save}><Save size={16} /> Save template</button></div>
      <div className="grid" style={{ gridTemplateColumns: "minmax(320px, 620px) 1fr" }}>
        <div className="preview-page">
          <div className="box" style={{ left: `${student.x / 12.4}%`, top: `${student.y / 17.54}%`, width: `${student.w / 12.4}%`, height: `${student.h / 17.54}%` }}>Student ID</div>
          {regions.map((r) => <div key={r.question_no} className="box" style={{ left: `${r.x / 12.4}%`, top: `${r.y / 17.54}%`, width: `${r.w / 12.4}%`, height: `${r.h / 17.54}%` }}>Q{r.question_no}</div>)}
        </div>
        <div className="card form">
          <div className="badge">{status || "Numeric coordinate mode"}</div>
          {regions.map((r, idx) => <div className="region-grid" key={r.question_no}><strong>Q{r.question_no}</strong>{(["x", "y", "w", "h"] as const).map((key) => <label className="label" key={key}>{key}<input className="input" type="number" value={r[key]} onChange={(e) => update(idx, key, Number(e.target.value))} /></label>)}</div>)}
        </div>
      </div>
    </>
  );
}
