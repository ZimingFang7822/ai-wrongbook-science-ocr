"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { postJson } from "@/lib/api";

export default function NewAssignmentPage() {
  const router = useRouter();
  const [title, setTitle] = useState("Demo Math Worksheet 02");
  const [busy, setBusy] = useState(false);
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    const created = await postJson<{ id: number }>("/assignments", { title, subject: "math", grade_level: "grade_6", class_name: "Class 1" });
    router.push(`/assignments/${created.id}`);
  }
  return <><div className="topbar"><h1 className="h1">Create assignment</h1></div><form className="card form" onSubmit={submit}><label className="label">Title<input className="input" value={title} onChange={(e) => setTitle(e.target.value)} /></label><button className="btn primary" disabled={busy}>Create</button></form></>;
}
