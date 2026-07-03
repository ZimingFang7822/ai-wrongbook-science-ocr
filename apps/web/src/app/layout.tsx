import type { Metadata } from "next";
import { BarChart3, BookOpenCheck, ClipboardList, Home, Settings } from "lucide-react";
import Link from "next/link";
import { getLocale, getMessages } from "@/lib/i18n";
import "./globals.css";

export const metadata: Metadata = { title: "AI Wrongbook Demo" };

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  const [locale, t] = await Promise.all([getLocale(), getMessages()]);
  return (
    <html lang={locale}>
      <body>
        <div className="shell">
          <aside className="sidebar">
            <div className="brand">{t.appName}<br />{t.appSubName}</div>
            <nav className="nav">
              <Link href="/"><Home size={18} /> {t.dashboard}</Link>
              <Link href="/assignments"><ClipboardList size={18} /> {t.assignments}</Link>
              <Link href="/assignments/1/analytics"><BarChart3 size={18} /> {t.analytics}</Link>
              <Link href="/students/1/wrongbook?assignmentId=1"><BookOpenCheck size={18} /> {t.wrongbook}</Link>
            </nav>
            <div className="sidebar-spacer" />
            <div className="user-panel">
              <div className="avatar">T</div>
              <div><div className="user-name">{t.teacherName}</div><div className="user-role">{t.teacherRole}</div></div>
              <Link className="icon-link" href="/settings" title={t.settings}><Settings size={18} /></Link>
            </div>
          </aside>
          <main className="main">{children}</main>
        </div>
      </body>
    </html>
  );
}
