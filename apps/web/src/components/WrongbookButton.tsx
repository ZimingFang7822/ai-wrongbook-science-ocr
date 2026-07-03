import { Download } from "lucide-react";

export function WrongbookButton({ href }: { href: string }) {
  return <a className="btn primary" href={href}><Download size={16} /> Download PDF</a>;
}
