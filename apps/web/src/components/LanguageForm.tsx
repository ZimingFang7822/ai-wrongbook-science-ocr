import type { Locale, Messages } from "@/lib/i18n";
import { saveLanguage } from "@/app/settings/actions";

export function LanguageForm({ locale, t }: { locale: Locale; t: Messages }) {
  return (
    <form className="card form" action={saveLanguage}>
      <label className="label">
        {t.displayLanguage}
        <select className="input" name="locale" defaultValue={locale}>
          <option value="zh">{t.chinese}</option>
          <option value="en">{t.english}</option>
        </select>
      </label>
      <button className="btn primary" type="submit">{t.saveLanguage}</button>
    </form>
  );
}
