import { LanguageForm } from "@/components/LanguageForm";
import { getLocale, getMessages } from "@/lib/i18n";

export default async function SettingsPage() {
  const [locale, t] = await Promise.all([getLocale(), getMessages()]);
  return (
    <>
      <div className="topbar">
        <div>
          <h1 className="h1">{t.settings}</h1>
          <div className="subtle">{t.settingsSubtitle}</div>
        </div>
      </div>
      <LanguageForm locale={locale} t={t} />
    </>
  );
}
