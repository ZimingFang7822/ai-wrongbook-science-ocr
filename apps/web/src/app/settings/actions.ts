"use server";

import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import type { Locale } from "@/lib/i18n";

export async function saveLanguage(formData: FormData) {
  const raw = formData.get("locale");
  const locale: Locale = raw === "zh" ? "zh" : "en";
  const store = await cookies();
  store.set("aiwb_locale", locale, {
    path: "/",
    maxAge: 60 * 60 * 24 * 365,
    sameSite: "lax"
  });
  redirect("/settings");
}
