const apiBase = process.env.INTERNAL_API_BASE_URL || "http://127.0.0.1:8000";

export async function serverGet<T>(path: string, fallback: T): Promise<T> {
  try {
    const response = await fetch(`${apiBase}${path}`, { cache: "no-store" });
    if (!response.ok) return fallback;
    return response.json();
  } catch {
    return fallback;
  }
}
