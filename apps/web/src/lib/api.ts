export function apiBase() {
  if (typeof window !== "undefined") return "/api/backend";
  return process.env.INTERNAL_API_BASE_URL || "http://127.0.0.1:8000";
}

export function publicApiUrl(path: string) {
  if (typeof window !== "undefined") return `${window.location.origin}/api/backend${path}`;
  return `${apiBase()}${path}`;
}

export async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${apiBase()}${path}`, { cache: "no-store" });
  if (!response.ok) throw new Error(`API request failed: ${path}`);
  return response.json();
}

export async function postJson<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`${apiBase()}${path}`, {
    method: "POST",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function patchJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${apiBase()}${path}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
