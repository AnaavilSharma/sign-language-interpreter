export type Language = { code: string; name: string; signs: string[]; vocabulary: string[] };
export type ReverseItem = { sign: string; frames: (number | null)[][] } | { spell: string };

async function post<T>(url: string, body: unknown, token?: string): Promise<T> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `HTTP ${r.status}`);
  return r.json();
}

export const api = {
  languages: (): Promise<Language[]> => fetch("/api/languages").then((r) => r.json()),
  sentence: (lang: string, words: string[]) =>
    post<{ english: string; hindi: string | null; source: string }>("/api/sentence", { lang, words }),
  reverse: (lang: string, text: string) =>
    post<{ plan: string[]; items: ReverseItem[] }>("/api/reverse", { lang, text }),
  feedback: (lang: string, predicted: string, correct: string, top3: string[]) =>
    post("/api/feedback", { lang, predicted, correct, top3 }),
  login: (username: string, password: string) =>
    post<{ token: string; role: string }>("/api/login", { username, password }),
  record: (token: string, body: unknown) => post<{ saved: string }>("/api/recordings", body, token),
  summary: async (token: string) => {
    const r = await fetch("/api/admin/summary", { headers: { Authorization: `Bearer ${token}` } });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  },
  deleteSigner: async (token: string, id: string) => {
    const r = await fetch(`/api/admin/signers/${encodeURIComponent(id)}`, {
      method: "DELETE",
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json() as Promise<{ deleted_files: number }>;
  },
  async transcribe(audio: Blob): Promise<string> {
    const fd = new FormData();
    fd.append("audio", audio, "speech.webm");
    const r = await fetch("/api/transcribe", { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `HTTP ${r.status}`);
    return (await r.json()).text;
  },
  async speak(text: string): Promise<void> {
    const r = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (r.status === 200) {
      const audio = new Audio(URL.createObjectURL(await r.blob()));
      await audio.play();
    } else if ("speechSynthesis" in window) {
      speechSynthesis.speak(new SpeechSynthesisUtterance(text)); // offline system voice fallback
    }
  },
};
