// Consented data collection: landmarks only, no video is ever uploaded or stored.
import { useEffect, useRef, useState } from "react";
import { api, type Language } from "../api";
import { createHolistic, extract, type Frame } from "../landmarks";
import { Login } from "./Login";

const CONSENT =
  "I agree that the Sign Language Interpreter project stores the hand, body and face landmark points (not video) of my " +
  "signing to train and test sign recognition, and that I can ask for them to be deleted at any time.";

export function Recorder() {
  const [token, setToken] = useState("");
  const [langs, setLangs] = useState<Language[]>([]);
  const [lang, setLang] = useState("isl");
  const [signer, setSigner] = useState("");
  const [gloss, setGloss] = useState("");
  const [agreed, setAgreed] = useState(false);
  const [msg, setMsg] = useState("");
  const [count, setCount] = useState(0);
  const [busy, setBusy] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const holistic = useRef<Awaited<ReturnType<typeof createHolistic>> | null>(null);

  useEffect(() => { api.languages().then(setLangs).catch(() => setMsg("Server not reachable.")); }, []);
  useEffect(() => {
    if (!token || !agreed) return;
    let stream: MediaStream | null = null;
    (async () => {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
      video.current!.srcObject = stream;
      await video.current!.play();
      holistic.current = await createHolistic();
    })().catch(() => setMsg("Camera not available."));
    return () => stream?.getTracks().forEach((t) => t.stop());
  }, [token, agreed]);

  async function recordOne() {
    if (!holistic.current || !video.current) return;
    setBusy(true);
    for (const n of [3, 2, 1]) {
      setMsg(`Get ready... ${n}`);
      await new Promise((r) => setTimeout(r, 700));
    }
    setMsg("Sign now");
    const frames: Frame[] = [];
    const t0 = performance.now();
    while (performance.now() - t0 < 2500) {
      frames.push(extract(holistic.current, video.current, performance.now()));
      await new Promise((r) => requestAnimationFrame(r));
    }
    try {
      await api.record(token, { lang, signer_id: signer, gloss, consent: agreed, consent_statement: CONSENT,
        frames: frames.slice(0, 300) });
      setCount((c) => c + 1);
      setMsg(`Saved take ${count + 1} of "${gloss}" (${frames.length} frames of landmarks).`);
    } catch (e) {
      setMsg(`Not saved: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  if (!token) return <Login role="recorder" onToken={setToken} />;
  const vocab = langs.find((l) => l.code === lang)?.vocabulary ?? [];
  return (
    <div className="mx-auto max-w-3xl space-y-4 p-4">
      <h1 className="text-2xl font-semibold">Record signs</h1>
      <label className="block">Signer ID (no names)
        <input className="mt-1 block w-full rounded bg-neutral-800 p-2" value={signer} pattern="[A-Za-z0-9_-]{1,32}"
          onChange={(e) => setSigner(e.target.value)} placeholder="e.g. S07" />
      </label>
      <fieldset className="rounded border border-neutral-700 p-3">
        <legend>Consent</legend>
        <p className="text-sm text-neutral-300">{CONSENT}</p>
        <label className="mt-2 flex items-center gap-2">
          <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
          The signer has read this and agrees.
        </label>
      </fieldset>
      {agreed && signer && (
        <>
          <div className="flex gap-3">
            <label>Language
              <select className="ml-2 rounded bg-neutral-800 p-2" value={lang} onChange={(e) => setLang(e.target.value)}>
                {langs.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
              </select>
            </label>
            <label>Sign
              <input list="vocab" className="ml-2 rounded bg-neutral-800 p-2" value={gloss} onChange={(e) => setGloss(e.target.value)} />
              <datalist id="vocab">{vocab.map((g) => <option key={g} value={g} />)}</datalist>
            </label>
          </div>
          <video ref={video} muted playsInline className="w-full -scale-x-100 rounded-xl bg-black" aria-label="Camera" />
          <button className="rounded bg-amber-500 px-4 py-2 font-semibold text-black disabled:opacity-50"
            disabled={busy || !gloss} onClick={recordOne}>Record a take (2.5 s)</button>
        </>
      )}
      <p role="status" className="text-amber-300">{msg}</p>
    </div>
  );
}
