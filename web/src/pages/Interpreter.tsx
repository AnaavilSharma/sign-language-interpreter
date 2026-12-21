// Two-way conversation: signer -> text + speech; hearing person (voice or typing) -> signs.
// Video never leaves the browser: only 146 landmark numbers per frame go to the local server.
import { useEffect, useRef, useState } from "react";
import { api, type Language, type ReverseItem } from "../api";
import { createHolistic, extract, hasHand } from "../landmarks";
import { Skeleton } from "../Skeleton";

type Top = [string, number][];
type Word = { word: string; changed: boolean; top3: string[] };
const PAUSE_MS = 1500;

export function Interpreter({ kiosk = false }: { kiosk?: boolean }) {
  const video = useRef<HTMLVideoElement>(null);
  const [langs, setLangs] = useState<Language[]>([]);
  const [lang, setLang] = useState("");
  const [status, setStatus] = useState("Starting camera...");
  const [signing, setSigning] = useState(false);
  const [fps, setFps] = useState(0);
  const [top3, setTop3] = useState<Top>([]);
  const [words, setWords] = useState<Word[]>([]);
  const [sentence, setSentence] = useState("");
  const [hindi, setHindi] = useState<string | null>(null);
  const [heard, setHeard] = useState("");
  const [reply, setReply] = useState<ReverseItem[]>([]);
  const [typed, setTyped] = useState("");
  const [listening, setListening] = useState(false);
  const [voiceOn, setVoiceOn] = useState(true);
  const [fixing, setFixing] = useState<number | null>(null);
  const [log, setLog] = useState<string[]>([]); // this conversation only; never sent anywhere
  const note = (who: string, text: string) =>
    setLog((l) => [...l, `${new Date().toLocaleTimeString()} ${who}: ${text}`]);
  const pending = useRef<string[]>([]);
  const lastWord = useRef(0);
  const hand = useRef(false);

  useEffect(() => {
    api.languages().then((ls) => {
      setLangs(ls);
      setLang((cur) => cur || (ls.find((l) => l.code === "isl") ?? ls[0])?.code || "");
      if (ls.length === 0) setStatus("No sign model is installed on the server yet.");
    }).catch(() => setStatus("Cannot reach the Sign Language Interpreter server. Is it running?"));
  }, []);

  // Camera + landmarks + WebSocket loop.
  useEffect(() => {
    if (!lang) return;
    let stop = false, raf = 0;
    let ws: WebSocket | null = null;
    let stream: MediaStream | null = null;
    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
      } catch {
        setStatus("Camera blocked or missing: allow camera access in the browser and reload.");
        return;
      }
      const v = video.current!;
      v.srcObject = stream;
      await v.play();
      setStatus("Loading hand tracking...");
      const holistic = await createHolistic();
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws/recognize/${lang}`);
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.error) return;
        setSigning(m.signing);
        if (m.fps) setFps(m.fps);
        if (m.top3?.length) setTop3(m.top3);
        if (m.word) {
          pending.current.push(m.word);
          lastWord.current = performance.now();
          setWords((w) => [...w.slice(-11), { word: m.word, changed: m.changed, top3: m.top3.map((t: [string, number]) => t[0]) }]);
        }
      };
      ws.onopen = () => setStatus("");
      ws.onclose = () => !stop && setStatus("Connection to the server lost. Reload the page.");
      const loop = () => {
        if (stop) return;
        if (v.readyState >= 2 && ws?.readyState === WebSocket.OPEN) {
          const now = performance.now();
          const f = extract(holistic, v, now);
          hand.current = hasHand(f);
          ws.send(JSON.stringify({ pts: f, t: now })); // the server resamples to 25 FPS
        }
        if (pending.current.length && performance.now() - lastWord.current > PAUSE_MS) {
          const ws_ = pending.current.splice(0);
          api.sentence(lang, ws_).then((s) => {
            setSentence(s.english);
            setHindi(s.hindi);
            note("Signer", s.english);
            if (voiceOn) api.speak(s.english);
          }).catch(() => setSentence(ws_.join(" ")));
        }
        raf = requestAnimationFrame(loop);
      };
      loop();
    })();
    return () => {
      stop = true;
      cancelAnimationFrame(raf);
      ws?.close();
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, [lang, voiceOn]);

  async function answer(text: string) {
    setHeard(text);
    if (!text.trim()) return;
    note("Reply", text);
    try {
      setReply((await api.reverse(lang, text)).items);
    } catch (e) {
      setHeard(`${text} (could not show signs: ${(e as Error).message})`);
    }
  }

  async function talk() {
    setListening(true);
    try {
      const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(mic);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => chunks.push(e.data);
      const done = new Promise((r) => (rec.onstop = r));
      rec.start();
      await new Promise((r) => setTimeout(r, 4000));
      rec.stop();
      await done;
      mic.getTracks().forEach((t) => t.stop());
      await answer(await api.transcribe(new Blob(chunks, { type: rec.mimeType })));
    } catch (e) {
      setHeard(`Microphone or speech input failed: ${(e as Error).message}`);
    } finally {
      setListening(false);
    }
  }

  const big = kiosk ? "text-4xl" : "text-2xl";
  const current = langs.find((l) => l.code === lang);
  return (
    <div className={`grid gap-4 ${kiosk ? "p-6" : "p-4"} lg:grid-cols-[1fr_360px]`}>
      <section aria-label="Signer" className="space-y-3">
        <div className="relative overflow-hidden rounded-xl bg-black">
          <video ref={video} muted playsInline className="w-full -scale-x-100" aria-label="Your camera (mirrored)" />
          <span role="status" className="sr-only">{signing ? "Signing detected" : ""}</span>
          {signing && <span className="absolute right-3 top-3 h-4 w-4 rounded-full bg-red-500" aria-hidden="true" />}
          {status && <p className="absolute inset-x-0 top-0 bg-black/70 p-3 text-amber-300" role="status">{status}</p>}
          {fps > 0 && (
            <span className={`absolute left-3 top-3 rounded bg-black/60 px-2 text-xs ${fps < 10 ? "text-amber-300" : "text-neutral-300"}`}>
              Tracking {fps} FPS{fps < 10 ? ": slow, close other tabs and apps" : ""}
            </span>
          )}
          {!status && !hand.current && !signing && (
            <p className="absolute inset-x-0 bottom-0 bg-black/60 p-2 text-sm text-amber-200">Keep both hands and your shoulders in view.</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {!kiosk && (
            <label className="flex items-center gap-2">Sign language
              <select className="rounded bg-neutral-800 p-2" value={lang} onChange={(e) => setLang(e.target.value)}>
                {langs.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
              </select>
            </label>
          )}
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={voiceOn} onChange={(e) => setVoiceOn(e.target.checked)} /> Speak sentences
          </label>
          <button className="rounded bg-neutral-800 px-3 py-2" onClick={() => { setWords([]); setSentence(""); setHindi(null); setLog([]); }}>Clear</button>
          {log.length > 0 && (
            <button className="rounded bg-neutral-800 px-3 py-2" onClick={() => {
              const a = document.createElement("a");
              a.href = URL.createObjectURL(new Blob([log.join("\n") + "\n"], { type: "text/plain" }));
              a.download = "conversation.txt";
              a.click();
              URL.revokeObjectURL(a.href);
            }}>Download transcript</button>
          )}
        </div>
        <ol aria-label="Top guesses" className="space-y-1">
          {top3.map(([g, p]) => (
            <li key={g} className="flex items-center gap-2">
              <span className="h-3 rounded bg-emerald-500" style={{ width: `${Math.round(p * 200)}px` }} />
              <span>{g} {Math.round(p * 100)}%</span>
            </li>
          ))}
        </ol>
      </section>

      <section aria-label="Conversation" className="space-y-4">
        <div>
          <h2 className="text-sm uppercase tracking-wide text-neutral-400">Signs</h2>
          <p className={`${kiosk ? "text-2xl" : "text-lg"} flex flex-wrap gap-2`} aria-live="polite">
            {words.map((w, i) => (
              <button key={i} className="rounded bg-neutral-800 px-2" title="Wrong? Click to correct"
                aria-label={`${w.word}${w.changed ? " (changed by the vocabulary check)" : ""}. Correct this sign`}
                aria-expanded={fixing === i}
                onClick={() => setFixing(fixing === i ? null : i)}>
                {w.word}{w.changed ? "*" : ""}
              </button>
            ))}
          </p>
          {fixing !== null && words[fixing] && (
            <div className="mt-2 flex flex-wrap gap-2 text-sm" role="group" aria-label="Choose the correct sign">
              Correct sign:
              {[...new Set([...words[fixing].top3, ...(current?.signs ?? [])])].slice(0, 12).map((g) => (
                <button key={g} className="rounded bg-neutral-700 px-2" onClick={() => {
                  api.feedback(lang, words[fixing].word, g, words[fixing].top3);
                  setWords((ws) => ws.map((w, i) => (i === fixing ? { ...w, word: g } : w)));
                  setFixing(null);
                }}>{g}</button>
              ))}
            </div>
          )}
        </div>
        <div>
          <h2 className="text-sm uppercase tracking-wide text-neutral-400">Sentence</h2>
          <p className={`${big} font-semibold text-emerald-300`} aria-live="assertive">{sentence || "..."}</p>
          {hindi && <p className="text-neutral-300"><span lang="hi">{hindi}</span> <span className="text-xs">(Hindi, experimental)</span></p>}
        </div>
        <div className="space-y-2 rounded-xl bg-neutral-900 p-3">
          <h2 className="text-sm uppercase tracking-wide text-neutral-400">Reply to the signer</h2>
          <div className="flex gap-2">
            <button className="rounded bg-amber-500 px-4 py-2 font-semibold text-black disabled:opacity-50"
              onClick={talk} disabled={listening || !lang}>{listening ? "Listening (4 s)..." : "Talk"}</button>
            <form className="flex flex-1 gap-2" onSubmit={(e) => { e.preventDefault(); answer(typed); setTyped(""); }}>
              <label className="sr-only" htmlFor="typed">Type a reply</label>
              <input id="typed" className="flex-1 rounded bg-neutral-800 p-2" placeholder="or type a reply"
                value={typed} onChange={(e) => setTyped(e.target.value)} />
              <button className="rounded bg-neutral-700 px-3">Show</button>
            </form>
          </div>
          {heard && <p className="text-neutral-300">Heard: {heard}</p>}
          {reply.length > 0 && <Skeleton items={reply} size={kiosk ? 420 : 320} />}
        </div>
      </section>
    </div>
  );
}
