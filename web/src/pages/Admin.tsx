import { useEffect, useState } from "react";
import { api } from "../api";
import { Login } from "./Login";

type Summary = {
  feedback_total: number;
  confusions: { lang: string; predicted: string; correct: string; n: number }[];
  recordings: { signer_id: string; lang: string; n: number }[];
};

export function Admin() {
  const [token, setToken] = useState("");
  const [data, setData] = useState<Summary | null>(null);
  const [msg, setMsg] = useState("");
  const load = () => api.summary(token).then(setData).catch((e) => setMsg(`${e.message}: log in again`));
  useEffect(() => { if (token) load(); }, [token]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!token) return <Login role="admin" onToken={setToken} />;
  return (
    <div className="mx-auto max-w-4xl space-y-6 p-4">
      <h1 className="text-2xl font-semibold">Admin</h1>
      <section>
        <h2 className="text-lg">User corrections ({data?.feedback_total ?? 0} in total): most common mistakes</h2>
        <table className="mt-2 w-full text-left text-sm">
          <thead><tr><th>Language</th><th>Shown</th><th>Should be</th><th>Times</th></tr></thead>
          <tbody>{data?.confusions.map((c, i) => (
            <tr key={i}><td>{c.lang}</td><td>{c.predicted}</td><td>{c.correct}</td><td>{c.n}</td></tr>))}</tbody>
        </table>
      </section>
      <section>
        <h2 className="text-lg">Recordings by signer</h2>
        <table className="mt-2 w-full text-left text-sm">
          <thead><tr><th>Signer</th><th>Language</th><th>Takes</th><th /></tr></thead>
          <tbody>{data?.recordings.map((r) => (
            <tr key={r.signer_id + r.lang}><td>{r.signer_id}</td><td>{r.lang}</td><td>{r.n}</td>
              <td><button className="rounded bg-red-700 px-2" onClick={async () => {
                if (!confirm(`Permanently delete all recordings of ${r.signer_id}? This cannot be undone.`)) return;
                const d = await api.deleteSigner(token, r.signer_id);
                setMsg(`Deleted ${d.deleted_files} takes of ${r.signer_id}; consent marked withdrawn.`);
                load();
              }}>Delete (on request)</button></td></tr>))}</tbody>
        </table>
      </section>
      <p role="status" className="text-amber-300">{msg}</p>
    </div>
  );
}
